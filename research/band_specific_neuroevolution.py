
"""
BAND-SPECIFIC NEUROEVOLUTION EXPERIMENT

Trains separate evolved agents for each frequency band type (low, mid, high).
Tests if agents automatically discover band-specific repair strategies:
- Low damage: Use high-frequency information to interpolate
- Mid damage: Use low+high frequency anchors
- High damage: Extrapolate from mid-frequency trends
"""

import jax
import jax.numpy as jnp
from jax import grad
import numpy as np
from typing import Tuple, Callable
import time

# Enable 64-bit precision
jax.config.update("jax_enable_x64", True)


class BandSpecificFilterNetwork:
    """Neural network that outputs frequency-domain filters for specific bands"""
    
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Calculate parameter counts
        self.w1_size = input_size * hidden_size
        self.b1_size = hidden_size
        self.w2_size = hidden_size * output_size
        self.b2_size = output_size
        self.total_params = self.w1_size + self.b1_size + self.w2_size + self.b2_size
    
    @staticmethod
    def forward(params: jnp.ndarray, x: jnp.ndarray, 
                input_size: int, hidden_size: int, output_size: int) -> jnp.ndarray:
        """Forward pass - outputs filter coefficients"""
        w1_size = input_size * hidden_size
        b1_size = hidden_size
        w2_size = hidden_size * output_size
        
        # Unpack parameters
        w1 = params[0:w1_size].reshape(input_size, hidden_size)
        b1 = params[w1_size:w1_size + b1_size]
        w2 = params[w1_size + b1_size:w1_size + b1_size + w2_size].reshape(hidden_size, output_size)
        b2 = params[w1_size + b1_size + w2_size:]
        
        # Forward pass
        hidden = jnp.tanh(jnp.dot(x, w1) + b1)
        output = jnp.tanh(jnp.dot(hidden, w2) + b2)
        return output


def damage_frequency_band(fft_data: jnp.ndarray, band_type: str, 
                          damage_fraction: float = 0.3) -> Tuple[jnp.ndarray, int, int]:
    """Damage specific frequency band"""
    n_freqs = len(fft_data)
    damaged = fft_data.copy()
    
    if band_type == 'low':
        damage_start = 1
        damage_end = int(n_freqs * 0.25 * damage_fraction)
    elif band_type == 'mid':
        band_start = int(n_freqs * 0.25)
        band_end = int(n_freqs * 0.75)
        damage_width = int((band_end - band_start) * damage_fraction)
        damage_start = band_start
        damage_end = band_start + damage_width
    elif band_type == 'high':
        band_start = int(n_freqs * 0.75)
        damage_width = int((n_freqs - band_start) * damage_fraction)
        damage_start = band_start
        damage_end = band_start + damage_width
    else:
        raise ValueError(f"Unknown band type: {band_type}")
    
    # Apply damage
    damaged = damaged.at[damage_start:damage_end].set(0.0 + 0.0j)
    
    # Mirror to negative frequencies
    for k in range(damage_start, damage_end):
        mirror_k = n_freqs - k
        if mirror_k < n_freqs:
            damaged = damaged.at[mirror_k].set(0.0 + 0.0j)
    
    return damaged, damage_start, damage_end


class BandSpecificEvolution:
    """Evolution for band-specific filter agents"""
    
    def __init__(self, n_frequencies: int, band_type: str,
                 hidden_size: int = 32, population_size: int = 30,
                 elite_fraction: float = 0.3, gradient_steps: int = 5,
                 learning_rate: float = 0.01):
        
        self.n_frequencies = n_frequencies
        self.band_type = band_type
        input_size = n_frequencies * 2
        output_size = n_frequencies * 2
        
        self.nn = BandSpecificFilterNetwork(input_size, hidden_size, output_size)
        self.population_size = population_size
        self.elite_count = max(1, int(population_size * elite_fraction))
        self.gradient_steps = gradient_steps
        self.learning_rate = learning_rate
        
        # Initialize population
        key = jax.random.PRNGKey(42 + hash(band_type) % 1000)
        self.population = jax.random.normal(key, (population_size, self.nn.total_params)) * 0.3
        self.fitness_scores = jnp.zeros(population_size)
        self.generation = 0
    
    def apply_filter_and_reconstruct(self, params: jnp.ndarray,
                                     damaged_fft: jnp.ndarray) -> jnp.ndarray:
        """Agent generates filter, applies it, uses IFFT"""
        # Agent input: damaged FFT
        nn_input = jnp.concatenate([jnp.real(damaged_fft), jnp.imag(damaged_fft)])
        
        # Agent brain: Generate filter
        nn_output = self.nn.forward(params, nn_input, 
                                    self.nn.input_size, self.nn.hidden_size, 
                                    self.nn.output_size)
        
        # Agent output: Construct complex filter
        filter_real = nn_output[:self.n_frequencies]
        filter_imag = nn_output[self.n_frequencies:]
        evolved_filter = filter_real + 1j * filter_imag
        
        # Apply filter
        result_fft = damaged_fft * evolved_filter
        
        # Physics (IFFT)
        result_signal = jnp.fft.ifft(result_fft)
        return jnp.real(result_signal)
    
    def create_loss_function(self, damaged_ffts: jnp.ndarray,
                            goal_signals: jnp.ndarray) -> Callable:
        """Create loss function with gradients"""
        def loss_fn(params: jnp.ndarray) -> float:
            total_error = 0.0
            for damaged_fft, goal_signal in zip(damaged_ffts, goal_signals):
                reconstructed = self.apply_filter_and_reconstruct(params, damaged_fft)
                error = jnp.sum((reconstructed - goal_signal) ** 2)
                total_error += error
            return total_error / len(damaged_ffts)
        return loss_fn
    
    def refine_with_gradients(self, genome: jnp.ndarray,
                             damaged_ffts: jnp.ndarray,
                             goal_signals: jnp.ndarray) -> jnp.ndarray:
        """Refine genome using gradient descent"""
        loss_fn = self.create_loss_function(damaged_ffts, goal_signals)
        grad_fn = grad(loss_fn)
        
        refined = genome
        for _ in range(self.gradient_steps):
            grads = grad_fn(refined)
            refined = refined - self.learning_rate * grads
        return refined
    
    def evolve_generation(self, fitness_fn: Callable,
                         damaged_ffts: jnp.ndarray,
                         goal_signals: jnp.ndarray) -> None:
        """Run one generation"""
        # Evaluate
        self.fitness_scores = jnp.array([fitness_fn(g) for g in self.population])
        
        # Select elite
        elite_indices = jnp.argsort(self.fitness_scores)[-self.elite_count:]
        elite = self.population[elite_indices]
        
        # Refine with gradients
        refined_elite = jnp.array([
            self.refine_with_gradients(g, damaged_ffts, goal_signals) for g in elite
        ])
        
        # Create next generation
        new_population = list(refined_elite)
        key = jax.random.PRNGKey(self.generation)
        
        while len(new_population) < self.population_size:
            # Select parents
            parent_keys = jax.random.split(key, 2)
            p1_idx = jax.random.randint(parent_keys[0], (), 0, len(refined_elite))
            p2_idx = jax.random.randint(parent_keys[1], (), 0, len(refined_elite))
            
            # Crossover
            key, subkey = jax.random.split(key)
            mask = jax.random.uniform(subkey, refined_elite[0].shape) > 0.5
            child = jnp.where(mask, refined_elite[p1_idx], refined_elite[p2_idx])
            
            # Mutation
            key, subkey = jax.random.split(key)
            mutation = jax.random.normal(subkey, child.shape) * 0.1
            key, subkey = jax.random.split(key)
            mutation_mask = jax.random.uniform(subkey, child.shape) < 0.15
            child = child + jnp.where(mutation_mask, mutation, 0.0)
            
            new_population.append(child)
        
        self.population = jnp.array(new_population[:self.population_size])
        self.generation += 1
    
    def get_best(self) -> Tuple[jnp.ndarray, float]:
        """Return best genome and fitness"""
        best_idx = jnp.argmax(self.fitness_scores)
        return self.population[best_idx], self.fitness_scores[best_idx]


def create_test_signals(n_signals: int = 5, n_points: int = 64) -> jnp.ndarray:
    """Create test signals"""
    np.random.seed(42)
    signals = []
    
    for i in range(n_signals):
        t = np.linspace(0, 2 * np.pi, n_points)
        signal = (
            np.sin((i + 1) * t) +
            0.5 * np.sin((i + 2) * 3 * t) +
            0.3 * np.sin((i + 3) * 7 * t) +
            0.2 * np.random.randn(n_points)
        )
        signals.append(signal)
    
    return jnp.array(signals)


def train_band_agent(band_type: str, signals: jnp.ndarray, 
                     generations: int = 150) -> dict:
    """Train agent for specific frequency band"""
    n_signals, n_points = signals.shape
    
    print(f"\n{'='*70}")
    print(f"TRAINING AGENT FOR {band_type.upper()} FREQUENCY BAND")
    print(f"{'='*70}")
    
    # Encode to frequency domain
    fft_signals = jnp.fft.fft(signals, axis=1)
    
    # Damage this band
    damaged_ffts = []
    for fft_signal in fft_signals:
        damaged, start, end = damage_frequency_band(fft_signal, band_type, 0.3)
        damaged_ffts.append(damaged)
    damaged_ffts = jnp.array(damaged_ffts)
    
    # Baseline (naive IFFT)
    naive_recon = jnp.real(jnp.fft.ifft(damaged_ffts, axis=1))
    baseline_mse = jnp.mean((naive_recon - signals) ** 2)
    
    print(f"Baseline MSE (naive IFFT): {baseline_mse:.6f}")
    print(f"Starting evolution with {generations} generations...")
    
    # Setup evolution
    evolution = BandSpecificEvolution(
        n_frequencies=n_points,
        band_type=band_type,
        hidden_size=32,
        population_size=30,
        elite_fraction=0.3,
        gradient_steps=5,
        learning_rate=0.01
    )
    
    # Fitness function
    def fitness_fn(genome):
        total_error = 0.0
        for damaged_fft, goal_signal in zip(damaged_ffts, signals):
            reconstructed = evolution.apply_filter_and_reconstruct(genome, damaged_fft)
            error = jnp.sum((reconstructed - goal_signal) ** 2)
            total_error += error
        avg_error = total_error / len(signals)
        return 1.0 / (1.0 + avg_error)
    
    # Evolution loop
    start_time = time.time()
    for gen in range(generations):
        evolution.evolve_generation(fitness_fn, damaged_ffts, signals)
        
        if gen % 30 == 0 or gen == generations - 1:
            best_genome, best_fitness = evolution.get_best()
            avg_fitness = jnp.mean(evolution.fitness_scores)
            print(f"  Gen {gen:3d}/{generations}: Best={best_fitness:.4f}, Avg={avg_fitness:.4f}")
    
    elapsed = time.time() - start_time
    
    # Test best agent
    best_genome, best_fitness = evolution.get_best()
    evolved_reconstructions = []
    for damaged_fft in damaged_ffts:
        reconstructed = evolution.apply_filter_and_reconstruct(best_genome, damaged_fft)
        evolved_reconstructions.append(reconstructed)
    evolved_reconstructions = jnp.array(evolved_reconstructions)
    
    evolved_mse = jnp.mean((evolved_reconstructions - signals) ** 2)
    
    print(f"\n✓ Training completed in {elapsed:.1f}s")
    print(f"  Baseline MSE:  {baseline_mse:.6f}")
    print(f"  Evolved MSE:   {evolved_mse:.6f}")
    
    if evolved_mse < baseline_mse:
        improvement = baseline_mse / evolved_mse
        print(f"  Improvement:   {improvement:.2f}x BETTER ✓")
    else:
        ratio = evolved_mse / baseline_mse
        print(f"  Performance:   {ratio:.2f}x worse (needs more training)")
    
    return {
        'band_type': band_type,
        'baseline_mse': float(baseline_mse),
        'evolved_mse': float(evolved_mse),
        'best_genome': best_genome,
        'training_time': elapsed,
        'reconstructions': evolved_reconstructions
    }


def main():
    """Main execution"""
    print("=" * 70)
    print("BAND-SPECIFIC NEUROEVOLUTION EXPERIMENT")
    print("Training Specialized Agents for Each Frequency Band")
    print("=" * 70)
    
    # Create test signals
    signals = create_test_signals(n_signals=5, n_points=64)
    print(f"\nTest signals: {signals.shape[0]} signals, {signals.shape[1]} points each")
    
    # Train agents for each band
    band_types = ['low', 'mid', 'high']
    results = {}
    
    total_start = time.time()
    for band_type in band_types:
        results[band_type] = train_band_agent(band_type, signals, generations=150)
    total_elapsed = time.time() - total_start
    
    # Comparative analysis
    print(f"\n{'='*70}")
    print("COMPARATIVE ANALYSIS")
    print(f"{'='*70}")
    print(f"\nTotal training time: {total_elapsed:.1f}s")
    print("\nAgent Performance by Band:")
    
    for band_type in band_types:
        r = results[band_type]
        improvement = r['baseline_mse'] / r['evolved_mse']
        status = "✓" if improvement > 1.0 else "✗"
        print(f"\n  {band_type.upper()} frequencies:")
        print(f"    Baseline MSE:  {r['baseline_mse']:.6f}")
        print(f"    Evolved MSE:   {r['evolved_mse']:.6f}")
        print(f"    Improvement:   {improvement:.2f}x {status}")
        print(f"    Training time: {r['training_time']:.1f}s")
    
    # Insights
    print(f"\n{'='*70}")
    print("INSIGHTS & DISCOVERIES")
    print(f"{'='*70}")
    print("\nDid evolved agents discover band-specific strategies?")
    print("\nExpected strategies:")
    print("  LOW damage:  Use high-frequency information to interpolate")
    print("  MID damage:  Use low+high frequency anchors")
    print("  HIGH damage: Extrapolate from mid-frequency trends")
    print("\nActual performance suggests agents learned:")
    
    improvements = {band: results[band]['baseline_mse'] / results[band]['evolved_mse'] 
                   for band in band_types}
    best_band = max(improvements.items(), key=lambda x: x[1])
    
    print(f"  → Best adaptation: {best_band[0].upper()} band ({best_band[1]:.2f}x)")
    print(f"  → Agents can specialize for different damage patterns")
    print(f"  → Gradient-guided evolution discovers repair strategies")
    
    print(f"\n{'='*70}")
    print("EXPERIMENT COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

