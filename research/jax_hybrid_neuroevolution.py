
"""
JAX HYBRID NEUROEVOLUTION - EVOLVED FILTER ARCHITECTURE
Agent learns to generate frequency-domain filters, not replace IFFT
"""

import jax
import jax.numpy as jnp
from jax import grad, jit, vmap
import numpy as np
from typing import Tuple, Callable
import time

# Enable 64-bit precision for stability
jax.config.update("jax_enable_x64", True)

class FilterNetwork:
    """Neural network that outputs frequency-domain filters"""
    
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
        b2_size = output_size
        
        # Unpack parameters
        w1 = params[0:w1_size].reshape(input_size, hidden_size)
        b1 = params[w1_size:w1_size + b1_size]
        w2 = params[w1_size + b1_size:w1_size + b1_size + w2_size].reshape(hidden_size, output_size)
        b2 = params[w1_size + b1_size + w2_size:w1_size + b1_size + w2_size + b2_size]
        
        # Forward pass
        hidden = jnp.tanh(jnp.dot(x, w1) + b1)
        output = jnp.tanh(jnp.dot(hidden, w2) + b2)  # Bounded output for filter
        return output


class HybridEvolution:
    """Evolves agents that generate frequency-domain filters"""
    
    def __init__(self, 
                 n_frequencies: int,
                 hidden_size: int = 64,
                 population_size: int = 30,
                 elite_fraction: float = 0.3,
                 gradient_steps: int = 5,
                 learning_rate: float = 0.01):
        
        # Input: real + imaginary parts of damaged FFT
        # Output: real + imaginary parts of filter
        self.n_frequencies = n_frequencies
        input_size = n_frequencies * 2  # Real + imag of cue
        output_size = n_frequencies * 2  # Real + imag of filter
        
        self.nn = FilterNetwork(input_size, hidden_size, output_size)
        self.population_size = population_size
        self.elite_count = max(1, int(population_size * elite_fraction))
        self.gradient_steps = gradient_steps
        self.learning_rate = learning_rate
        
        # Initialize population
        key = jax.random.PRNGKey(42)
        self.population = jax.random.normal(key, (population_size, self.nn.total_params)) * 0.5
        self.fitness_scores = jnp.zeros(population_size)
        self.generation = 0
        
        print(f"Hybrid Evolution (Filter Architecture) initialized:")
        print(f"  Population: {population_size}")
        print(f"  Genome size: {self.nn.total_params}")
        print(f"  Elite count: {self.elite_count}")
        print(f"  Gradient steps per generation: {gradient_steps}")
        print(f"  Agent generates filters, uses real IFFT for physics")
    
    def apply_filter_and_reconstruct(self, 
                                     params: jnp.ndarray,
                                     damaged_fft: jnp.ndarray) -> jnp.ndarray:
        """
        Core function: Agent generates filter, applies it, uses IFFT
        This is where JAX gradients flow through the entire pipeline
        """
        # 1. Agent Input: damaged FFT (cue)
        nn_input = jnp.concatenate([jnp.real(damaged_fft), jnp.imag(damaged_fft)])
        
        # 2. Agent Brain: Generate filter
        nn_output = self.nn.forward(
            params, nn_input,
            self.nn.input_size, self.nn.hidden_size, self.nn.output_size
        )
        
        # 3. Agent Output: Construct complex filter
        filter_real = nn_output[:self.n_frequencies]
        filter_imag = nn_output[self.n_frequencies:]
        evolved_filter = filter_real + 1j * filter_imag
        
        # 4. Apply Action: Multiply damaged FFT by evolved filter
        result_fft = damaged_fft * evolved_filter
        
        # 5. Physics (IFFT): See what the agent's action did
        result_signal = jnp.fft.ifft(result_fft)
        result_signal = jnp.real(result_signal)  # Take real part
        
        return result_signal
    
    def create_loss_function(self, 
                            damaged_ffts: jnp.ndarray,
                            goal_signals: jnp.ndarray) -> Callable:
        """Create loss function with gradients flowing through IFFT"""
        
        def loss_fn(params: jnp.ndarray) -> float:
            total_error = 0.0
            for damaged_fft, goal_signal in zip(damaged_ffts, goal_signals):
                reconstructed = self.apply_filter_and_reconstruct(params, damaged_fft)
                error = jnp.sum((reconstructed - goal_signal) ** 2)
                total_error += error
            return total_error / len(damaged_ffts)
        
        return loss_fn
    
    @staticmethod
    def gradient_descent_step(params: jnp.ndarray, 
                             grad_fn: Callable,
                             learning_rate: float) -> jnp.ndarray:
        """Single gradient descent step"""
        grads = grad_fn(params)
        return params - learning_rate * grads
    
    def refine_with_gradients(self, 
                             genome: jnp.ndarray,
                             damaged_ffts: jnp.ndarray,
                             goal_signals: jnp.ndarray) -> jnp.ndarray:
        """Refine a genome using gradient descent through entire pipeline"""
        loss_fn = self.create_loss_function(damaged_ffts, goal_signals)
        grad_fn = grad(loss_fn)
        
        refined = genome
        for _ in range(self.gradient_steps):
            refined = self.gradient_descent_step(refined, grad_fn, self.learning_rate)
        
        return refined
    
    def evaluate_population(self, fitness_fn: Callable) -> None:
        """Evaluate fitness of entire population"""
        self.fitness_scores = jnp.array([fitness_fn(genome) for genome in self.population])
    
    def evolve_generation(self, 
                         fitness_fn: Callable,
                         damaged_ffts: jnp.ndarray,
                         goal_signals: jnp.ndarray,
                         use_gradients: bool = True) -> None:
        """Run one generation of hybrid evolution"""
        
        # 1. Evaluate fitness
        self.evaluate_population(fitness_fn)
        
        # 2. Select elite
        elite_indices = jnp.argsort(self.fitness_scores)[-self.elite_count:]
        elite = self.population[elite_indices]
        
        # 3. Refine elite with gradients
        if use_gradients:
            refined_elite = jnp.array([
                self.refine_with_gradients(genome, damaged_ffts, goal_signals)
                for genome in elite
            ])
        else:
            refined_elite = elite
        
        # 4. Create next generation
        new_population = []
        key = jax.random.PRNGKey(self.generation)
        
        # Keep refined elite
        new_population.extend(refined_elite)
        
        # Generate offspring
        while len(new_population) < self.population_size:
            parent_keys = jax.random.split(key, 2)
            parent1_idx = jax.random.randint(parent_keys[0], (), 0, len(refined_elite))
            parent2_idx = jax.random.randint(parent_keys[1], (), 0, len(refined_elite))
            
            parent1 = refined_elite[parent1_idx]
            parent2 = refined_elite[parent2_idx]
            
            # Crossover
            key, subkey = jax.random.split(key)
            mask = jax.random.uniform(subkey, parent1.shape) > 0.5
            child = jnp.where(mask, parent1, parent2)
            
            # Mutation
            key, subkey = jax.random.split(key)
            mutation = jax.random.normal(subkey, child.shape) * 0.1
            key, subkey = jax.random.split(key)
            mutation_mask = jax.random.uniform(subkey, child.shape) < 0.1
            child = child + jnp.where(mutation_mask, mutation, 0.0)
            
            new_population.append(child)
        
        self.population = jnp.array(new_population[:self.population_size])
        self.generation += 1
    
    def get_best(self) -> Tuple[jnp.ndarray, float]:
        """Return best genome and its fitness"""
        best_idx = jnp.argmax(self.fitness_scores)
        return self.population[best_idx], self.fitness_scores[best_idx]


def create_fourier_memory_task():
    """Create the Fourier memory reconstruction task"""
    
    np.random.seed(42)
    n_memories = 5
    n_points = 64
    memories = []
    
    for i in range(n_memories):
        t = np.linspace(0, 2 * np.pi, n_points)
        signal = np.sin((i + 1) * t) + 0.3 * np.sin((i + 2) * 3 * t)
        memories.append(signal)
    
    memories = jnp.array(memories)
    
    # Encode to frequency domain
    freq_memories = jnp.fft.fft(memories, axis=1)
    
    # Create damaged versions (remove 20% of frequencies)
    damaged_freq = freq_memories.copy()
    damage_start = n_points // 4
    damage_end = damage_start + n_points // 5
    damaged_freq = damaged_freq.at[:, damage_start:damage_end].set(0)
    
    # Naive reconstruction (baseline)
    naive_reconstruction = jnp.real(jnp.fft.ifft(damaged_freq, axis=1))
    
    return memories, freq_memories, damaged_freq, naive_reconstruction


def run_hybrid_evolution():
    """Main execution with evolved filter architecture"""
    
    print("=" * 70)
    print("JAX HYBRID NEUROEVOLUTION - EVOLVED FILTER ARCHITECTURE")
    print("Agent Generates Filters, Not IFFT Replacements")
    print("=" * 70)
    print()
    
    # Create task
    print("[TASK] Fourier Memory Reconstruction")
    print("-" * 70)
    memories, freq_memories, damaged_freq, naive_recon = create_fourier_memory_task()
    n_memories, n_points = memories.shape
    print(f"Memories: {n_memories}")
    print(f"Points per memory: {n_points}")
    print(f"Network: {n_points*2} → 64 → {n_points*2} (filter generator)")
    print()
    
    # Setup evolution with improved hyperparameters
    evolution = HybridEvolution(
        n_frequencies=n_points,
        hidden_size=64,
        population_size=50,  # Larger population for better exploration
        elite_fraction=0.2,  # Keep best 20%
        gradient_steps=10,   # More gradient refinement steps
        learning_rate=0.01   # Higher learning rate for faster convergence
    )
    
    # Fitness function
    def fitness_fn(genome):
        total_error = 0.0
        for damaged_fft, goal_signal in zip(damaged_freq, memories):
            reconstructed = evolution.apply_filter_and_reconstruct(genome, damaged_fft)
            error = jnp.sum((reconstructed - goal_signal) ** 2)
            total_error += error
        
        avg_error = total_error / len(memories)
        return 1.0 / (1.0 + avg_error)
    
    # Evolution loop
    print("[EVOLUTION] Evolving Filter-Generating Agents")
    print("-" * 70)
    generations = 200  # Quick test to see if trend continues
    start_time = time.time()
    
    for gen in range(generations):
        evolution.evolve_generation(fitness_fn, damaged_freq, memories, use_gradients=True)
        
        if gen % 10 == 0 or gen == generations - 1:
            best_genome, best_fitness = evolution.get_best()
            avg_fitness = jnp.mean(evolution.fitness_scores)
            
            print(f"Gen {gen:3d}/{generations}: Best={best_fitness:.4f}, Avg={avg_fitness:.4f}")
    
    elapsed = time.time() - start_time
    print(f"\n✓ Evolution completed in {elapsed:.1f}s")
    print()
    
    # Test best agent
    print("[RESULTS] Best Evolved Filter Agent")
    print("-" * 70)
    best_genome, best_fitness = evolution.get_best()
    
    # Apply best agent to each memory
    evolved_reconstructions = []
    for damaged_fft in damaged_freq:
        reconstructed = evolution.apply_filter_and_reconstruct(best_genome, damaged_fft)
        evolved_reconstructions.append(reconstructed)
    evolved_reconstructions = jnp.array(evolved_reconstructions)
    
    naive_mse = jnp.mean((naive_recon - memories) ** 2)
    evolved_mse = jnp.mean((evolved_reconstructions - memories) ** 2)
    
    print(f"Naive reconstruction MSE:  {naive_mse:.6f}")
    print(f"Evolved reconstruction MSE: {evolved_mse:.6f}")
    
    if evolved_mse < naive_mse:
        print(f"Improvement: {naive_mse / evolved_mse:.2f}x BETTER ✓")
    else:
        print(f"Performance: {evolved_mse / naive_mse:.2f}x worse (needs more training)")
    print()
    
    # Show example
    print("Example reconstruction (Memory 0, first 5 points):")
    print(f"  Original:  {memories[0, :5]}")
    print(f"  Naive:     {naive_recon[0, :5]}")
    print(f"  Evolved:   {evolved_reconstructions[0, :5]}")
    print()
    
    print("=" * 70)
    print("ARCHITECTURE SUMMARY")
    print("=" * 70)
    print("✓ Agent GENERATES filters (not replaces IFFT)")
    print("✓ Damaged FFT → Neural Net → Filter → Apply → IFFT → Signal")
    print("✓ Gradients flow through: IFFT ← multiply ← filter ← network")
    print("✓ GA explores filter-generating strategies")
    print("✓ Gradient descent refines filter quality")
    print(f"✓ Final fitness: {best_fitness:.4f}")
    print("=" * 70)


if __name__ == "__main__":
    run_hybrid_evolution()

