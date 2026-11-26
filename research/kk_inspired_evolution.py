
import jax
import jax.numpy as jnp
import numpy as np
from jax_hybrid_neuroevolution import FilterNetwork, create_test_signals

def kk_mode_penalty(filter_coeffs: jnp.ndarray, R: float = 1.0) -> jnp.ndarray:
    """
    Apply Kaluza-Klein style mass penalty to higher modes.
    
    In KK: m_k² = m_0² + (k/R)²
    Here: we penalize higher frequency modes proportionally
    """
    n_modes = len(filter_coeffs) // 2
    mode_indices = jnp.arange(n_modes)
    
    # KK-style mass penalty: higher k → higher "mass"
    mass_penalty = jnp.sqrt(1.0 + (mode_indices / R) ** 2)
    
    # Apply to both real and imaginary parts
    real_penalty = filter_coeffs[:n_modes] / mass_penalty
    imag_penalty = filter_coeffs[n_modes:] / mass_penalty
    
    return jnp.concatenate([real_penalty, imag_penalty])


def fitness_with_kk_penalty(genome: jnp.ndarray,
                            damaged_fft: jnp.ndarray,
                            goal_signal: jnp.ndarray,
                            network: FilterNetwork,
                            kk_radius: float = 10.0) -> float:
    """Fitness function with KK-inspired mode regularization"""
    
    # Network generates filter
    nn_input = jnp.concatenate([damaged_fft.real, damaged_fft.imag])
    filter_output = FilterNetwork.forward(
        genome, nn_input,
        network.input_size, network.hidden_size, network.output_size
    )
    
    # Apply KK penalty to filter
    filter_output = kk_mode_penalty(filter_output, R=kk_radius)
    
    # Reconstruct
    n_freqs = len(damaged_fft)
    filter_complex = filter_output[:n_freqs] + 1j * filter_output[n_freqs:]
    filtered_fft = damaged_fft * filter_complex
    reconstructed = jnp.fft.ifft(filtered_fft).real
    
    # MSE loss
    mse = jnp.mean((reconstructed - goal_signal) ** 2)
    return -mse  # Negative for maximization


if __name__ == "__main__":
    print("=" * 70)
    print("KALUZA-KLEIN INSPIRED FOURIER MEMORY")
    print("=" * 70)
    print("\n🌀 Testing KK-style mode mass regularization")
    print("\nIn KK theory: m_k² = m_0² + (k/R)²")
    print("Higher modes are 'heavier' → harder to excite\n")
    
    # Create test data
    n_points = 64
    signals = create_test_signals(n_signals=5, n_points=n_points)
    
    # Damage 30% of frequencies
    damaged_ffts = []
    for signal in signals:
        fft = jnp.fft.fft(signal)
        mask = np.ones_like(fft)
        mask[int(0.3 * len(fft)):int(0.6 * len(fft))] = 0
        damaged_ffts.append(fft * mask)
    
    damaged_ffts = jnp.array(damaged_ffts)
    
    # Test different KK "radii"
    radii = [1.0, 5.0, 10.0, 50.0]
    
    for R in radii:
        print(f"\n--- Testing KK Radius R = {R:.1f} ---")
        
        # Create network
        network = FilterNetwork(
            input_size=n_points * 2,
            hidden_size=64,
            output_size=n_points * 2
        )
        
        # Random genome for testing
        genome = jax.random.normal(jax.random.PRNGKey(42), (network.total_params,))
        
        # Test fitness
        fitness = fitness_with_kk_penalty(
            genome, damaged_ffts[0], signals[0], network, kk_radius=R
        )
        
        print(f"  Fitness: {fitness:.6f}")
        print(f"  Interpretation: R={R:.1f} means mode k={int(R)} has 2x effective 'mass'")
    
    print("\n" + "=" * 70)
    print("KEY INSIGHT:")
    print("=" * 70)
    print("• Small R → strong penalty on high frequencies (smooth filters)")
    print("• Large R → weak penalty (allow sharp features)")
    print("• This is exactly how KK compactification radius works!")
    print("• Your frequency modes ARE Kaluza-Klein tower states! 🌀")

