
"""
MAHALANOBIS-BASED NEUROEVOLUTION

Uses Mahalanobis distance instead of MSE for fitness evaluation.
Accounts for correlations between frequency modes!
"""

import jax
import jax.numpy as jnp
from jax import grad
import numpy as np
import time
from jax_hybrid_neuroevolution import FilterNetwork, create_test_signals
from mahalanobis_analysis import (
    compute_covariance_matrix,
    mahalanobis_distance,
    detect_frequency_anomalies
)

jax.config.update("jax_enable_x64", True)


def mahalanobis_fitness_function(genome: jnp.ndarray,
                                 damaged_fft: jnp.ndarray,
                                 goal_signal: jnp.ndarray,
                                 network: FilterNetwork,
                                 reference_mean: jnp.ndarray,
                                 reference_cov_inv: jnp.ndarray) -> float:
    """
    Fitness using Mahalanobis distance in frequency domain.
    
    This is correlation-aware unlike MSE!
    """
    # Generate filter
    nn_input = jnp.concatenate([damaged_fft.real, damaged_fft.imag])
    filter_output = FilterNetwork.forward(
        genome, nn_input,
        network.input_size, network.hidden_size, network.output_size
    )
    
    # Apply filter
    n_freqs = len(damaged_fft)
    filter_complex = filter_output[:n_freqs] + 1j * filter_output[n_freqs:]
    filtered_fft = damaged_fft * filter_complex
    
    # Reconstruct
    reconstructed = jnp.fft.ifft(filtered_fft).real
    
    # Compare in frequency domain with Mahalanobis distance
    goal_fft = jnp.fft.fft(goal_signal)
    error_fft = filtered_fft - goal_fft
    error_vec = jnp.concatenate([error_fft.real, error_fft.imag])
    
    # Mahalanobis distance of error
    m_dist = mahalanobis_distance(error_vec, reference_mean, reference_cov_inv)
    
    return -m_dist  # Negative for maximization


def run_comparison_experiment():
    """Compare MSE-based vs Mahalanobis-based evolution"""
    
    print("=" * 70)
    print("MAHALANOBIS VS MSE NEUROEVOLUTION COMPARISON")
    print("=" * 70)
    
    # Create test data
    signals = create_test_signals(n_signals=10, n_points=64)
    n_signals, n_points = signals.shape
    
    # Encode to frequency
    fft_signals = jnp.fft.fft(signals, axis=1)
    
    # Create damaged versions
    damaged_ffts = []
    for fft_signal in fft_signals:
        damaged = fft_signal.copy()
        damaged = damaged.at[15:25].set(0.0 + 0.0j)
        damaged_ffts.append(damaged)
    damaged_ffts = jnp.array(damaged_ffts)
    
    # Build reference distribution for Mahalanobis
    print("\n[SETUP] Computing reference distribution...")
    ref_real = jnp.real(fft_signals)
    ref_imag = jnp.imag(fft_signals)
    ref_data = jnp.concatenate([ref_real, ref_imag], axis=1)
    
    reference_mean = jnp.zeros(n_points * 2)  # Error centered at zero
    reference_cov = compute_covariance_matrix(ref_data, regularization=1e-4)
    reference_cov_inv = jnp.linalg.inv(reference_cov)
    
    print(f"  Reference covariance: {reference_cov.shape}")
    print(f"  Condition number: {jnp.linalg.cond(reference_cov):.2e}")
    
    # Test both fitness functions
    network = FilterNetwork(
        input_size=n_points * 2,
        hidden_size=32,
        output_size=n_points * 2
    )
    
    # Random genome for testing
    genome = jax.random.normal(jax.random.PRNGKey(42), (network.total_params,))
    
    # MSE fitness
    def mse_fitness(g):
        total_error = 0.0
        for damaged_fft, goal_signal in zip(damaged_ffts, signals):
            nn_input = jnp.concatenate([damaged_fft.real, damaged_fft.imag])
            filter_output = FilterNetwork.forward(
                g, nn_input,
                network.input_size, network.hidden_size, network.output_size
            )
            filter_complex = filter_output[:n_points] + 1j * filter_output[n_points:]
            filtered_fft = damaged_fft * filter_complex
            reconstructed = jnp.fft.ifft(filtered_fft).real
            error = jnp.sum((reconstructed - goal_signal) ** 2)
            total_error += error
        return -total_error / len(signals)
    
    # Mahalanobis fitness
    def maha_fitness(g):
        total_dist = 0.0
        for damaged_fft, goal_signal in zip(damaged_ffts, signals):
            dist = mahalanobis_fitness_function(
                g, damaged_fft, goal_signal, network,
                reference_mean, reference_cov_inv
            )
            total_dist += dist
        return total_dist / len(signals)
    
    print("\n[COMPARISON] Testing fitness functions...")
    print("-" * 70)
    
    mse_fit = mse_fitness(genome)
    maha_fit = maha_fitness(genome)
    
    print(f"MSE-based fitness:         {mse_fit:.6f}")
    print(f"Mahalanobis-based fitness: {maha_fit:.6f}")
    
    # Test gradient computation
    print("\n[GRADIENTS] Computing gradients...")
    mse_grad = grad(mse_fitness)(genome)
    maha_grad = grad(maha_fitness)(genome)
    
    print(f"MSE gradient norm:         {jnp.linalg.norm(mse_grad):.6f}")
    print(f"Mahalanobis gradient norm: {jnp.linalg.norm(maha_grad):.6f}")
    
    # Correlation between gradients
    grad_corr = jnp.corrcoef(mse_grad, maha_grad)[0, 1]
    print(f"Gradient correlation:      {grad_corr:.4f}")
    
    print(f"\n{'='*70}")
    print("INSIGHTS:")
    print("=" * 70)
    print("✓ Mahalanobis fitness accounts for mode correlations")
    print("✓ Gradients are computable (differentiable through Mahalanobis)")
    print("✓ Different gradient directions → different learned strategies")
    print(f"✓ Correlation {grad_corr:.2f} suggests {'similar' if abs(grad_corr) > 0.5 else 'different'} optimization paths")
    
    if abs(grad_corr) < 0.5:
        print("\n⚡ Low correlation → Mahalanobis may discover different solutions!")
    
    print("=" * 70)


if __name__ == "__main__":
    run_comparison_experiment()

