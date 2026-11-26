
import jax
import jax.numpy as jnp
from jax_hybrid_neuroevolution import create_test_signals

def coupled_mode_evolution(fft_coeffs: jnp.ndarray, 
                           coupling_strength: float = 0.1,
                           n_steps: int = 10) -> jnp.ndarray:
    """
    Evolve FFT coefficients with KK-style mode coupling.
    
    In KK: g_μ5 mixes 4D motion with 5th dimension
    Here: adjacent frequency modes can exchange energy
    """
    
    def step(coeffs, _):
        """One step of coupled evolution"""
        n = len(coeffs)
        new_coeffs = coeffs.copy()
        
        for i in range(1, n-1):
            # Couple to neighboring modes (like KK gauge field)
            coupling = coupling_strength * (coeffs[i-1] + coeffs[i+1] - 2*coeffs[i])
            new_coeffs = new_coeffs.at[i].add(coupling)
        
        return new_coeffs, new_coeffs
    
    # Run evolution
    final_coeffs, trajectory = jax.lax.scan(step, fft_coeffs, None, length=n_steps)
    return final_coeffs


if __name__ == "__main__":
    print("=" * 70)
    print("KK-STYLE MODE MIXING")
    print("=" * 70)
    print("\n🔗 Simulating gauge-like coupling between frequency modes")
    print("(Like how g_μ5 mixes spacetime with the 5th dimension)\n")
    
    # Create a simple signal
    signals = create_test_signals(n_signals=1, n_points=64)
    signal_fft = jnp.fft.fft(signals[0])
    
    # Test different coupling strengths
    couplings = [0.0, 0.05, 0.1, 0.2]
    
    for coupling in couplings:
        evolved_fft = coupled_mode_evolution(signal_fft, coupling_strength=coupling)
        evolved_signal = jnp.fft.ifft(evolved_fft).real
        
        energy_transfer = jnp.abs(evolved_fft - signal_fft).sum()
        
        print(f"Coupling = {coupling:.2f}:")
        print(f"  Energy transferred between modes: {energy_transfer:.4f}")
        print(f"  Interpretation: Like KK gauge field strength\n")
    
    print("=" * 70)
    print("This shows how 'breaking the circular symmetry' (coupling > 0)")
    print("allows modes to mix - exactly the KK story!")

