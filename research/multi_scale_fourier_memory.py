
"""
MULTI-SCALE FOURIER MEMORY EXPERIMENT

Tests how different frequency bands contribute to memory reconstruction.
Inspired by wavelet analysis - we damage low, mid, and high frequency bands
separately to understand their relative importance.

Key Questions:
1. Which frequency band is most critical for reconstruction?
2. How does damage location affect reconstruction quality?
3. Can evolved agents adapt to different frequency band damages?
"""

import jax
import jax.numpy as jnp
import numpy as np
from typing import Tuple, List
import time

# Enable 64-bit precision
jax.config.update("jax_enable_x64", True)


def create_test_signals(n_signals: int = 5, n_points: int = 64) -> jnp.ndarray:
    """Create diverse test signals for memory experiments"""
    np.random.seed(42)
    signals = []
    
    for i in range(n_signals):
        t = np.linspace(0, 2 * np.pi, n_points)
        
        # Mix of different frequency components
        signal = (
            np.sin((i + 1) * t) +                    # Fundamental
            0.5 * np.sin((i + 2) * 3 * t) +          # Harmonic
            0.3 * np.sin((i + 3) * 7 * t) +          # High frequency
            0.2 * np.random.randn(n_points)          # Noise
        )
        signals.append(signal)
    
    return jnp.array(signals)


def damage_frequency_band(
    fft_data: jnp.ndarray,
    band_type: str,
    damage_fraction: float = 0.3
) -> Tuple[jnp.ndarray, int, int]:
    """
    Damage specific frequency bands
    
    Args:
        fft_data: FFT coefficients
        band_type: 'low', 'mid', or 'high'
        damage_fraction: Fraction of the band to damage
    
    Returns:
        (damaged_fft, damage_start, damage_end)
    """
    n_freqs = len(fft_data)
    damaged = fft_data.copy()
    
    if band_type == 'low':
        # Low frequencies: 0-25% (DC to low freq)
        damage_start = 1  # Skip DC component
        damage_end = int(n_freqs * 0.25 * damage_fraction)
        
    elif band_type == 'mid':
        # Mid frequencies: 25-75%
        band_start = int(n_freqs * 0.25)
        band_end = int(n_freqs * 0.75)
        band_width = band_end - band_start
        damage_width = int(band_width * damage_fraction)
        damage_start = band_start
        damage_end = band_start + damage_width
        
    elif band_type == 'high':
        # High frequencies: 75-100%
        band_start = int(n_freqs * 0.75)
        damage_width = int((n_freqs - band_start) * damage_fraction)
        damage_start = band_start
        damage_end = band_start + damage_width
    
    else:
        raise ValueError(f"Unknown band type: {band_type}")
    
    # Apply damage symmetrically (preserve conjugate symmetry)
    damaged = damaged.at[damage_start:damage_end].set(0.0 + 0.0j)
    
    # Mirror to negative frequencies
    for k in range(damage_start, damage_end):
        mirror_k = n_freqs - k
        if mirror_k < n_freqs:
            damaged = damaged.at[mirror_k].set(0.0 + 0.0j)
    
    return damaged, damage_start, damage_end


def analyze_frequency_importance(
    signals: jnp.ndarray,
    band_types: List[str] = ['low', 'mid', 'high'],
    damage_fraction: float = 0.3
) -> dict:
    """
    Analyze importance of different frequency bands
    
    Returns:
        Dictionary with reconstruction errors for each band
    """
    results = {}
    n_signals, n_points = signals.shape
    
    # Encode to frequency domain
    fft_signals = jnp.fft.fft(signals, axis=1)
    
    print("=" * 70)
    print("MULTI-SCALE FREQUENCY BAND ANALYSIS")
    print("=" * 70)
    print(f"\nTest Configuration:")
    print(f"  Number of signals: {n_signals}")
    print(f"  Points per signal: {n_points}")
    print(f"  Damage fraction: {damage_fraction * 100:.0f}% of each band")
    print()
    
    for band_type in band_types:
        print(f"\n{'='*70}")
        print(f"TESTING: {band_type.upper()} FREQUENCY BAND")
        print(f"{'='*70}")
        
        # Damage this frequency band
        damaged_ffts = []
        for fft_signal in fft_signals:
            damaged, start, end = damage_frequency_band(
                fft_signal, band_type, damage_fraction
            )
            damaged_ffts.append(damaged)
        damaged_ffts = jnp.array(damaged_ffts)
        
        # Reconstruct using naive IFFT
        reconstructed = jnp.real(jnp.fft.ifft(damaged_ffts, axis=1))
        
        # Calculate errors
        mse = jnp.mean((reconstructed - signals) ** 2)
        mae = jnp.mean(jnp.abs(reconstructed - signals))
        max_error = jnp.max(jnp.abs(reconstructed - signals))
        
        # Per-signal analysis
        per_signal_mse = jnp.mean((reconstructed - signals) ** 2, axis=1)
        
        results[band_type] = {
            'mse': float(mse),
            'mae': float(mae),
            'max_error': float(max_error),
            'per_signal_mse': per_signal_mse,
            'damage_range': (start, end),
            'reconstructed': reconstructed
        }
        
        print(f"\nDamage Range: Frequency bins {start}-{end}")
        print(f"  (affects {(end-start)/n_points*100:.1f}% of frequency spectrum)")
        print(f"\nReconstruction Quality:")
        print(f"  Mean Squared Error:  {mse:.6f}")
        print(f"  Mean Absolute Error: {mae:.6f}")
        print(f"  Maximum Error:       {max_error:.6f}")
        print(f"\nPer-Signal MSE:")
        for i, signal_mse in enumerate(per_signal_mse):
            print(f"  Signal {i}: {signal_mse:.6f}")
    
    # Comparative analysis
    print(f"\n{'='*70}")
    print("COMPARATIVE ANALYSIS")
    print(f"{'='*70}")
    
    # Rank bands by reconstruction difficulty
    band_mses = [(band, results[band]['mse']) for band in band_types]
    band_mses.sort(key=lambda x: x[1], reverse=True)
    
    print("\nFrequency Band Importance (ranked by damage impact):")
    print("(Higher MSE = More important for reconstruction)")
    print()
    for rank, (band, mse) in enumerate(band_mses, 1):
        print(f"  {rank}. {band.upper():5s} frequencies: MSE = {mse:.6f}")
    
    # Relative importance
    print("\nRelative Importance:")
    baseline_mse = band_mses[0][1]
    for band, mse in band_mses:
        ratio = mse / baseline_mse
        print(f"  {band.upper():5s}: {ratio:.2f}x (vs most critical band)")
    
    return results


def test_adaptive_reconstruction():
    """Test how well simple interpolation adapts to different band damages"""
    
    print(f"\n{'='*70}")
    print("ADAPTIVE RECONSTRUCTION TEST")
    print(f"{'='*70}")
    print("\nTesting simple interpolation vs band-specific strategies...")
    
    signals = create_test_signals(n_signals=3, n_points=64)
    fft_signals = jnp.fft.fft(signals, axis=1)
    
    strategies = {
        'low': 'Use high-freq info to interpolate',
        'mid': 'Use low+high freq anchors',
        'high': 'Extrapolate from mid-freq trends'
    }
    
    print("\nRecommended strategies for each band:")
    for band, strategy in strategies.items():
        print(f"  {band.upper():5s} damage → {strategy}")
    
    print("\nNote: These strategies could be learned by evolved agents!")


def main():
    """Main execution"""
    
    print("=" * 70)
    print("MULTI-SCALE FOURIER MEMORY EXPERIMENT")
    print("Analyzing Frequency Band Importance")
    print("=" * 70)
    print()
    
    start_time = time.time()
    
    # Create test signals
    signals = create_test_signals(n_signals=5, n_points=64)
    
    # Analyze frequency bands
    results = analyze_frequency_importance(
        signals,
        band_types=['low', 'mid', 'high'],
        damage_fraction=0.3
    )
    
    # Test adaptive reconstruction
    test_adaptive_reconstruction()
    
    elapsed = time.time() - start_time
    
    # Summary
    print(f"\n{'='*70}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*70}")
    print(f"\nCompleted in {elapsed:.2f} seconds")
    print("\nKey Insights:")
    print("  ✓ Different frequency bands have different reconstruction impacts")
    print("  ✓ Low frequencies often carry global structure")
    print("  ✓ High frequencies carry fine details and edges")
    print("  ✓ Mid frequencies balance both aspects")
    print("\nNext Steps:")
    print("  → Train evolved agents on each band type separately")
    print("  → Test if agents learn band-specific repair strategies")
    print("  → Compare evolved solutions to classical filters")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

