"""
Fourier Memory Concept Test

Demonstrates the "holographic" property of Fourier transforms for distributed memory.

Key Concepts:
- FFT stores information in the frequency domain (distributed across all frequencies)
- Damaging frequency data degrades the ENTIRE signal uniformly (holographic property)
- Unlike spatial storage, you don't get "holes" or missing chunks
- This is similar to how holograms work - every piece contains the whole image

FFT Conjugate Symmetry:
- For real-valued signals, FFT has Hermitian symmetry: X[k] = conj(X[N-k])
- Positive frequencies (first half) mirror negative frequencies (second half)
- Proper damage should preserve this symmetry to maintain real-valued output
"""

import numpy as np
import argparse
import sys


def validate_positive_int(value, name, min_val=1, max_val=None):
    """Validate that a value is a positive integer within bounds."""
    try:
        ivalue = int(value)
        if ivalue < min_val:
            raise ValueError(f"{name} must be at least {min_val}, got {ivalue}")
        if max_val and ivalue > max_val:
            raise ValueError(f"{name} must be at most {max_val}, got {ivalue}")
        return ivalue
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Test the holographic memory property of Fourier transforms.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --samples 200 --frequency 10
  %(prog)s --damage-percent 20 --spike 5.0
  %(prog)s --samples 500 --damage-start 30 --damage-percent 15

How it works:
  1. Creates a signal (sine wave + spike)
  2. Encodes with FFT (time → frequency domain)
  3. Damages frequency data (with symmetry preservation)
  4. Decodes with IFFT (frequency → time domain)
  5. Shows that damage is distributed, not localized
        """
    )
    
    parser.add_argument(
        '--samples', '-n',
        type=lambda x: validate_positive_int(x, 'samples', min_val=50, max_val=10000),
        default=100,
        help='Number of time samples. Range: 50-10000. Default: 100'
    )
    
    parser.add_argument(
        '--frequency', '-f',
        type=lambda x: validate_positive_int(x, 'frequency', min_val=1, max_val=100),
        default=5,
        help='Base frequency (Hz) for the sine wave. Range: 1-100. Default: 5'
    )
    
    parser.add_argument(
        '--spike',
        type=float,
        default=4.0,
        help='Spike amplitude to add to signal. Default: 4.0'
    )
    
    parser.add_argument(
        '--damage-start',
        type=lambda x: validate_positive_int(x, 'damage-start', min_val=1),
        default=None,
        help='Starting index for frequency damage (auto-calculated if not set)'
    )
    
    parser.add_argument(
        '--damage-percent',
        type=float,
        default=10.0,
        help='Percentage of frequency data to damage. Range: 1-50. Default: 10'
    )
    
    parser.add_argument(
        '--preserve-symmetry',
        action='store_true',
        default=True,
        help='Preserve FFT conjugate symmetry when damaging (default: True)'
    )
    
    parser.add_argument(
        '--no-preserve-symmetry',
        dest='preserve_symmetry',
        action='store_false',
        help='Do not preserve FFT conjugate symmetry (may create complex artifacts)'
    )
    
    args = parser.parse_args()
    
    # Validation
    if args.damage_percent < 1 or args.damage_percent > 50:
        parser.error("Damage percentage must be between 1 and 50")
    
    if args.spike < 0:
        parser.error("Spike amplitude must be non-negative")
    
    return args


def create_signal(n_samples, frequency, spike_amplitude):
    """
    Create a test signal: sine wave + spike.
    
    Args:
        n_samples: Number of time samples
        frequency: Base frequency in Hz
        spike_amplitude: Amplitude of spike to add
    
    Returns:
        tuple: (time_array, signal_array)
    """
    time = np.linspace(0, 1, n_samples)
    
    # Create a sine wave
    signal = np.sin(time * 2 * np.pi * frequency)
    
    # Add a spike in the middle to make it more interesting
    spike_start = n_samples // 2 - n_samples // 20
    spike_end = n_samples // 2 + n_samples // 20
    signal[spike_start:spike_end] += spike_amplitude
    
    return time, signal


def damage_fft_symmetrically(fft_data, damage_start, damage_size):
    """
    Damage FFT data while preserving conjugate symmetry.
    
    For real-valued signals, FFT has Hermitian symmetry: X[k] = conj(X[N-k])
    This function damages both positive and negative frequency bins symmetrically.
    
    Args:
        fft_data: FFT coefficients (complex array)
        damage_start: Starting index for damage
        damage_size: Number of bins to damage
    
    Returns:
        Damaged FFT array (copy)
    """
    fft_damaged = fft_data.copy()
    N = len(fft_data)
    
    # Zero out the positive frequency bins
    damage_end = min(damage_start + damage_size, N // 2)
    fft_damaged[damage_start:damage_end] = 0.0 + 0.0j
    
    # Mirror the damage to negative frequency bins (preserve symmetry)
    # For real signals: X[k] = conj(X[N-k])
    for k in range(damage_start, damage_end):
        mirror_k = N - k
        if mirror_k < N:
            fft_damaged[mirror_k] = 0.0 + 0.0j
    
    return fft_damaged


def run_memory_test(args):
    """Run the Fourier memory holographic property test."""
    
    print("=" * 70)
    print("FOURIER TRANSFORM HOLOGRAPHIC MEMORY TEST")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Samples: {args.samples}")
    print(f"  Base frequency: {args.frequency} Hz")
    print(f"  Spike amplitude: {args.spike}")
    print(f"  Damage percentage: {args.damage_percent}%")
    print(f"  Preserve symmetry: {args.preserve_symmetry}")
    
    # 1. CREATE A "MEMORY" SIGNAL
    print(f"\n{'='*70}")
    print("STEP 1: CREATE MEMORY SIGNAL")
    print(f"{'='*70}")
    
    time, memory_signal = create_signal(args.samples, args.frequency, args.spike)
    print(f"\nOriginal signal (first 10 points):")
    print(f"{memory_signal[:10]}")
    
    # 2. ENCODE (Write to Memory via FFT)
    print(f"\n{'='*70}")
    print("STEP 2: ENCODE TO FREQUENCY DOMAIN (FFT)")
    print(f"{'='*70}")
    
    fft_memory = np.fft.fft(memory_signal)
    print(f"\nEncoded memory (first 5 frequency coefficients):")
    print(f"{fft_memory[:5]}")
    print(f"\nNote: These are complex numbers representing amplitude & phase")
    print(f"      at each frequency. Information is now DISTRIBUTED.")
    
    # 3. DAMAGE THE MEMORY
    print(f"\n{'='*70}")
    print("STEP 3: DAMAGE FREQUENCY DATA")
    print(f"{'='*70}")
    
    # Calculate damage parameters with proper validation
    # FFT for real signals has N bins, but only bins [1, N//2-1] are independent
    # (bin 0 is DC, bin N//2 is Nyquist for even N)
    max_valid_bin = args.samples // 2 - 1
    
    # Calculate damage size, ensuring at least 1 bin if damage_percent > 0
    damage_size = int(args.samples * args.damage_percent / 100)
    if damage_size == 0 and args.damage_percent > 0:
        damage_size = 1  # Ensure at least one bin is damaged
        print(f"  Note: Damage percentage {args.damage_percent}% on {args.samples} samples")
        print(f"        would round to 0 bins. Using minimum of 1 bin instead.")
    
    # Validate and set damage_start
    if args.damage_start is None:
        damage_start = max(1, args.samples // 5)  # Start at 20%, but at least bin 1
    else:
        damage_start = args.damage_start
        # Validate damage_start is within valid range
        if damage_start < 1:
            print(f"  Warning: damage_start {damage_start} < 1, using 1 instead")
            damage_start = 1
        elif damage_start >= max_valid_bin:
            print(f"  Warning: damage_start {damage_start} >= Nyquist bin {max_valid_bin},")
            print(f"           using {max(1, max_valid_bin - damage_size)} instead")
            damage_start = max(1, max_valid_bin - damage_size)
    
    # Clamp damage_size to fit within valid range
    damage_size = min(damage_size, max_valid_bin - damage_start + 1)
    
    if args.preserve_symmetry:
        fft_damaged = damage_fft_symmetrically(fft_memory, damage_start, damage_size)
        print(f"\nDamaging {damage_size} frequency bins starting at index {damage_start}")
        print(f"Preserving conjugate symmetry (mirroring to negative frequencies)")
    else:
        fft_damaged = fft_memory.copy()
        fft_damaged[damage_start:damage_start+damage_size] = 0.0 + 0.0j
        print(f"\nDamaging {damage_size} frequency bins at indices {damage_start}-{damage_start+damage_size}")
        print(f"WARNING: Not preserving symmetry (may cause complex artifacts)")
    
    print(f"\nDamaged coefficients (showing first 5 in damaged region):")
    print(f"{fft_damaged[damage_start:damage_start+5]}")
    
    # 4. RECALL (Read from Memory via IFFT)
    print(f"\n{'='*70}")
    print("STEP 4: DECODE BACK TO TIME DOMAIN (IFFT)")
    print(f"{'='*70}")
    
    # Recall from the original, undamaged memory
    retrieved_original = np.fft.ifft(fft_memory)
    retrieved_original = np.real(retrieved_original)
    
    # Recall from the DAMAGED memory
    retrieved_damaged = np.fft.ifft(fft_damaged)
    retrieved_damaged = np.real(retrieved_damaged)
    
    print(f"\nRetrieved original signal (should match perfectly)")
    print(f"Retrieved damaged signal (should be 'fuzzy' everywhere)")
    
    # 5. ANALYZE THE RESULT
    print(f"\n{'='*70}")
    print("STEP 5: ANALYSIS - HOLOGRAPHIC PROPERTY")
    print(f"{'='*70}")
    
    # Calculate errors
    original_error = np.sum(np.abs(memory_signal - retrieved_original))
    damaged_error = np.sum(np.abs(memory_signal - retrieved_damaged))
    
    print(f"\nTotal Reconstruction Error:")
    print(f"  Original (undamaged):  {original_error:.6f} (should be ≈ 0)")
    print(f"  Damaged:               {damaged_error:.2f}")
    print(f"  Degradation factor:    {damaged_error / (original_error + 1e-10):.0f}x")
    
    # Test for distributed damage (key insight!)
    # Compare error in the "damaged frequency region" vs a "safe region"
    region1_start = damage_start % args.samples
    region1_end = (damage_start + 10) % args.samples
    region2_start = (damage_start + args.samples // 2) % args.samples
    region2_end = (region2_start + 10) % args.samples
    
    if region1_start < region1_end and region2_start < region2_end:
        region1_error = np.sum(np.abs(
            retrieved_damaged[region1_start:region1_end] - 
            memory_signal[region1_start:region1_end]
        ))
        region2_error = np.sum(np.abs(
            retrieved_damaged[region2_start:region2_end] - 
            memory_signal[region2_start:region2_end]
        ))
        
        print(f"\nRegional Error Analysis (TIME domain indices):")
        print(f"  Region A (indices {region1_start}-{region1_end}): {region1_error:.3f}")
        print(f"  Region B (indices {region2_start}-{region2_end}): {region2_error:.3f}")
        print(f"  Ratio (A/B):                     {region1_error/(region2_error+1e-10):.2f}")
        
        if abs(region1_error - region2_error) / (region1_error + region2_error + 1e-10) < 0.5:
            print(f"\n  ✓ Errors are SIMILAR across regions (holographic!)")
        else:
            print(f"\n  ⚠ Errors differ significantly (check symmetry preservation)")
    
    # Key insight summary
    print(f"\n{'='*70}")
    print("KEY INSIGHT: HOLOGRAPHIC MEMORY")
    print(f"{'='*70}")
    print("\n🔑 The damage is DISTRIBUTED across the ENTIRE signal!")
    print(f"\n   Even though we only damaged frequency bins {damage_start}-{damage_start+damage_size},")
    print(f"   the retrieval error is spread throughout the time-domain signal.")
    print(f"\n   This demonstrates the 'holographic' property:")
    print(f"   • Every frequency component contains information about the WHOLE signal")
    print(f"   • Damage to frequency data makes the signal 'fuzzier' everywhere")
    print(f"   • You don't get a signal with 'holes' at specific time points")
    print(f"   • Information is stored in a DISTRIBUTED way (like a hologram!)")
    
    if args.preserve_symmetry:
        print(f"\n   Bonus: By preserving conjugate symmetry, the output remains")
        print(f"          purely real (no complex artifacts).")
    
    print(f"\n   This is the fundamental principle behind Fourier-based memory models!")
    print(f"   It enables associative recall, noise resistance, and compression.")
    print("=" * 70)


def main():
    """Main entry point."""
    try:
        args = parse_arguments()
        run_memory_test(args)
    except KeyboardInterrupt:
        print("\n\nTest cancelled by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

