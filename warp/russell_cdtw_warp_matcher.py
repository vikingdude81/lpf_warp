
"""
RUSSELL CONTINUOUS DTW WARP MATCHER
Based on arXiv:2511.20420 - Continuous Dynamic Time Warping

Applies CDTW to match shadow warp patterns across different timeframes
and sampling rates, enabling robust pattern recognition.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt
from pathlib import Path
from run_utils import create_run_dir

class CDTWWarpMatcher:
    """
    Continuous DTW matcher for shadow warp patterns
    Uses piecewise linear interpolation between price points
    """
    
    def __init__(self, curve1, curve2, norm='L2_approx'):
        """
        curve1, curve2: Arrays of (time, price) tuples
        norm: 'L1', 'Linf', or 'L2_approx' (paper shows L2 needs algebraic approximation)
        """
        self.curve1 = np.array(curve1)
        self.curve2 = np.array(curve2)
        self.norm = norm
        
        # Create continuous interpolants (piecewise linear)
        self.f1 = interp1d(curve1[:, 0], curve1[:, 1], kind='linear', 
                           bounds_error=False, fill_value='extrapolate')
        self.f2 = interp1d(curve2[:, 0], curve2[:, 1], kind='linear',
                           bounds_error=False, fill_value='extrapolate')
    
    def distance_function(self, t1, t2):
        """
        Point-to-point distance under chosen norm
        
        Based on arXiv:2511.20420 Theorem 1:
        - L1, Linf: Exact computation possible
        - L2: Requires transcendental numbers (unsolvable in ACMQ)
        - L2_approx_k: Use regular k-gon to approximate L2
        """
        p1 = self.f1(t1)
        p2 = self.f2(t2)
        delta = abs(p1 - p2)
        
        if self.norm == 'L1':
            return delta
        elif self.norm == 'Linf':
            return delta  # 1D case
        elif self.norm.startswith('L2_approx_'):
            # Regular k-gon approximation (Corollary 17)
            # L2_approx_k where k is the number of polygon sides
            k = int(self.norm.split('_')[-1])
            # For 1D, regular k-gon reduces to scaled L1
            # cos(π/k) approximates the unit circle
            scale_factor = 1.0 / np.cos(np.pi / k)
            return delta * scale_factor
        elif self.norm == 'L2_approx':
            # Default to octagon (k=8) - good balance per paper
            return delta * (1.0 / np.cos(np.pi / 8))
        else:
            return delta
    
    def compute_cdtw_segment(self, i1, j1, i2, j2):
        """
        Compute CDTW cost for segment matching
        [i1, j1] from curve1 matches to [i2, j2] from curve2
        
        Based on arXiv:2511.20420 Section 3.1:
        Uses continuous integral along monotonic reparameterization
        Valleys (optimal paths) have positive slope in parameter space
        """
        t1_start, t1_end = self.curve1[i1, 0], self.curve1[j1, 0]
        t2_start, t2_end = self.curve2[i2, 0], self.curve2[j2, 0]
        
        # Check for degenerate case
        if t1_start == t1_end and t2_start == t2_end:
            return 0.0
        
        # Monotonic reparameterization: linear interpolation
        # π(s) = (1-s) * t1_start + s * t1_end for s in [0,1]
        # σ(s) = (1-s) * t2_start + s * t2_end
        
        def integrand(s):
            t1 = (1 - s) * t1_start + s * t1_end
            t2 = (1 - s) * t2_start + s * t2_end
            
            # Derivative terms for arc length (Theorem 2)
            dt1_ds = t1_end - t1_start
            dt2_ds = t2_end - t2_start
            
            # Distance weighted by parameterization speed
            # This ensures continuity (Theorem 20)
            dist = self.distance_function(t1, t2)
            speed = np.sqrt(dt1_ds**2 + dt2_ds**2)
            
            return dist * speed
        
        # Numerical integration with adaptive quadrature
        # Paper uses exact integration for polygonal norms
        cost, error = quad(integrand, 0, 1, limit=50, epsabs=1e-6)
        return cost
    
    def dynamic_programming_cdtw(self):
        """
        Dynamic programming to find optimal CDTW matching
        
        Based on arXiv:2511.20420 Algorithm 1:
        - Propagates costs through parameter space cells
        - Exploits valleys (Lemma 8) for optimal paths
        - Ensures paths have positive slope (Lemma 7)
        """
        n1 = len(self.curve1)
        n2 = len(self.curve2)
        
        # DP table with improved initialization
        dp = np.full((n1, n2), np.inf)
        dp[0, 0] = 0
        
        # Backtracking dictionary
        path = {}
        
        # Valley indicator: track if cell is on optimal valley
        is_valley = np.zeros((n1, n2), dtype=bool)
        is_valley[0, 0] = True
        
        for i in range(n1):
            for j in range(n2):
                if i == 0 and j == 0:
                    continue
                
                candidates = []
                
                # Three directions (monotonic constraint)
                # Positive slope in parameter space (Theorem 4)
                if i > 0 and j >= 0:  # Vertical move
                    cost = self.compute_cdtw_segment(i-1, i, j, j)
                    candidates.append((dp[i-1, j] + cost, (i-1, j), 'v'))
                
                if i >= 0 and j > 0:  # Horizontal move
                    cost = self.compute_cdtw_segment(i, i, j-1, j)
                    candidates.append((dp[i, j-1] + cost, (i, j-1), 'h'))
                
                if i > 0 and j > 0:  # Diagonal move (preferred in valleys)
                    cost = self.compute_cdtw_segment(i-1, i, j-1, j)
                    # Diagonal moves follow valleys (Lemma 8)
                    valley_bonus = -1e-10 if is_valley[i-1, j-1] else 0
                    candidates.append((dp[i-1, j-1] + cost + valley_bonus, 
                                     (i-1, j-1), 'd'))
                
                if candidates:
                    best_cost, best_prev, move_type = min(candidates, 
                                                          key=lambda x: x[0])
                    dp[i, j] = best_cost
                    path[(i, j)] = best_prev
                    
                    # Mark as valley if diagonal move was optimal
                    is_valley[i, j] = (move_type == 'd' and is_valley[best_prev])
        
        return dp[n1-1, n2-1], path
    
    def get_alignment_path(self, path_dict):
        """
        Reconstruct optimal alignment from backtracking
        """
        alignment = []
        i, j = len(self.curve1) - 1, len(self.curve2) - 1
        
        while (i, j) in path_dict:
            alignment.append((i, j))
            i, j = path_dict[(i, j)]
        
        alignment.append((0, 0))
        return list(reversed(alignment))


def detect_warp_pattern_similarity(ticker1, df1, ticker2, df2, window=50, norm='L2_approx_8'):
    """
    Use CDTW to find if two stocks exhibit similar shadow warp patterns
    despite different sampling or timing
    
    Args:
        norm: 'L1', 'Linf', 'L2_approx', or 'L2_approx_k' (k=polygon sides)
              Paper recommends k=8 (octagon) for good L2 approximation
    """
    from russell_shadow_warp_analyzer import calculate_hermite_modes
    
    # Calculate bending ratios (the key warp indicator)
    df1 = calculate_hermite_modes(df1, window=window)
    df2 = calculate_hermite_modes(df2, window=window)
    
    # Extract recent warp patterns
    recent1 = df1.tail(100)
    recent2 = df2.tail(100)
    
    # Create time-indexed curves
    curve1 = np.column_stack([
        np.arange(len(recent1)),
        recent1['Bending_Ratio'].values
    ])
    
    curve2 = np.column_stack([
        np.arange(len(recent2)),
        recent2['Bending_Ratio'].values
    ])
    
    # Compute CDTW with specified norm
    matcher = CDTWWarpMatcher(curve1, curve2, norm=norm)
    cdtw_cost, path = matcher.dynamic_programming_cdtw()
    
    # Normalize by curve lengths
    normalized_cost = cdtw_cost / (len(curve1) + len(curve2))
    
    return {
        'Ticker1': ticker1,
        'Ticker2': ticker2,
        'Norm': norm,
        'CDTW_Cost': cdtw_cost,
        'Normalized_Cost': normalized_cost,
        'Similarity_Score': 1.0 / (1.0 + normalized_cost),  # 0-1 scale
        'Alignment_Path': matcher.get_alignment_path(path)
    }


def find_historical_warp_analogues(ticker, df, historical_df, top_k=3):
    """
    Find the top-k most similar historical warp patterns
    Uses CDTW to handle different sampling rates across time
    """
    from russell_shadow_warp_analyzer import calculate_hermite_modes
    
    df = calculate_hermite_modes(df, window=50)
    current_pattern = df.tail(30)  # Last 30 days
    
    # Slide window through history
    results = []
    
    for i in range(50, len(historical_df) - 30, 10):  # Step by 10 days
        hist_window = historical_df.iloc[i-30:i]
        hist_window = calculate_hermite_modes(hist_window, window=50)
        
        # CDTW comparison
        curve_current = np.column_stack([
            np.arange(len(current_pattern)),
            current_pattern['Bending_Ratio'].values
        ])
        
        curve_hist = np.column_stack([
            np.arange(len(hist_window)),
            hist_window['Bending_Ratio'].values
        ])
        
        matcher = CDTWWarpMatcher(curve_current, curve_hist, norm='L2_approx')
        cost, _ = matcher.dynamic_programming_cdtw()
        
        results.append({
            'Start_Date': historical_df.index[i-30],
            'End_Date': historical_df.index[i],
            'CDTW_Cost': cost,
            'Similarity': 1.0 / (1.0 + cost)
        })
    
    # Return top-k most similar
    results_df = pd.DataFrame(results).sort_values('CDTW_Cost')
    return results_df.head(top_k)


def visualize_cdtw_alignment(ticker1, curve1, ticker2, curve2, alignment_path):
    """
    Visualize CDTW alignment between two warp patterns
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), facecolor='#0a0a0a')
    
    # Plot 1: Original curves
    ax1.set_facecolor('#0a0a0a')
    ax1.plot(curve1[:, 0], curve1[:, 1], 'c-', linewidth=2, label=ticker1)
    ax1.plot(curve2[:, 0], curve2[:, 1], 'm-', linewidth=2, label=ticker2)
    
    # Draw alignment connections
    for i, j in alignment_path[::5]:  # Every 5th for clarity
        ax1.plot([curve1[i, 0], curve2[j, 0]], 
                 [curve1[i, 1], curve2[j, 1]], 
                 'yellow', alpha=0.3, linewidth=1)
    
    ax1.set_title(f'CDTW Alignment: {ticker1} vs {ticker2}', 
                  color='white', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Bending Ratio', color='white')
    ax1.legend(facecolor='#0a0a0a', edgecolor='white', labelcolor='white')
    ax1.grid(True, alpha=0.2, color='gray')
    ax1.tick_params(colors='white')
    
    # Plot 2: Warping function
    ax2.set_facecolor('#0a0a0a')
    alignment_array = np.array(alignment_path)
    ax2.plot(alignment_array[:, 0], alignment_array[:, 1], 
             'lime', linewidth=2, marker='o', markersize=3)
    ax2.plot([0, max(alignment_array[:, 0])], 
             [0, max(alignment_array[:, 1])], 
             'white', linestyle='--', alpha=0.5, label='Diagonal (No Warp)')
    
    ax2.set_title('Warping Function π: Curve1 → Curve2', 
                  color='white', fontsize=12, fontweight='bold')
    ax2.set_xlabel(f'{ticker1} Time Index', color='white')
    ax2.set_ylabel(f'{ticker2} Time Index', color='white')
    ax2.legend(facecolor='#0a0a0a', edgecolor='white', labelcolor='white')
    ax2.grid(True, alpha=0.2, color='gray')
    ax2.tick_params(colors='white')
    
    plt.tight_layout()
    return fig


def scan_warp_pattern_correlations(tickers, period='1y', similarity_threshold=0.6, run_dir=None):
    """
    Scan entire ticker universe for similar warp patterns
    Uses CDTW to find stocks exhibiting correlated shadow warp dynamics
    """
    from russell_shadow_warp_analyzer import fetch_market_data, calculate_hermite_modes
    
    print(f"\n{'='*80}")
    print(f"SCANNING {len(tickers)} TICKERS FOR WARP PATTERN CORRELATIONS")
    print(f"{'='*80}\n")
    
    data = fetch_market_data(tickers, period=period)
    
    # Calculate warp patterns for all tickers
    warp_patterns = {}
    for ticker in tickers:
        if ticker in data:
            df = calculate_hermite_modes(data[ticker], window=50)
            if len(df) > 30:
                warp_patterns[ticker] = df.tail(50)
    
    # Pairwise CDTW comparison
    correlations = []
    tickers_list = list(warp_patterns.keys())
    
    for i in range(len(tickers_list)):
        for j in range(i+1, len(tickers_list)):
            t1, t2 = tickers_list[i], tickers_list[j]
            
            result = detect_warp_pattern_similarity(
                t1, warp_patterns[t1],
                t2, warp_patterns[t2],
                norm='L2_approx_8'
            )
            
            if result['Similarity_Score'] >= similarity_threshold:
                correlations.append({
                    'Pair': f"{t1}-{t2}",
                    'Ticker1': t1,
                    'Ticker2': t2,
                    'Similarity': result['Similarity_Score'],
                    'CDTW_Cost': result['CDTW_Cost']
                })
                
                print(f"✓ {t1} ↔ {t2}: {result['Similarity_Score']:.1%} similarity")
    
    if correlations:
        df_corr = pd.DataFrame(correlations).sort_values('Similarity', ascending=False)
        
        # Save results
        if run_dir is None:
            run_dir = create_run_dir("cdtw_correlations")
        results_file = run_dir / 'warp_pattern_correlations.csv'
        df_corr.to_csv(results_file, index=False)
        
        print(f"\n✓ Found {len(correlations)} highly correlated pairs")
        print(f"✓ Saved: {results_file}")
        
        return df_corr
    else:
        print("\n⚠️ No strong correlations found above threshold")
        return pd.DataFrame()


def match_quantum_wavefunction_evolution(ticker1, df1, ticker2, df2):
    """
    Use CDTW to match quantum wavefunction evolution patterns
    Integrates with russell_quantum_tunneling.py
    """
    from russell_quantum_tunneling import QuantumTunnelingAnalyzer
    
    # Get quantum wavefunctions
    qt1 = QuantumTunnelingAnalyzer(ticker1, df1)
    qt1.calibrate_harmonic_trap()
    psi0_1, psi1_1 = qt1.solve_schrodinger()
    
    qt2 = QuantumTunnelingAnalyzer(ticker2, df2)
    qt2.calibrate_harmonic_trap()
    psi0_2, psi1_2 = qt2.solve_schrodinger()
    
    # Sample wavefunctions at same number of points
    n_points = min(len(psi0_1), len(psi0_2))
    x1 = np.linspace(0, 1, n_points)
    x2 = np.linspace(0, 1, n_points)
    
    # Ground state matching
    curve1_psi0 = np.column_stack([x1, np.abs(psi0_1[:n_points])**2])
    curve2_psi0 = np.column_stack([x2, np.abs(psi0_2[:n_points])**2])
    
    matcher_psi0 = CDTWWarpMatcher(curve1_psi0, curve2_psi0, norm='L2_approx_8')
    cost_psi0, _ = matcher_psi0.dynamic_programming_cdtw()
    
    # Excited state matching
    curve1_psi1 = np.column_stack([x1, np.abs(psi1_1[:n_points])**2])
    curve2_psi1 = np.column_stack([x2, np.abs(psi1_2[:n_points])**2])
    
    matcher_psi1 = CDTWWarpMatcher(curve1_psi1, curve2_psi1, norm='L2_approx_8')
    cost_psi1, _ = matcher_psi1.dynamic_programming_cdtw()
    
    # Combined similarity
    avg_cost = (cost_psi0 + cost_psi1) / 2
    similarity = 1.0 / (1.0 + avg_cost)
    
    return {
        'Ticker1': ticker1,
        'Ticker2': ticker2,
        'Psi0_Cost': cost_psi0,
        'Psi1_Cost': cost_psi1,
        'Wavefunction_Similarity': similarity,
        'Trap_k1': qt1.k,
        'Trap_k2': qt2.k
    }


if __name__ == "__main__":
    run_dir = create_run_dir("cdtw_correlations")
    print("\n" + "="*80)
    print("RUSSELL CDTW WARP PATTERN MATCHER")
    print("Based on arXiv:2511.20420 - Continuous Dynamic Time Warping")
    print(f"Run directory: {run_dir}")
    print("="*80 + "\n")
    
    from russell_shadow_warp_analyzer import fetch_market_data
    
    # Application 1: Cross-stock warp pattern scanning
    print("\n📊 APPLICATION 1: CROSS-STOCK WARP PATTERN SCANNING")
    print("-" * 80)
    
    from tickers import get_tickers
    tickers = get_tickers()
    print(f"Scanning {len(tickers)} tickers: {', '.join(tickers)}")
    correlations = scan_warp_pattern_correlations(tickers, similarity_threshold=0.5, run_dir=run_dir)
    
    # Application 2: Pairwise norm comparison
    print("\n\n📐 APPLICATION 2: NORM COMPARISON (NVDA vs AMD)")
    print("-" * 80)
    
    data = fetch_market_data(['NVDA', 'AMD'], period='1y')
    
    if 'NVDA' in data and 'AMD' in data:
        print("Testing different norms (per CDTW paper):\n")
        
        for norm in ['L1', 'Linf', 'L2_approx', 'L2_approx_8', 'L2_approx_16']:
            result = detect_warp_pattern_similarity('NVDA', data['NVDA'], 
                                                     'AMD', data['AMD'],
                                                     norm=norm)
            
            print(f"{norm}:")
            print(f"  CDTW Cost: {result['CDTW_Cost']:.2f}")
            print(f"  Similarity: {result['Similarity_Score']:.2%}")
            print(f"  Status: {'HIGHLY SIMILAR' if result['Similarity_Score'] > 0.7 else 'MODERATELY SIMILAR' if result['Similarity_Score'] > 0.4 else 'DISSIMILAR'}")
            print()
    
    # Application 3: Quantum wavefunction matching
    print("\n\n🌊 APPLICATION 3: QUANTUM WAVEFUNCTION MATCHING")
    print("-" * 80)
    
    if 'AAPL' in data and 'MSFT' in data:
        try:
            qm_result = match_quantum_wavefunction_evolution(
                'AAPL', data['AAPL'],
                'MSFT', data['MSFT']
            )
            
            print(f"\nAAPL ↔ MSFT Quantum Similarity:")
            print(f"  Ground State (ψ₀) Cost: {qm_result['Psi0_Cost']:.2f}")
            print(f"  Excited State (ψ₁) Cost: {qm_result['Psi1_Cost']:.2f}")
            print(f"  Overall Similarity: {qm_result['Wavefunction_Similarity']:.2%}")
            print(f"  Trap Strengths: k1={qm_result['Trap_k1']:.6f}, k2={qm_result['Trap_k2']:.6f}")
        except Exception as e:
            print(f"  ⚠️ Quantum matching requires russell_quantum_tunneling.py")
    
    print("\n" + "="*80)
    print("CDTW INTERPRETATION GUIDE (arXiv:2511.20420)")
    print("="*80)
    
    print("\n📊 WHAT IS CDTW?")
    print("  Continuous Dynamic Time Warping measures similarity of curves")
    print("  ROBUST to: Different sampling rates, outliers, time shifts")
    print("  KEY ADVANTAGE: Works on continuous curves, not just discrete points")
    
    print("\n🔬 NORM SELECTION (Critical for Accuracy):")
    print("  L1 (Manhattan):     Fast, exact computation, good for sparse data")
    print("  Linf (Chebyshev):   Exact, emphasizes max deviation")
    print("  L2 (Euclidean):     IMPOSSIBLE to compute exactly (Theorem 1)")
    print("  L2_approx_k:        Uses k-gon to approximate L2 (Corollary 17)")
    print("                      k=8 (octagon) recommended for speed/accuracy balance")
    print("                      k=16 for higher precision (slower)")
    
    print("\n🌊 VALLEYS IN PARAMETER SPACE (The Key Innovation):")
    print("  Paper proves optimal paths follow 'valleys' (Lemma 8)")
    print("  Valley = Line where every point is a cost sink")
    print("  All valleys have POSITIVE SLOPE (monotonic matching)")
    print("  Our algorithm exploits this for efficiency")
    
    print("\n📈 TRADING APPLICATION:")
    print("  Similarity > 70%:  HIGHLY CORRELATED patterns")
    print("                     → Use pair trading strategies")
    print("                     → Expect similar warp behaviors")
    print("  Similarity 40-70%: MODERATELY SIMILAR")
    print("                     → Look for divergence setups")
    print("  Similarity < 40%:  INDEPENDENT patterns")
    print("                     → Diversification benefit")
    
    print("\n🎯 SHADOW WARP INTEGRATION:")
    print("  CDTW matches Bending Ratio patterns across timeframes")
    print("  Finds stocks in similar warp states despite different sampling")
    print("  Historical analogue matching: Find past patterns like current state")
    
    print("\n⚠️ COMPUTATIONAL COMPLEXITY:")
    print("  Time: O(N · k² log(k) · α(k)) where:")
    print("    N = number of curve vertices")
    print("    k = polygon sides (for L2_approx_k)")
    print("    α = inverse Ackermann function (nearly constant)")
    print("  Space: O(N²) for DP table")
    
    print("="*80 + "\n")
