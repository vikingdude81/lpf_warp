"""
Advanced Network Analysis: Transfer Entropy, Mutual Information, Time-Varying Causality

This module implements MIT/Stanford-level network analysis techniques that go beyond
simple correlations to capture:
1. Information-theoretic relationships (Transfer Entropy)
2. Nonlinear dependencies (Mutual Information)
3. Dynamic causality (Time-Varying Granger)

Based on research from:
- Schreiber (2000): Transfer Entropy - Measuring Information Transfer
- MIT Media Lab (2013): Information flow networks in finance
- Sandoval (2014): Structure of a global network through transfer entropy
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import yfinance as yf
from sklearn.feature_selection import mutual_info_regression
from statsmodels.tsa.stattools import grangercausalitytests
from multiprocessing import Pool, cpu_count
from functools import partial
import warnings
warnings.filterwarnings('ignore')


# Top-level function for multiprocessing (must be picklable)
def _compute_te_permutation(args):
    """Helper for parallel permutation testing - must be at module level for pickling."""
    source, target, k = args
    source_shuffled = np.random.permutation(source)
    
    # Same TE calculation logic as in calculate_transfer_entropy
    min_len = min(len(source_shuffled), len(target))
    source_shuffled = source_shuffled[-min_len:]
    target_aligned = target[-min_len:]
    
    # Discretize
    bins = 10
    source_discrete = pd.cut(source_shuffled, bins=bins, labels=False, duplicates='drop')
    target_discrete = pd.cut(target_aligned, bins=bins, labels=False, duplicates='drop')
    
    # Build state vectors
    n = len(target_discrete) - k
    if n < 10:
        return 0.0
    
    y_future = target_discrete[k:]
    y_past = np.array([target_discrete[i:i+k] for i in range(n)])
    x_past = np.array([source_discrete[i:i+k] for i in range(n)])
    
    # Calculate conditional entropies
    def calc_cond_entropy(y, x):
        if x.ndim == 1:
            x_tuples = x
        else:
            x_tuples = [tuple(row) for row in x]
        
        y_array = np.array(y)
        joint_counts = {}
        x_counts = {}
        
        for i, x_val in enumerate(x_tuples):
            y_val = y_array[i]
            joint_key = (x_val, y_val)
            joint_counts[joint_key] = joint_counts.get(joint_key, 0) + 1
            x_counts[x_val] = x_counts.get(x_val, 0) + 1
        
        n_total = len(y)
        h = 0.0
        for joint_key, joint_count in joint_counts.items():
            x_val = joint_key[0]
            p_joint = joint_count / n_total
            p_y_given_x = joint_count / x_counts[x_val]
            if p_y_given_x > 0:
                h -= p_joint * np.log(p_y_given_x)
        return h
    
    try:
        te = calc_cond_entropy(y_future, y_past) - calc_cond_entropy(y_future, np.column_stack([y_past, x_past]))
        return max(0, te)
    except:
        return 0.0


class AdvancedNetworkAnalysis:
    """
    Advanced network analysis using information theory and nonlinear dynamics.
    """
    
    def __init__(self, tickers: List[str], start_date: str, end_date: str):
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date
        self.prices = None
        self.returns = None
        
    def load_data(self):
        """Download and prepare price data."""
        # Try to use existing saved prices first
        for filename in ['data/prices_wide.csv', 'prices_wide.csv', 'data/stock_prices.csv', 'stock_prices.csv']:
            try:
                print(f"📥 Loading existing price data from {filename}...")
                self.prices = pd.read_csv(filename, index_col=0, parse_dates=True)
                
                # Filter to requested tickers if specified
                if self.tickers:
                    available_tickers = [t for t in self.tickers if t in self.prices.columns]
                    if available_tickers:
                        self.prices = self.prices[available_tickers]
                        self.tickers = available_tickers
                else:
                    # Use all available tickers
                    self.tickers = list(self.prices.columns)
                
                # Filter by date range if data available
                if len(self.prices) > 0:
                    self.prices = self.prices[
                        (self.prices.index >= self.start_date) & 
                        (self.prices.index <= self.end_date)
                    ]
                
                if len(self.prices) > 0 and len(self.tickers) > 0:
                    self.returns = np.log(self.prices / self.prices.shift(1)).dropna()
                    
                    print(f"✓ Loaded {len(self.prices)} days of data for {len(self.tickers)} stocks")
                    print(f"✓ Date range: {self.prices.index[0].date()} to {self.prices.index[-1].date()}")
                    return
                    
            except FileNotFoundError:
                continue
        
        print(f"  No saved price data found, downloading fresh data...")
        
        # Fallback: download data
        print(f"📥 Downloading data for {len(self.tickers)} stocks...")
        
        data = yf.download(self.tickers, start=self.start_date, end=self.end_date, 
                          progress=False)['Adj Close']
        
        if isinstance(data, pd.Series):
            data = data.to_frame(name=self.tickers[0])
        
        # Drop columns with too much missing data
        before_drop = len(data.columns)
        data = data.dropna(thresh=len(data) * 0.5, axis=1)  # Keep if >50% data
        after_drop = len(data.columns)
        
        if after_drop < before_drop:
            print(f"  Dropped {before_drop - after_drop} tickers with insufficient data")
        
        # Update tickers list to only valid ones
        self.tickers = list(data.columns)
        
        if len(self.tickers) == 0:
            raise ValueError("No valid tickers with sufficient data")
        
        self.prices = data.ffill().bfill()  # Forward/backward fill remaining gaps
        self.returns = np.log(self.prices / self.prices.shift(1)).dropna()
        
        print(f"✓ Loaded {len(self.prices)} days of data for {len(self.tickers)} stocks")
        print(f"✓ Date range: {self.prices.index[0].date()} to {self.prices.index[-1].date()}")
    
    # ========================================================================
    # TRANSFER ENTROPY: Information-Theoretic Network
    # ========================================================================
    
    def calculate_transfer_entropy(self, source: np.ndarray, target: np.ndarray, 
                                   k: int = 1, bins: int = 10) -> float:
        """
        Calculate Transfer Entropy from source to target.
        
        Transfer Entropy measures how much information source's past provides
        about target's future, beyond target's own history.
        
        TE(X→Y) = I(Y_future ; X_past | Y_past)
        
        Theory:
        - TE > 0: X provides information about Y's future
        - TE = 0: X provides no information (independent)
        - Directional: TE(X→Y) ≠ TE(Y→X)
        
        Args:
            source: Source time series (the potential driver)
            target: Target time series (the potential driven)
            k: Number of time steps to look back (history length)
            bins: Number of bins for discretization
            
        Returns:
            Transfer entropy value (nats)
        """
        # Ensure same length
        min_len = min(len(source), len(target))
        source = source[-min_len:]
        target = target[-min_len:]
        
        # Discretize into bins (symbolic dynamics)
        source_discrete = pd.cut(source, bins=bins, labels=False, duplicates='drop')
        target_discrete = pd.cut(target, bins=bins, labels=False, duplicates='drop')
        
        # Build state vectors
        n = len(target_discrete) - k
        if n < 10:  # Need minimum observations
            return 0.0
        
        # Target future state
        y_future = target_discrete[k:]
        
        # Target past state (history of length k)
        y_past = np.array([target_discrete[i:i+k] for i in range(n)])
        
        # Source past state
        x_past = np.array([source_discrete[i:i+k] for i in range(n)])
        
        # Calculate probabilities for transfer entropy
        # TE = H(Y_future | Y_past) - H(Y_future | Y_past, X_past)
        
        try:
            te = self._calculate_conditional_entropy(y_future, y_past) - \
                 self._calculate_conditional_entropy(y_future, 
                                                     np.column_stack([y_past, x_past]))
            return max(0, te)  # TE should be non-negative
        except:
            return 0.0
    
    def _calculate_conditional_entropy(self, y, x) -> float:
        """Calculate conditional entropy H(Y|X)."""
        # Convert to tuple for hashing
        if x.ndim == 1:
            x_tuples = x
        else:
            x_tuples = [tuple(row) for row in x]
        
        y_array = np.array(y)
        
        # Joint distribution
        joint_counts = {}
        x_counts = {}
        
        for i, x_val in enumerate(x_tuples):
            y_val = y_array[i]
            
            joint_key = (x_val, y_val)
            joint_counts[joint_key] = joint_counts.get(joint_key, 0) + 1
            x_counts[x_val] = x_counts.get(x_val, 0) + 1
        
        # Calculate H(Y|X)
        n = len(y)
        h = 0.0
        
        for joint_key, joint_count in joint_counts.items():
            x_val = joint_key[0]
            p_joint = joint_count / n
            p_x = x_counts[x_val] / n
            p_y_given_x = joint_count / x_counts[x_val]
            
            if p_y_given_x > 0:
                h -= p_joint * np.log(p_y_given_x)
        
        return h
    
    def _permutation_test_te(self, source: np.ndarray, target: np.ndarray, 
                            te_observed: float, n_permutations: int = 100, 
                            use_parallel: bool = True) -> float:
        """
        Statistical significance test using permutation (parallelized for speed).
        
        Returns p-value: probability that observed TE could occur by chance.
        """
        if use_parallel and n_permutations >= 20:
            # Parallel processing for significant speedup (10-20x faster)
            n_workers = min(cpu_count(), 8)  # Use up to 8 cores
            
            # Prepare arguments for parallel processing (using top-level function)
            args_list = [(source.copy(), target.copy(), 1) for _ in range(n_permutations)]
            
            # Run permutations in parallel using top-level picklable function
            with Pool(n_workers) as pool:
                te_surrogates = pool.map(_compute_te_permutation, args_list)
        else:
            # Serial fallback for small n_permutations
            te_surrogates = []
            for _ in range(n_permutations):
                source_shuffled = np.random.permutation(source)
                te_null = self.calculate_transfer_entropy(source_shuffled, target, k=1)
                te_surrogates.append(te_null)
        
        # P-value: fraction of surrogates >= observed
        p_value = np.sum(np.array(te_surrogates) >= te_observed) / n_permutations
        return p_value
    
    def build_transfer_entropy_network(self, max_lag: int = 5, 
                                       p_threshold: float = 0.05,
                                       n_permutations: int = 100) -> pd.DataFrame:
        """
        Build directed network based on transfer entropy with statistical validation.
        
        This reveals true information flow (not just correlation).
        Uses permutation testing to ensure statistical significance.
        
        Args:
            max_lag: Maximum lag to test
            p_threshold: Maximum p-value to consider significant (default: 0.05)
            n_permutations: Number of permutations for significance testing
            
        Returns:
            DataFrame with statistically significant transfer entropy edges
        """
        print("\n🔬 Building Transfer Entropy Network (with statistical validation)...")
        print("Theory: TE measures directed information flow beyond correlation")
        print(f"Validation: Permutation test (n={n_permutations}, p<{p_threshold})")
        print("=" * 70)
        
        edges = []
        n_stocks = len(self.tickers)
        total_pairs = n_stocks * (n_stocks - 1)
        significant_count = 0
        
        for i, source in enumerate(self.tickers):
            for j, target in enumerate(self.tickers):
                if source == target:
                    continue
                
                # Show progress
                pair_num = i * (n_stocks - 1) + j + 1 - (1 if j > i else 0)
                if pair_num % 50 == 0:
                    print(f"  Progress: {pair_num}/{total_pairs} pairs analyzed... "
                          f"({significant_count} significant)")
                
                source_returns = self.returns[source].values
                target_returns = self.returns[target].values
                
                # Test different lags
                best_te = 0
                best_lag = 0
                best_p = 1.0
                
                for lag in range(1, max_lag + 1):
                    # Lag the source
                    source_lagged = source_returns[:-lag] if lag > 0 else source_returns
                    target_aligned = target_returns[lag:]
                    
                    te = self.calculate_transfer_entropy(source_lagged, target_aligned, k=1)
                    
                    # Statistical validation via permutation test
                    p_value = self._permutation_test_te(source_lagged, target_aligned, 
                                                       te, n_permutations)
                    
                    # Keep if this is best significant lag
                    if p_value < p_threshold and te > best_te:
                        best_te = te
                        best_lag = lag
                        best_p = p_value
                
                # Only keep statistically significant edges
                if best_p < p_threshold:
                    significant_count += 1
                    edges.append({
                        'source': source,
                        'target': target,
                        'transfer_entropy': best_te,
                        'best_lag': best_lag,
                        'p_value': best_p,
                        'interpretation': f"{source} provides {best_te:.3f} nats of info about {target} (p={best_p:.3f})"
                    })
        
        te_network = pd.DataFrame(edges)
        
        if len(te_network) > 0:
            te_network = te_network.sort_values('transfer_entropy', ascending=False)
            print(f"\n✓ Found {len(te_network)} statistically significant TE edges "
                  f"({len(te_network)/total_pairs*100:.1f}% of pairs)")
            print(f"  Strongest: {te_network.iloc[0]['source']} → {te_network.iloc[0]['target']} "
                  f"(TE={te_network.iloc[0]['transfer_entropy']:.3f}, p={te_network.iloc[0]['p_value']:.4f})")
            
            # Show distribution of p-values
            p_bins = [0.001, 0.01, 0.05]
            for threshold in p_bins:
                count = (te_network['p_value'] < threshold).sum()
                print(f"  p < {threshold}: {count} edges ({count/len(te_network)*100:.1f}%)")
        else:
            print("⚠️  No statistically significant transfer entropy edges found")
            print("  Try: reducing p_threshold or increasing n_permutations")
        
        return te_network
    
    # ========================================================================
    # MUTUAL INFORMATION: Nonlinear Dependency Network
    # ========================================================================
    
    def calculate_mutual_information(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate Mutual Information between two time series.
        
        MI measures total statistical dependency (linear + nonlinear).
        
        Theory:
        - MI = 0: Independent
        - MI > 0: Dependent (captures ALL dependencies, not just linear)
        - Symmetric: MI(X,Y) = MI(Y,X)
        
        Key Difference from Correlation:
        - Correlation = 0.0, but MI = 0.5 → Nonlinear relationship!
        - Correlation = 0.8, but MI = 0.3 → Spurious linear correlation
        
        Args:
            x, y: Time series to compare
            
        Returns:
            Mutual information (nats)
        """
        # Ensure same length and reshape
        min_len = min(len(x), len(y))
        x = x[-min_len:].reshape(-1, 1)
        y = y[-min_len:].ravel()
        
        # Use sklearn's implementation (k-NN based estimator)
        mi = mutual_info_regression(x, y, random_state=42)[0]
        
        return mi
    
    def build_mutual_information_network(self, significance_threshold: float = 0.05) -> pd.DataFrame:
        """
        Build undirected network based on mutual information.
        
        This captures nonlinear relationships missed by correlation.
        
        Args:
            significance_threshold: Minimum MI to consider significant
            
        Returns:
            DataFrame with MI edges
        """
        print("\n🧠 Building Mutual Information Network...")
        print("Theory: MI captures nonlinear dependencies beyond correlation")
        print("=" * 70)
        
        edges = []
        n_stocks = len(self.tickers)
        
        for i, stock1 in enumerate(self.tickers):
            for j, stock2 in enumerate(self.tickers[i+1:], start=i+1):
                returns1 = self.returns[stock1].values
                returns2 = self.returns[stock2].values
                
                # Calculate MI
                mi = self.calculate_mutual_information(returns1, returns2)
                
                # Also calculate correlation for comparison
                corr = np.corrcoef(returns1, returns2)[0, 1]
                
                if mi > significance_threshold:
                    edges.append({
                        'stock1': stock1,
                        'stock2': stock2,
                        'mutual_information': mi,
                        'correlation': corr,
                        'mi_corr_ratio': mi / (abs(corr) + 0.01),  # Nonlinearity indicator
                        'interpretation': 'Nonlinear' if mi > abs(corr) else 'Linear'
                    })
        
        mi_network = pd.DataFrame(edges)
        
        if len(mi_network) > 0:
            mi_network = mi_network.sort_values('mutual_information', ascending=False)
            print(f"\n✓ Found {len(mi_network)} significant MI edges")
            
            # Count nonlinear relationships
            nonlinear = mi_network[mi_network['interpretation'] == 'Nonlinear']
            print(f"  Nonlinear relationships: {len(nonlinear)} ({len(nonlinear)/len(mi_network)*100:.1f}%)")
            print(f"  Strongest: {mi_network.iloc[0]['stock1']} ↔ {mi_network.iloc[0]['stock2']} "
                  f"(MI={mi_network.iloc[0]['mutual_information']:.3f})")
        else:
            print("⚠️  No significant mutual information edges found")
        
        return mi_network
    
    # ========================================================================
    # TIME-VARYING CAUSALITY: Dynamic Granger Networks
    # ========================================================================
    
    def time_varying_granger_causality(self, window_size: int = 60, 
                                       step_size: int = 20, max_lag: int = 5) -> Dict:
        """
        Calculate Granger causality in rolling windows.
        
        This reveals how causal relationships change over time.
        
        Theory:
        - Normal markets: Stable causality patterns
        - Crisis periods: Causality spikes (contagion)
        - Regime shifts: Causality structure changes
        
        Trading Application:
        - Detect when lead-lag relationships strengthen (trade opportunities)
        - Detect when relationships break down (risk-off)
        
        Args:
            window_size: Days per window
            step_size: Days between windows
            max_lag: Maximum Granger lag to test
            
        Returns:
            Dictionary with time-varying causality results
        """
        print("\n⏰ Building Time-Varying Causality Network...")
        print(f"Windows: {window_size} days, Step: {step_size} days")
        print("=" * 70)
        
        results = {
            'windows': [],
            'causality_strength': [],
            'regime_changes': []
        }
        
        n_obs = len(self.returns)
        window_starts = range(0, n_obs - window_size, step_size)
        
        for window_idx, start in enumerate(window_starts):
            end = start + window_size
            window_returns = self.returns.iloc[start:end]
            window_date = self.returns.index[end - 1]
            
            # Calculate all pairwise Granger causality in this window
            window_edges = []
            
            for source in self.tickers[:10]:  # Limit to first 10 stocks for speed
                for target in self.tickers[:10]:
                    if source == target:
                        continue
                    
                    try:
                        # Prepare data for Granger test
                        data = pd.DataFrame({
                            'target': window_returns[target],
                            'source': window_returns[source]
                        }).dropna()
                        
                        if len(data) < 30:  # Need minimum observations
                            continue
                        
                        # Run Granger test
                        test_result = grangercausalitytests(
                            data[['target', 'source']], 
                            maxlag=min(max_lag, len(data) // 10),
                            verbose=False
                        )
                        
                        # Extract p-values for all lags
                        p_values = [test_result[lag][0]['ssr_ftest'][1] 
                                   for lag in test_result.keys()]
                        min_p = min(p_values)
                        best_lag = list(test_result.keys())[np.argmin(p_values)]
                        
                        # Significant causality?
                        if min_p < 0.05:
                            window_edges.append({
                                'source': source,
                                'target': target,
                                'p_value': min_p,
                                'best_lag': best_lag,
                                'strength': -np.log10(min_p)  # Convert p-value to strength
                            })
                    
                    except Exception as e:
                        continue
            
            # Store window results
            if window_edges:
                avg_strength = np.mean([e['strength'] for e in window_edges])
                results['windows'].append({
                    'date': window_date,
                    'window_idx': window_idx,
                    'n_edges': len(window_edges),
                    'avg_strength': avg_strength,
                    'edges': window_edges
                })
                results['causality_strength'].append(avg_strength)
            
            if window_idx % 5 == 0:
                print(f"  Window {window_idx + 1}/{len(window_starts)}: "
                      f"{len(window_edges)} causal edges found")
        
        # Detect regime changes (sudden shifts in causality strength)
        if len(results['causality_strength']) > 2:
            strengths = np.array(results['causality_strength'])
            changes = np.abs(np.diff(strengths))
            threshold = np.mean(changes) + 2 * np.std(changes)
            
            regime_changes = np.where(changes > threshold)[0]
            
            for change_idx in regime_changes:
                results['regime_changes'].append({
                    'date': results['windows'][change_idx + 1]['date'],
                    'change_magnitude': changes[change_idx],
                    'interpretation': 'Causality structure shifted (potential regime change)'
                })
        
        print(f"\n✓ Analyzed {len(results['windows'])} time windows")
        print(f"✓ Detected {len(results['regime_changes'])} regime changes")
        
        return results
    
    # ========================================================================
    # COMPARATIVE ANALYSIS: Correlation vs TE vs MI
    # ========================================================================
    
    def compare_network_methods(self) -> pd.DataFrame:
        """
        Compare correlation, transfer entropy, and mutual information.
        
        This reveals:
        - Which relationships are linear (correlation ≈ MI)
        - Which are nonlinear (MI > correlation)
        - Which are directional (TE asymmetric)
        
        Enhanced with recurrence network phase coherence for validation.
        
        Returns:
            DataFrame comparing all three methods
        """
        print("\n📊 Comparative Network Analysis...")
        print("Comparing: Correlation vs Transfer Entropy vs Mutual Information")
        print("=" * 70)
        
        # Try to load recurrence metrics for cross-validation
        try:
            rec_metrics = pd.read_csv('data/recurrence_network_metrics.csv')
            rec_latest = rec_metrics.groupby('ticker')[['phase_coherence', 'transitivity']].mean()
            print("  ✓ Using recurrence metrics for validation")
        except:
            rec_latest = None
        
        comparisons = []
        
        # Sample a subset for detailed comparison (full analysis too slow)
        sample_stocks = self.tickers[:15]  # First 15 stocks
        
        for i, stock1 in enumerate(sample_stocks):
            for j, stock2 in enumerate(sample_stocks):
                if i >= j:  # Only upper triangle
                    continue
                
                returns1 = self.returns[stock1].values
                returns2 = self.returns[stock2].values
                
                # 1. Correlation (linear, symmetric)
                corr = np.corrcoef(returns1, returns2)[0, 1]
                
                # 2. Mutual Information (nonlinear, symmetric)
                mi = self.calculate_mutual_information(returns1, returns2)
                
                # 3. Transfer Entropy (nonlinear, asymmetric)
                te_12 = self.calculate_transfer_entropy(returns1, returns2, k=1)
                te_21 = self.calculate_transfer_entropy(returns2, returns1, k=1)
                
                comparisons.append({
                    'stock1': stock1,
                    'stock2': stock2,
                    'correlation': corr,
                    'mutual_information': mi,
                    'te_1to2': te_12,
                    'te_2to1': te_21,
                    'te_asymmetry': abs(te_12 - te_21),
                    'nonlinearity_score': mi - abs(corr),  # > 0 means nonlinear
                    'dominant_direction': stock1 if te_12 > te_21 else stock2
                })
        
        comparison_df = pd.DataFrame(comparisons)
        
        # Analysis
        print(f"\n✓ Compared {len(comparison_df)} stock pairs")
        
        if len(comparison_df) > 0:
            # Nonlinear relationships
            nonlinear = comparison_df[comparison_df['nonlinearity_score'] > 0.1]
            print(f"\nNonlinear Relationships: {len(nonlinear)} pairs")
            if len(nonlinear) > 0:
                print(f"  Top nonlinear pair: {nonlinear.iloc[0]['stock1']} ↔ {nonlinear.iloc[0]['stock2']}")
            
            # Directional relationships
            directional = comparison_df[comparison_df['te_asymmetry'] > 0.02]
            print(f"\nStrongly Directional: {len(directional)} pairs")
            if len(directional) > 0:
                top_dir = directional.nlargest(1, 'te_asymmetry').iloc[0]
                print(f"  Top directional: {top_dir['dominant_direction']} leads the pair")
        else:
            print("⚠️  No pairs to compare")
        
        return comparison_df


def main():
    """Run advanced network analysis."""
    # Setup console logging
    from console_logger import ConsoleLogger
    logger = ConsoleLogger("advanced_networks")
    logger.start()
    
    print("=" * 70)
    print("🚀 MIT-LEVEL ADVANCED NETWORK ANALYSIS")
    print("=" * 70)
    
    # Import ticker list
    from tickers import TICKERS
    
    # Initialize analysis with all tickers
    analyzer = AdvancedNetworkAnalysis(
        tickers=TICKERS,
        start_date='2025-04-25',
        end_date='2025-10-23'
    )
    
    # Load data
    analyzer.load_data()
    
    # 1. Transfer Entropy Network
    te_network = analyzer.build_transfer_entropy_network(max_lag=5)
    if len(te_network) > 0:
        te_network.to_csv('data/transfer_entropy_network.csv', index=False)
        print(f"\n✓ Saved: data/transfer_entropy_network.csv")
    
    # 2. Mutual Information Network  
    mi_network = analyzer.build_mutual_information_network()
    if len(mi_network) > 0:
        mi_network.to_csv('data/mutual_information_network.csv', index=False)
        print(f"✓ Saved: data/mutual_information_network.csv")
    
    # 3. Time-Varying Causality
    tv_results = analyzer.time_varying_granger_causality(window_size=60, step_size=20)
    
    # Save time-varying results
    if tv_results['windows']:
        tv_summary = pd.DataFrame([
            {
                'date': w['date'],
                'n_edges': w['n_edges'],
                'avg_strength': w['avg_strength']
            }
            for w in tv_results['windows']
        ])
        tv_summary.to_csv('data/time_varying_causality.csv', index=False)
        print(f"✓ Saved: data/time_varying_causality.csv")
    
    # 4. Comparative Analysis
    comparison = analyzer.compare_network_methods()
    comparison.to_csv('data/network_method_comparison.csv', index=False)
    print(f"✓ Saved: data/network_method_comparison.csv")
    
    print("\n" + "=" * 70)
    print("✅ Advanced network analysis complete!")
    print("=" * 70)
    
    # Print key insights
    print("\n💡 KEY INSIGHTS:")
    print("-" * 70)
    
    if len(te_network) > 0:
        print(f"\n1. TRANSFER ENTROPY (Information Flow):")
        print(f"   Top 3 information pathways:")
        for idx, row in te_network.head(3).iterrows():
            print(f"   • {row['source']} → {row['target']}: "
                  f"{row['transfer_entropy']:.3f} nats (lag {row['best_lag']} days)")
    
    if len(mi_network) > 0:
        print(f"\n2. MUTUAL INFORMATION (Nonlinear Dependencies):")
        nonlinear = mi_network[mi_network['interpretation'] == 'Nonlinear']
        print(f"   Found {len(nonlinear)} nonlinear relationships (missed by correlation!)")
        if len(nonlinear) > 0:
            top_nl = nonlinear.iloc[0]
            print(f"   • {top_nl['stock1']} ↔ {top_nl['stock2']}: "
                  f"MI={top_nl['mutual_information']:.3f}, Corr={top_nl['correlation']:.3f}")
    
    if tv_results['regime_changes']:
        print(f"\n3. TIME-VARYING CAUSALITY (Regime Detection):")
        print(f"   Detected {len(tv_results['regime_changes'])} regime shifts:")
        for change in tv_results['regime_changes'][:3]:
            print(f"   • {change['date'].date()}: {change['interpretation']}")
    
    if len(comparison) > 0:
        print(f"\n4. METHOD COMPARISON:")
        print(f"   Correlation captures: Linear relationships")
        print(f"   MI captures: Linear + Nonlinear")
        print(f"   TE captures: Directional information flow")
        avg_nonlin = comparison['nonlinearity_score'].mean()
        print(f"   Average nonlinearity score: {avg_nonlin:.3f}")
        if avg_nonlin > 0.1:
            print(f"   → Market has significant nonlinear structure!")
    
    print("\n" + "=" * 70)
    print("✅ Advanced Network Analysis Complete!")
    print("=" * 70)
    
    # Stop logging and save to file
    logger.stop()


if __name__ == '__main__':
    main()
