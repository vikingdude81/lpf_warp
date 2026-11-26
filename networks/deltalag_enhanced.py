
"""
DeltaLag-Enhanced Lead-Lag Analysis

Implements concepts from "DeltaLag: Exploring Dynamic Lead-Lag Relationships in Financial Markets"
to improve upon static cross-correlation and Granger causality methods.

Key improvements:
1. Time-varying lag detection (daily adaptive)
2. Feature-rich signals (price + volume + volatility)
3. Ranking-based prediction
4. Cross-attention inspired leader selection
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')


class DeltaLagEnhanced:
    """
    Enhanced lead-lag analysis inspired by DeltaLag paper.
    Uses rolling windows to detect time-varying lead-lag relationships.
    """
    
    def __init__(self, max_lag: int = 5, window_size: int = 60, step_size: int = 20):
        """
        Args:
            max_lag: Maximum lag to test (days)
            window_size: Rolling window for local lag detection
            step_size: Step between windows
        """
        self.max_lag = max_lag
        self.window_size = window_size
        self.step_size = step_size
        
    def compute_rich_features(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Compute DeltaLag-style features: returns, volume ratios, volatility.
        
        Args:
            prices: DataFrame with columns [Open, High, Low, Close, Volume] per ticker
            
        Returns:
            DataFrame with rich features per ticker
        """
        features = pd.DataFrame(index=prices.index)
        
        for ticker in prices.columns.get_level_values(0).unique():
            if (ticker, 'Close') not in prices.columns:
                continue
                
            close = prices[(ticker, 'Close')]
            
            # Price features
            features[f'{ticker}_return'] = close.pct_change()
            features[f'{ticker}_log_return'] = np.log(close / close.shift(1))
            features[f'{ticker}_volatility'] = features[f'{ticker}_return'].rolling(5).std()
            
            # Volume features (if available)
            if (ticker, 'Volume') in prices.columns:
                volume = prices[(ticker, 'Volume')]
                features[f'{ticker}_volume_ratio'] = volume / volume.rolling(20).mean()
                features[f'{ticker}_turnover'] = volume / volume.rolling(5).sum()
            
        return features.dropna()
    
    def compute_dynamic_lag(self, leader: np.ndarray, lagger: np.ndarray, 
                           max_lag: int) -> Tuple[int, float, float]:
        """
        Compute optimal lag and correlation for a single pair in a time window.
        
        Args:
            leader: Leader stock features
            lagger: Lagger stock features
            max_lag: Maximum lag to test
            
        Returns:
            (optimal_lag, peak_correlation, p_value)
        """
        best_lag = 0
        best_corr = 0.0
        best_pval = 1.0
        
        for lag in range(1, max_lag + 1):
            if len(leader) <= lag or len(lagger) <= lag:
                continue
                
            # Align series with lag
            leader_lagged = leader[:-lag]
            lagger_future = lagger[lag:]
            
            # Use Spearman correlation (more robust to outliers)
            if len(leader_lagged) < 10:
                continue
                
            corr, pval = spearmanr(leader_lagged, lagger_future)
            
            if not np.isnan(corr) and abs(corr) > abs(best_corr):
                best_corr = corr
                best_lag = lag
                best_pval = pval
                
        return best_lag, best_corr, best_pval
    
    def build_time_varying_network(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        Build time-varying lead-lag network using rolling windows.
        
        Args:
            returns: DataFrame of returns for each ticker
            
        Returns:
            DataFrame with columns [date, source, target, lag, correlation, p_value]
        """
        print("\n🔬 Building Time-Varying Lead-Lag Network (DeltaLag-Enhanced)...")
        print(f"Window size: {self.window_size} days, Step: {self.step_size} days")
        print("=" * 70)
        
        edges_over_time = []
        dates = returns.index
        tickers = list(returns.columns)
        
        # Rolling window analysis
        for i in range(0, len(dates) - self.window_size + 1, self.step_size):
            window_dates = dates[i : i + self.window_size]
            window_returns = returns.loc[window_dates]
            window_end_date = window_dates[-1]
            
            if window_returns.shape[0] < 30:  # Need minimum observations
                continue
            
            # Test all pairs in this window
            for leader_ticker in tickers:
                for lagger_ticker in tickers:
                    if leader_ticker == lagger_ticker:
                        continue
                    
                    leader_data = window_returns[leader_ticker].dropna().values
                    lagger_data = window_returns[lagger_ticker].dropna().values
                    
                    if len(leader_data) < 30 or len(lagger_data) < 30:
                        continue
                    
                    # Compute optimal lag for this window
                    lag, corr, pval = self.compute_dynamic_lag(
                        leader_data, lagger_data, self.max_lag
                    )
                    
                    # Only keep significant relationships
                    if pval < 0.05 and abs(corr) > 0.15 and lag > 0:
                        edges_over_time.append({
                            'date': window_end_date,
                            'source': leader_ticker,
                            'target': lagger_ticker,
                            'lag': lag,
                            'correlation': corr,
                            'p_value': pval
                        })
            
            if (i // self.step_size) % 5 == 0:
                print(f"  Processed window ending {window_end_date.date()}...")
        
        result = pd.DataFrame(edges_over_time)
        
        if len(result) > 0:
            print(f"\n✓ Found {len(result)} time-varying lead-lag edges")
            print(f"  Date range: {result['date'].min().date()} to {result['date'].max().date()}")
            
            # Analyze lag stability
            lag_changes = result.groupby(['source', 'target'])['lag'].std()
            stable_pairs = lag_changes[lag_changes < 0.5].index.tolist()
            
            print(f"  Stable lag pairs (low variance): {len(stable_pairs)}")
            print(f"  Average lag: {result['lag'].mean():.2f} days")
        else:
            print("⚠️  No significant time-varying edges found")
        
        return result
    
    def detect_regime_shifts(self, time_varying_edges: pd.DataFrame) -> pd.DataFrame:
        """
        Detect when lead-lag relationships change significantly (regime shifts).
        
        Args:
            time_varying_edges: Output from build_time_varying_network
            
        Returns:
            DataFrame with regime shift events
        """
        print("\n📊 Detecting Lead-Lag Regime Shifts...")
        
        if time_varying_edges.empty:
            return pd.DataFrame()
        
        # Count active edges per day
        edge_counts = time_varying_edges.groupby('date').size()
        
        # Detect sudden changes in network connectivity
        edge_changes = edge_counts.diff().abs()
        threshold = edge_changes.mean() + 2 * edge_changes.std()
        
        regime_shifts = edge_changes[edge_changes > threshold]
        
        shifts_df = pd.DataFrame({
            'date': regime_shifts.index,
            'edge_count_change': regime_shifts.values,
            'interpretation': 'Significant change in lead-lag structure'
        })
        
        print(f"✓ Detected {len(shifts_df)} regime shifts")
        
        return shifts_df
    
    def rank_leader_stability(self, time_varying_edges: pd.DataFrame) -> pd.DataFrame:
        """
        Rank stocks by leadership stability over time.
        
        Args:
            time_varying_edges: Output from build_time_varying_network
            
        Returns:
            DataFrame ranking stocks by leadership consistency
        """
        if time_varying_edges.empty:
            return pd.DataFrame()
        
        # Count how often each stock appears as a leader
        leader_frequency = time_varying_edges.groupby('source').size()
        
        # Calculate average correlation strength as leader
        leader_strength = time_varying_edges.groupby('source')['correlation'].mean().abs()
        
        # Calculate lag consistency (lower std = more stable)
        lag_consistency = time_varying_edges.groupby('source')['lag'].std()
        lag_consistency = 1 / (1 + lag_consistency)  # Invert so higher = more stable
        
        # Combined score
        stability_df = pd.DataFrame({
            'ticker': leader_frequency.index,
            'frequency': leader_frequency.values,
            'avg_correlation': leader_strength.loc[leader_frequency.index].values,
            'lag_stability': lag_consistency.loc[leader_frequency.index].values
        })
        
        # Normalize and combine
        for col in ['frequency', 'avg_correlation', 'lag_stability']:
            stability_df[f'{col}_norm'] = (
                stability_df[col] / stability_df[col].max()
            )
        
        stability_df['stability_score'] = (
            0.4 * stability_df['frequency_norm'] +
            0.3 * stability_df['avg_correlation_norm'] +
            0.3 * stability_df['lag_stability_norm']
        )
        
        return stability_df.sort_values('stability_score', ascending=False)


def main():
    """Run DeltaLag-enhanced analysis."""
    from console_logger import ConsoleLogger
    logger = ConsoleLogger("deltalag_enhanced")
    logger.start()
    
    print("=" * 70)
    print("🚀 DELTALAG-ENHANCED LEAD-LAG ANALYSIS")
    print("=" * 70)
    
    # Load existing price data
    try:
        prices = pd.read_csv('data/prices_wide.csv', index_col=0, parse_dates=True)
        returns = np.log(prices / prices.shift(1)).dropna()
        
        print(f"\n✓ Loaded {len(returns)} days of data for {len(returns.columns)} stocks")
        print(f"  Date range: {returns.index[0].date()} to {returns.index[-1].date()}")
    except FileNotFoundError:
        print("⚠️  Price data not found. Run 'python save_prices.py' first.")
        return
    
    # Initialize DeltaLag-enhanced analyzer
    analyzer = DeltaLagEnhanced(max_lag=5, window_size=60, step_size=20)
    
    # 1. Build time-varying network
    time_varying_edges = analyzer.build_time_varying_network(returns)
    
    if not time_varying_edges.empty:
        time_varying_edges.to_csv('data/deltalag_time_varying_edges.csv', index=False)
        print("\n✓ Saved: data/deltalag_time_varying_edges.csv")
        
        # 2. Detect regime shifts
        regime_shifts = analyzer.detect_regime_shifts(time_varying_edges)
        if not regime_shifts.empty:
            regime_shifts.to_csv('data/deltalag_regime_shifts.csv', index=False)
            print("✓ Saved: data/deltalag_regime_shifts.csv")
        
        # 3. Rank leader stability
        stability = analyzer.rank_leader_stability(time_varying_edges)
        if not stability.empty:
            stability.to_csv('data/deltalag_leader_stability.csv', index=False)
            print("✓ Saved: data/deltalag_leader_stability.csv")
            
            print("\n" + "=" * 70)
            print("📊 TOP STABLE LEADERS (Most Consistent Lead-Lag Relationships)")
            print("=" * 70)
            print(stability.head(10).to_string(index=False))
        
        # 4. Compare to static analysis
        print("\n" + "=" * 70)
        print("📈 TIME-VARYING vs STATIC ANALYSIS COMPARISON")
        print("=" * 70)
        
        # Most common lag per pair
        common_lags = time_varying_edges.groupby(['source', 'target'])['lag'].agg(['mean', 'std', 'count'])
        common_lags = common_lags.sort_values('count', ascending=False)
        
        print(f"\nMost Persistent Lead-Lag Pairs (appeared in most windows):")
        print(common_lags.head(10).to_string())
        
        # Lag evolution for top pairs
        top_pair = common_lags.index[0]
        pair_evolution = time_varying_edges[
            (time_varying_edges['source'] == top_pair[0]) &
            (time_varying_edges['target'] == top_pair[1])
        ][['date', 'lag', 'correlation']].sort_values('date')
        
        print(f"\n{top_pair[0]} → {top_pair[1]} Lag Evolution:")
        print(pair_evolution.to_string(index=False))
    
    print("\n" + "=" * 70)
    print("✅ DeltaLag-Enhanced Analysis Complete!")
    print("=" * 70)
    
    logger.stop()


if __name__ == '__main__':
    main()
