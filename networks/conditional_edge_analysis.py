
"""
Conditional Edge Analysis

Finds lead-lag relationships that only appear in specific market conditions:
- High volatility vs low volatility
- Bull markets vs bear markets
- Crisis periods vs normal periods
"""

import pandas as pd
import numpy as np
from scipy.stats import spearmanr


def detect_conditional_edges(returns, regime_indicator, max_lag=5):
    """
    Find edges that exist only in specific regimes.
    """
    # Split data by regime
    high_regime = returns[regime_indicator > regime_indicator.median()]
    low_regime = returns[regime_indicator <= regime_indicator.median()]
    
    conditional_edges = []
    tickers = list(returns.columns)
    
    for src in tickers:
        for dst in tickers:
            if src == dst:
                continue
            
            # Test in high regime
            best_high_lag, best_high_corr = find_best_lag(
                high_regime[src].dropna(), high_regime[dst].dropna(), max_lag
            )
            
            # Test in low regime
            best_low_lag, best_low_corr = find_best_lag(
                low_regime[src].dropna(), low_regime[dst].dropna(), max_lag
            )
            
            # If significant difference between regimes
            if abs(best_high_corr - best_low_corr) > 0.3:
                conditional_edges.append({
                    'source': src,
                    'target': dst,
                    'high_regime_lag': best_high_lag,
                    'high_regime_corr': best_high_corr,
                    'low_regime_lag': best_low_lag,
                    'low_regime_corr': best_low_corr,
                    'regime_difference': best_high_corr - best_low_corr,
                    'edge_type': 'conditional'
                })
    
    return pd.DataFrame(conditional_edges)


def find_best_lag(x, y, max_lag):
    """Helper to find best lag and correlation."""
    best_lag, best_corr = 0, 0
    min_len = min(len(x), len(y))
    
    for lag in range(1, max_lag + 1):
        if min_len <= lag:
            continue
        x_lag = x.iloc[:-lag].values
        y_fut = y.iloc[lag:].values
        
        if len(x_lag) < 20:
            continue
        
        corr, _ = spearmanr(x_lag, y_fut)
        if abs(corr) > abs(best_corr):
            best_corr, best_lag = corr, lag
    
    return best_lag, best_corr


def main():
    print("🔀 Analyzing Conditional/Regime-Dependent Edges")
    
    prices = pd.read_csv('data/prices_wide.csv', index_col=0, parse_dates=True)
    returns = np.log(prices / prices.shift(1)).dropna()
    
    # Use VIX proxy (market volatility) as regime indicator
    market_vol = returns['QQQ'].rolling(20).std() if 'QQQ' in returns.columns else returns.std(axis=1)
    
    conditional_edges = detect_conditional_edges(returns, market_vol, max_lag=5)
    conditional_edges.to_csv('data/conditional_edges.csv', index=False)
    
    print(f"✓ Found {len(conditional_edges)} regime-dependent edges")
    print(f"✓ Saved: data/conditional_edges.csv")


if __name__ == '__main__':
    main()
