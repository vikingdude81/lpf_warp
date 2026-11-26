
"""
Partial Correlation Edge Analysis

Removes market effects (SPY/QQQ) to find true pairwise lead-lag relationships
that aren't just both following the market.
"""

import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression


def calculate_partial_correlation(x, y, control_vars, max_lag=5):
    """
    Calculate partial correlation removing effects of control variables.
    
    Args:
        x: Leader series
        y: Follower series  
        control_vars: DataFrame of control variables (e.g., market indices)
        max_lag: Maximum lag to test
    """
    results = []
    
    for lag in range(1, max_lag + 1):
        # Align series with lag - ensure all arrays have same length
        min_len = min(len(x), len(y), len(control_vars)) - lag
        
        x_lagged = x[:min_len]
        y_future = y[lag:min_len + lag]
        controls_x = control_vars.iloc[:min_len]
        controls_y = control_vars.iloc[lag:min_len + lag]
        
        # Remove control variable effects from both x and y
        model_x = LinearRegression()
        model_y = LinearRegression()
        
        model_x.fit(controls_x, x_lagged)
        model_y.fit(controls_y, y_future)
        
        # Residuals after removing market effects
        x_residual = x_lagged - model_x.predict(controls_x)
        y_residual = y_future - model_y.predict(controls_y)
        
        # Correlation of residuals
        corr, pval = spearmanr(x_residual, y_residual)
        
        if abs(corr) > 0.15 and pval < 0.05:
            results.append({
                'lag': lag,
                'partial_corr': corr,
                'p_value': pval
            })
    
    return results


def main():
    print("🔬 Analyzing Partial Correlation Edges (Market-Adjusted)")
    
    # Load data
    prices = pd.read_csv('data/prices_wide.csv', index_col=0, parse_dates=True)
    returns = np.log(prices / prices.shift(1)).dropna()
    
    # Use QQQ as market control
    market_controls = returns[['QQQ']].dropna()
    
    partial_edges = []
    tickers = [t for t in returns.columns if t != 'QQQ']
    
    for i, src in enumerate(tickers):
        for dst in tickers:
            if src == dst:
                continue
            
            results = calculate_partial_correlation(
                returns[src].dropna().values,
                returns[dst].dropna().values,
                market_controls,
                max_lag=5
            )
            
            for r in results:
                partial_edges.append({
                    'source': src,
                    'target': dst,
                    'lag': r['lag'],
                    'partial_correlation': r['partial_corr'],
                    'p_value': r['p_value'],
                    'edge_type': 'market_adjusted'
                })
    
    # Save results
    df = pd.DataFrame(partial_edges)
    df.to_csv('data/partial_correlation_edges.csv', index=False)
    print(f"✓ Found {len(df)} market-adjusted edges")
    print(f"✓ Saved: data/partial_correlation_edges.csv")


if __name__ == '__main__':
    main()
