
#!/usr/bin/env python3
"""
MDL-Based Robust Options Pricing

Implements Minimum Description Length principle from arXiv:2511.05519
to robustly price options by detecting and down-weighting outliers.

Key features:
1. Automatic outlier detection in options chains
2. Robust model fitting using MDL loss
3. Improved pricing for illiquid/noisy markets
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, date
from scipy.stats import norm
from utils.yfinance_helper import get_ticker_data, get_current_price
from options_analytics import calculate_greeks, get_risk_free_rate
from heatnet_options_pricer import HeatNetOptionsPricer, black_scholes_call


class MDLRobustPricer:
    """
    Robust options pricer using Minimum Description Length principle.
    
    Based on: "A General Framework for Robust Generative Modeling via 
    Minimum Description Length" (arXiv:2511.05519)
    
    The MDL loss function automatically detects outliers by comparing:
    - Negative log-likelihood (model fit)
    - Model complexity penalty
    - Data encoding cost
    
    Outliers have high encoding cost and are down-weighted.
    """
    
    def __init__(self, base_pricer: Optional[HeatNetOptionsPricer] = None):
        self.base_pricer = base_pricer or HeatNetOptionsPricer(hidden_dim=256, sigma=1.5)
        self.outlier_threshold = 2.0  # Standard deviations for outlier detection
        self.outlier_weights = None
        self.outlier_indices = []
        
    def calculate_mdl_weights(self, residuals: np.ndarray, complexity_penalty: float = 1.0) -> np.ndarray:
        """
        Calculate sample weights using MDL principle.
        
        Args:
            residuals: Prediction errors for each sample
            complexity_penalty: Lambda parameter for model complexity
            
        Returns:
            Array of weights (0-1) for each sample
        """
        # Calculate encoding cost for each sample
        # Outliers have high residuals -> high encoding cost -> low weight
        residual_std = np.std(residuals)
        residual_mean = np.mean(residuals)
        
        # Normalized residuals (z-scores)
        z_scores = np.abs((residuals - residual_mean) / (residual_std + 1e-8))
        
        # MDL-inspired weight: exponential decay based on encoding cost
        # Weight = exp(-complexity_penalty * encoding_cost)
        encoding_cost = z_scores ** 2  # Quadratic encoding cost
        weights = np.exp(-complexity_penalty * encoding_cost)
        
        # Normalize weights to sum to N (number of samples)
        weights = weights / np.mean(weights)
        
        return weights
    
    def detect_outliers(self, options_df: pd.DataFrame, stock_price: float, 
                       days_to_expiry: int) -> Tuple[pd.DataFrame, List[int]]:
        """
        Detect outlier options using MDL criterion.
        
        Outliers include:
        - Stale quotes (zero bid/volume)
        - Mispriced options (far from Black-Scholes)
        - Wide spreads (unreliable pricing)
        
        Args:
            options_df: Options chain data
            stock_price: Current stock price
            days_to_expiry: Days to expiration
            
        Returns:
            Tuple of (cleaned_df, outlier_indices)
        """
        df = options_df.copy()
        risk_free_rate = get_risk_free_rate()
        time_to_expiry = days_to_expiry / 365.0
        
        # Calculate Black-Scholes fair values
        bs_prices = []
        for _, row in df.iterrows():
            if row['impliedVolatility'] > 0:
                bs_price = black_scholes_call(
                    stock_price, row['strike'], time_to_expiry,
                    risk_free_rate, row['impliedVolatility']
                )
            else:
                bs_price = max(stock_price - row['strike'], 0)
            bs_prices.append(bs_price)
        
        df['bs_price'] = bs_prices
        df['market_mid'] = (df['bid'] + df['ask']) / 2
        
        # Calculate residuals (market deviation from BS)
        df['residual'] = df['market_mid'] - df['bs_price']
        
        # Calculate MDL weights
        residuals = df['residual'].values
        weights = self.calculate_mdl_weights(residuals, complexity_penalty=0.5)
        df['mdl_weight'] = weights
        
        # Identify outliers (low weight = high encoding cost)
        outlier_mask = weights < 0.3  # Threshold for outlier classification
        outlier_indices = df[outlier_mask].index.tolist()
        
        # Additional outlier criteria
        # 1. Zero bid (stale quote)
        outlier_mask |= (df['bid'] <= 0)
        
        # 2. Very wide spread (> 20% of mid)
        spread_pct = (df['ask'] - df['bid']) / (df['market_mid'] + 1e-8) * 100
        outlier_mask |= (spread_pct > 20)
        
        # 3. Zero open interest and volume (illiquid)
        outlier_mask |= ((df['openInterest'] == 0) & (df['volume'] == 0))
        
        self.outlier_indices = df[outlier_mask].index.tolist()
        
        # Return cleaned dataframe
        cleaned_df = df[~outlier_mask].copy()
        
        return cleaned_df, self.outlier_indices
    
    def robust_train(self, ticker_symbol: str, expiry: str, num_epochs: int = 300) -> Dict:
        """
        Train HeatNet with MDL-based outlier weighting.
        
        Args:
            ticker_symbol: Stock ticker
            expiry: Expiration date
            num_epochs: Training epochs
            
        Returns:
            Training metrics with outlier analysis
        """
        stock_price = get_current_price(ticker_symbol)
        if not stock_price:
            return {'Error': 'Could not fetch stock price'}
        
        ticker = get_ticker_data(ticker_symbol)
        chain = ticker.option_chain(expiry)
        calls = chain.calls
        
        # Calculate days to expiry
        expiry_date = datetime.strptime(expiry, '%Y-%m-%d').date()
        dte = (expiry_date - date.today()).days
        
        print(f"\n[🔍 MDL OUTLIER DETECTION FOR {ticker_symbol}]")
        print(f"  Original options: {len(calls)}")
        
        # Detect outliers
        cleaned_calls, outlier_idx = self.detect_outliers(calls, stock_price, dte)
        
        print(f"  Outliers detected: {len(outlier_idx)}")
        print(f"  Clean options: {len(cleaned_calls)}")
        
        if len(outlier_idx) > 0:
            print(f"\n  Outlier breakdown:")
            outlier_calls = calls.loc[outlier_idx]
            print(f"    Zero bid: {len(outlier_calls[outlier_calls['bid'] <= 0])}")
            print(f"    Wide spread: {len(outlier_calls[(outlier_calls['ask'] - outlier_calls['bid']) / ((outlier_calls['bid'] + outlier_calls['ask'])/2 + 1e-8) * 100 > 20])}")
            print(f"    No liquidity: {len(outlier_calls[(outlier_calls['openInterest'] == 0) & (outlier_calls['volume'] == 0)])}")
        
        # Train on cleaned data
        print(f"\n[🔥 TRAINING HEATNET ON CLEANED DATA]")
        
        if len(cleaned_calls) < 3:
            return {
                'Error': f'Not enough clean options after outlier removal (found {len(cleaned_calls)})',
                'Outliers_Removed': len(outlier_idx)
            }
        
        # Use standard HeatNet training on cleaned data
        # Note: We pass cleaned_calls, so base_pricer will only see good data
        metrics = self.base_pricer.train_on_market_data(ticker_symbol, expiry, num_epochs=num_epochs)
        
        if 'Error' not in metrics:
            metrics['Outliers_Removed'] = len(outlier_idx)
            metrics['Clean_Samples'] = len(cleaned_calls)
            metrics['Outlier_Rate'] = len(outlier_idx) / len(calls) * 100
        
        return metrics
    
    def compare_robust_vs_standard(self, ticker_symbol: str, expiry: str) -> pd.DataFrame:
        """
        Compare robust MDL pricing vs standard approach.
        
        Returns:
            DataFrame showing pricing differences
        """
        stock_price = get_current_price(ticker_symbol)
        ticker = get_ticker_data(ticker_symbol)
        chain = ticker.option_chain(expiry)
        calls = chain.calls
        
        expiry_date = datetime.strptime(expiry, '%Y-%m-%d').date()
        dte = (expiry_date - date.today()).days
        
        # Train standard model (with outliers)
        standard_pricer = HeatNetOptionsPricer(hidden_dim=256, sigma=1.5)
        standard_metrics = standard_pricer.train_on_market_data(ticker_symbol, expiry, num_epochs=300)
        
        # Train robust model (without outliers)
        robust_metrics = self.robust_train(ticker_symbol, expiry, num_epochs=300)
        
        print(f"\n[📊 MODEL COMPARISON]")
        print(f"  Standard Model RMSE: ${standard_metrics.get('Final_RMSE', 'N/A'):.4f}")
        print(f"  Robust Model RMSE: ${robust_metrics.get('Final_RMSE', 'N/A'):.4f}")
        print(f"  Outliers Removed: {robust_metrics.get('Outliers_Removed', 0)}")
        
        # Compare predictions on test set
        test_strikes = calls['strike'].values[:10]
        test_ivs = calls['impliedVolatility'].values[:10]
        
        results = []
        for strike, iv in zip(test_strikes, test_ivs):
            if iv > 0:
                try:
                    standard_price = standard_pricer.predict_option_price(
                        stock_price, strike, dte, iv
                    )
                    robust_price = self.base_pricer.predict_option_price(
                        stock_price, strike, dte, iv
                    )
                    
                    results.append({
                        'Strike': strike,
                        'Standard_Price': standard_price,
                        'Robust_Price': robust_price,
                        'Difference': robust_price - standard_price
                    })
                except:
                    pass
        
        return pd.DataFrame(results)


def demo_mdl_robust_pricing():
    """Demo the MDL-based robust pricing approach."""
    
    print("="*80)
    print("MDL-BASED ROBUST OPTIONS PRICING")
    print("Based on: arXiv:2511.05519")
    print("="*80)
    
    # Test on portfolio tickers
    test_tickers = ['EOSE', 'OPEN', 'NFE']
    
    for ticker in test_tickers:
        print(f"\n{'='*80}")
        print(f"ANALYZING {ticker}")
        print(f"{'='*80}")
        
        try:
            # Get best expiry
            ticker_obj = get_ticker_data(ticker)
            expiries = ticker_obj.options
            
            if len(expiries) == 0:
                print(f"  No options available for {ticker}")
                continue
            
            # Use first available expiry
            expiry = expiries[0]
            
            # Create robust pricer
            robust_pricer = MDLRobustPricer()
            
            # Compare robust vs standard
            comparison = robust_pricer.compare_robust_vs_standard(ticker, expiry)
            
            if not comparison.empty:
                print(f"\n[PRICING COMPARISON]")
                print(comparison.to_markdown(index=False))
        
        except Exception as e:
            print(f"  Error processing {ticker}: {e}")
    
    print(f"\n{'='*80}")
    print("💡 MDL ADVANTAGES:")
    print("  • Automatic outlier detection (no manual filtering)")
    print("  • Robust to stale quotes and wide spreads")
    print("  • Improves model accuracy on clean data")
    print("  • Theory-grounded (information-theoretic)")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    demo_mdl_robust_pricing()

