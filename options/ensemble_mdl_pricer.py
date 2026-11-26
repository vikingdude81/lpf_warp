
#!/usr/bin/env python3
"""
Ensemble MDL Options Pricer

Combines multiple HeatNet models trained with different MDL penalties
to produce robust, high-confidence price predictions.

Key features:
1. Train multiple models with varying complexity penalties
2. Ensemble predictions with uncertainty quantification
3. Detect when models disagree (low confidence)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, date
from heatnet_options_pricer import HeatNetOptionsPricer, find_best_expiry_for_training
from mdl_robust_pricer import MDLRobustPricer
from utils.yfinance_helper import get_ticker_data, get_current_price


class EnsembleMDLPricer:
    """
    Ensemble of HeatNet models with different MDL penalties.
    
    Training strategy:
    - Model 1: Low λ (high capacity, may overfit)
    - Model 2: Medium λ (balanced)
    - Model 3: High λ (conservative, may underfit)
    
    Prediction: Weighted average based on individual model confidence
    """
    
    def __init__(self, hidden_dim: int = 512, sigma: float = 1.5):
        self.hidden_dim = hidden_dim
        self.sigma = sigma
        self.models = []  # List of trained HeatNet models
        self.model_weights = []  # Ensemble weights
        self.lambda_values = [0.3, 0.7, 1.2]  # Low, medium, high complexity penalty
        
    def train_ensemble(self, ticker_symbol: str, expiry: str, num_epochs: int = 300) -> Dict:
        """
        Train ensemble of models with different MDL penalties.
        
        Args:
            ticker_symbol: Stock ticker
            expiry: Expiration date
            num_epochs: Training epochs per model
            
        Returns:
            Training results
        """
        print(f"\n[🎯 ENSEMBLE MDL TRAINING FOR {ticker_symbol}]")
        print(f"  Training {len(self.lambda_values)} models with λ = {self.lambda_values}")
        
        stock_price = get_current_price(ticker_symbol)
        if not stock_price:
            return {'Error': 'Could not fetch stock price'}
        
        self.models = []
        self.model_weights = []
        model_metrics = []
        
        for i, lambda_val in enumerate(self.lambda_values):
            print(f"\n  [Model {i+1}/{len(self.lambda_values)}] Training with λ={lambda_val:.2f}")
            
            # Create MDL pricer with specific complexity penalty
            mdl_pricer = MDLRobustPricer(
                base_pricer=HeatNetOptionsPricer(hidden_dim=self.hidden_dim, sigma=self.sigma)
            )
            
            # Override complexity penalty
            mdl_pricer.base_pricer.model.complexity_penalty = lambda_val
            
            # Train with robust outlier filtering
            metrics = mdl_pricer.robust_train(ticker_symbol, expiry, num_epochs=num_epochs)
            
            if 'Error' not in metrics:
                self.models.append(mdl_pricer.base_pricer)
                
                # Model weight based on RMSE (lower is better)
                rmse = metrics['Final_RMSE']
                weight = 1.0 / (rmse + 1e-6)  # Inverse RMSE
                self.model_weights.append(weight)
                
                model_metrics.append({
                    'Model_Index': i + 1,
                    'Lambda': lambda_val,
                    'RMSE': rmse,
                    'R_Squared': metrics.get('R_Squared', 0),
                    'Samples': metrics.get('Clean_Samples', 0),
                    'Outliers_Removed': metrics.get('Outliers_Removed', 0)
                })
                
                print(f"    ✓ RMSE: ${rmse:.4f}, R²: {metrics.get('R_Squared', 0):.4f}")
            else:
                print(f"    ✗ Training failed: {metrics['Error']}")
        
        if len(self.models) == 0:
            return {'Error': 'No models trained successfully'}
        
        # Normalize weights to sum to 1
        total_weight = sum(self.model_weights)
        self.model_weights = [w / total_weight for w in self.model_weights]
        
        print(f"\n  ✅ Ensemble trained successfully")
        print(f"  Model weights: {[f'{w:.3f}' for w in self.model_weights]}")
        
        return {
            'Status': 'Success',
            'Ticker': ticker_symbol,
            'Expiry': expiry,
            'Num_Models': len(self.models),
            'Model_Metrics': model_metrics,
            'Ensemble_Weights': self.model_weights
        }
    
    def predict_with_uncertainty(self, stock_price: float, strike: float,
                                 days_to_expiry: int, volatility: float) -> Dict[str, float]:
        """
        Predict option price with uncertainty quantification.
        
        Args:
            stock_price: Current stock price
            strike: Strike price
            days_to_expiry: Days until expiration
            volatility: Implied volatility
            
        Returns:
            Dict with ensemble prediction and uncertainty
        """
        if len(self.models) == 0:
            raise ValueError("Ensemble not trained yet")
        
        from options_analytics import get_risk_free_rate
        risk_free_rate = get_risk_free_rate()
        
        # Get predictions from each model
        predictions = []
        for model in self.models:
            try:
                pred = model.predict_option_price(
                    stock_price, strike, days_to_expiry, volatility, risk_free_rate
                )
                predictions.append(pred)
            except Exception as e:
                print(f"    Warning: Model prediction failed: {e}")
                predictions.append(None)
        
        # Filter out failed predictions
        valid_preds = [(p, w) for p, w in zip(predictions, self.model_weights) if p is not None]
        
        if len(valid_preds) == 0:
            raise ValueError("All model predictions failed")
        
        # Weighted ensemble prediction
        ensemble_price = sum(p * w for p, w in valid_preds) / sum(w for _, w in valid_preds)
        
        # Calculate prediction uncertainty (standard deviation across models)
        valid_prices = [p for p, _ in valid_preds]
        if len(valid_prices) > 1:
            price_std = np.std(valid_prices)
            disagreement = price_std / ensemble_price if ensemble_price > 0 else 1.0
        else:
            price_std = 0
            disagreement = 0
        
        # Confidence based on model agreement
        if disagreement < 0.05:  # Models agree within 5%
            confidence = 'High'
        elif disagreement < 0.15:
            confidence = 'Medium'
        else:
            confidence = 'Low'
        
        return {
            'Ensemble_Price': ensemble_price,
            'Individual_Predictions': valid_prices,
            'Price_Std': price_std,
            'Disagreement_%': disagreement * 100,
            'Confidence': confidence,
            'Min_Prediction': min(valid_prices),
            'Max_Prediction': max(valid_prices)
        }
    
    def generate_ensemble_surface(self, ticker_symbol: str, expiry: str) -> pd.DataFrame:
        """
        Generate volatility surface with uncertainty bands.
        
        Args:
            ticker_symbol: Stock ticker
            expiry: Expiration date
            
        Returns:
            DataFrame with ensemble predictions and confidence intervals
        """
        stock_price = get_current_price(ticker_symbol)
        ticker = get_ticker_data(ticker_symbol)
        chain = ticker.option_chain(expiry)
        calls = chain.calls
        
        expiry_date = datetime.strptime(expiry, '%Y-%m-%d').date()
        dte = (expiry_date - date.today()).days
        
        results = []
        
        for _, row in calls.iterrows():
            if row['bid'] > 0 and row['impliedVolatility'] > 0:
                try:
                    ensemble_pred = self.predict_with_uncertainty(
                        stock_price, row['strike'], dte, row['impliedVolatility']
                    )
                    
                    market_mid = (row['bid'] + row['ask']) / 2
                    
                    results.append({
                        'Strike': row['strike'],
                        'Market_Price': market_mid,
                        'Ensemble_Price': ensemble_pred['Ensemble_Price'],
                        'Lower_Bound': ensemble_pred['Min_Prediction'],
                        'Upper_Bound': ensemble_pred['Max_Prediction'],
                        'Price_Std': ensemble_pred['Price_Std'],
                        'Disagreement_%': ensemble_pred['Disagreement_%'],
                        'Confidence': ensemble_pred['Confidence'],
                        'Ensemble_Error': ensemble_pred['Ensemble_Price'] - market_mid,
                        'Market_IV': row['impliedVolatility'] * 100,
                        'Moneyness': row['strike'] / stock_price
                    })
                except Exception as e:
                    print(f"  Warning: Prediction failed for strike {row['strike']}: {e}")
        
        return pd.DataFrame(results)


def demo_ensemble_mdl_pricing():
    """Demo ensemble MDL pricing."""
    
    print("="*80)
    print("ENSEMBLE MDL OPTIONS PRICING")
    print("Multiple models with different complexity penalties for robust predictions")
    print("="*80)
    
    test_tickers = ['EOSE', 'OPEN', 'NFE']
    
    for ticker in test_tickers:
        print(f"\n{'='*80}")
        print(f"ANALYZING {ticker}")
        print(f"{'='*80}")
        
        try:
            stock_price = get_current_price(ticker)
            ticker_obj = get_ticker_data(ticker)
            expiry = find_best_expiry_for_training(ticker_obj, ticker, stock_price)
            
            if not expiry:
                print(f"  ❌ No liquid expiries for {ticker}")
                continue
            
            # Train ensemble
            ensemble = EnsembleMDLPricer(hidden_dim=256, sigma=1.5)
            train_results = ensemble.train_ensemble(ticker, expiry, num_epochs=300)
            
            if 'Error' in train_results:
                print(f"  ❌ Error: {train_results['Error']}")
                continue
            
            # Generate ensemble surface
            print(f"\n[📊 ENSEMBLE VOLATILITY SURFACE]")
            surface = ensemble.generate_ensemble_surface(ticker, expiry)
            
            if not surface.empty:
                print("\nTop 10 Predictions with Uncertainty:")
                display_cols = ['Strike', 'Market_Price', 'Ensemble_Price', 
                               'Lower_Bound', 'Upper_Bound', 'Disagreement_%', 'Confidence']
                print(surface[display_cols].head(10).to_markdown(index=False))
                
                # Summary statistics
                high_conf = len(surface[surface['Confidence'] == 'High'])
                med_conf = len(surface[surface['Confidence'] == 'Medium'])
                low_conf = len(surface[surface['Confidence'] == 'Low'])
                
                avg_error = surface['Ensemble_Error'].abs().mean()
                
                print(f"\n[📈 ENSEMBLE PERFORMANCE]")
                print(f"  Average Error: ${avg_error:.4f}")
                print(f"  High Confidence: {high_conf}/{len(surface)} strikes ({high_conf/len(surface)*100:.1f}%)")
                print(f"  Medium Confidence: {med_conf}/{len(surface)} ({med_conf/len(surface)*100:.1f}%)")
                print(f"  Low Confidence: {low_conf}/{len(surface)} ({low_conf/len(surface)*100:.1f}%)")
                
                print("\n  💡 Low confidence strikes indicate:")
                print("     • Models disagree on fair value (high uncertainty)")
                print("     • Potential mispricing or unusual market conditions")
                print("     • Recommend caution when trading these strikes")
        
        except Exception as e:
            print(f"  ❌ Error processing {ticker}: {e}")
    
    print("\n" + "="*80)
    print("💡 ENSEMBLE MDL ADVANTAGES:")
    print("  • Robust predictions via model diversity")
    print("  • Uncertainty quantification (confidence intervals)")
    print("  • Detects when models disagree (warning signal)")
    print("  • Better generalization than single model")
    print("="*80 + "\n")


if __name__ == "__main__":
    demo_ensemble_mdl_pricing()

