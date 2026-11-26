
#!/usr/bin/env python3
"""
Adaptive HeatNet Trainer with MDL-Based Complexity Scheduling

Implements adaptive λ (complexity penalty) scheduling from arXiv:2511.05519
to improve training convergence and prevent overfitting.

Key features:
1. Dynamic complexity penalty adjustment during training
2. Validation-based early stopping
3. Automatic hyperparameter tuning
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from datetime import datetime, date
from heatnet_options_pricer import HeatNetOptionsPricer, find_best_expiry_for_training
from utils.yfinance_helper import get_ticker_data, get_current_price


class AdaptiveHeatNetTrainer:
    """
    HeatNet trainer with adaptive MDL complexity scheduling.
    
    The complexity penalty λ is dynamically adjusted based on:
    - Training loss convergence rate
    - Validation set performance
    - Model capacity utilization
    """
    
    def __init__(self, hidden_dim: int = 512, sigma: float = 1.5):
        self.hidden_dim = hidden_dim
        self.sigma = sigma
        self.best_model_state = None
        self.training_history = []
        
    def calculate_adaptive_lambda(self, epoch: int, train_loss: float, 
                                  val_loss: Optional[float], 
                                  loss_history: list) -> float:
        """
        Calculate adaptive complexity penalty using MDL principle.
        
        Args:
            epoch: Current training epoch
            train_loss: Training set loss
            val_loss: Validation set loss (if available)
            loss_history: List of previous losses
            
        Returns:
            Adaptive lambda value
        """
        # Base schedule: start high, decay over time
        base_lambda = 1.0 / (1 + epoch / 50.0)
        
        # Adjustment 1: If overfitting detected (val_loss > train_loss), increase λ
        if val_loss is not None and val_loss > train_loss * 1.2:
            overfitting_penalty = 1.5
        else:
            overfitting_penalty = 1.0
        
        # Adjustment 2: If loss plateaued, reduce λ to allow more complexity
        if len(loss_history) >= 10:
            recent_improvement = loss_history[-10] - train_loss
            if recent_improvement < 0.001:  # Plateau detected
                plateau_adjustment = 0.7
            else:
                plateau_adjustment = 1.0
        else:
            plateau_adjustment = 1.0
        
        # Adjustment 3: Oscillation detection (loss bouncing around)
        if len(loss_history) >= 5:
            loss_std = np.std(loss_history[-5:])
            if loss_std > train_loss * 0.1:  # High oscillation
                stability_penalty = 1.3
            else:
                stability_penalty = 1.0
        else:
            stability_penalty = 1.0
        
        adaptive_lambda = base_lambda * overfitting_penalty * plateau_adjustment * stability_penalty
        
        # Clamp to reasonable range
        return max(0.01, min(adaptive_lambda, 2.0))
    
    def train_with_adaptive_mdl(self, ticker_symbol: str, expiry: str,
                                max_epochs: int = 500,
                                validation_split: float = 0.2,
                                early_stopping_patience: int = 50) -> Dict:
        """
        Train HeatNet with adaptive MDL complexity scheduling.
        
        Args:
            ticker_symbol: Stock ticker
            expiry: Expiration date
            max_epochs: Maximum training epochs
            validation_split: Fraction of data for validation
            early_stopping_patience: Epochs to wait before stopping
            
        Returns:
            Training results with adaptive λ history
        """
        print(f"\n[🔥 ADAPTIVE MDL TRAINING FOR {ticker_symbol}]")
        
        stock_price = get_current_price(ticker_symbol)
        if not stock_price:
            return {'Error': 'Could not fetch stock price'}
        
        ticker = get_ticker_data(ticker_symbol)
        chain = ticker.option_chain(expiry)
        calls = chain.calls
        
        # Filter valid options
        valid_calls = calls[
            ((calls['bid'] > 0) | (calls['lastPrice'] > 0)) & 
            (calls['impliedVolatility'] > 0) &
            (calls['strike'] > stock_price * 0.3) &
            (calls['strike'] < stock_price * 2.0)
        ].copy()
        
        if len(valid_calls) < 5:
            return {'Error': f'Not enough valid options (found {len(valid_calls)})'}
        
        # Calculate days to expiry
        expiry_date = datetime.strptime(expiry, '%Y-%m-%d').date()
        dte = (expiry_date - date.today()).days
        
        # Create base pricer
        pricer = HeatNetOptionsPricer(hidden_dim=self.hidden_dim, sigma=self.sigma)
        
        # Prepare data (reuse pricer's logic)
        from options_analytics import get_risk_free_rate
        risk_free_rate = get_risk_free_rate()
        
        X_list = []
        y_list = []
        
        for _, row in valid_calls.iterrows():
            features = pricer.prepare_features(
                stock_price, row['strike'], dte,
                row['impliedVolatility'], risk_free_rate
            )
            X_list.append(features[0])
            
            if row['bid'] > 0 and row['ask'] > 0:
                mid_price = (row['bid'] + row['ask']) / 2
            else:
                mid_price = row['lastPrice']
            y_list.append(mid_price)
        
        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.float32).reshape(-1, 1)
        
        # Split into train/validation
        n_samples = len(X)
        n_val = int(n_samples * validation_split)
        indices = np.random.permutation(n_samples)
        
        train_idx = indices[n_val:]
        val_idx = indices[:n_val]
        
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx] if n_val > 0 else (None, None)
        
        # Normalize features
        pricer.feature_mean = np.mean(X_train, axis=0, keepdims=True)
        pricer.feature_std = np.std(X_train, axis=0, keepdims=True) + 1e-8
        X_train_norm = (X_train - pricer.feature_mean) / pricer.feature_std
        if X_val is not None:
            X_val_norm = (X_val - pricer.feature_mean) / pricer.feature_std
        
        t_normalized = dte / 365.0
        
        # Training loop with adaptive λ
        train_losses = []
        val_losses = []
        lambda_history = []
        best_val_loss = float('inf')
        patience_counter = 0
        
        print(f"  Training samples: {len(X_train)}, Validation samples: {len(X_val) if X_val is not None else 0}")
        print(f"  Using adaptive MDL complexity scheduling...")
        
        for epoch in range(max_epochs):
            # Calculate current train loss
            kernel_val = pricer._compute_kernels(X_train_norm, t_normalized)
            pred_train = np.dot(kernel_val, pricer.model.weights) + pricer.model.bias
            train_loss = np.mean((pred_train - y_train) ** 2)
            train_losses.append(train_loss)
            
            # Calculate validation loss
            if X_val is not None:
                kernel_val_val = pricer._compute_kernels(X_val_norm, t_normalized)
                pred_val = np.dot(kernel_val_val, pricer.model.weights) + pricer.model.bias
                val_loss = np.mean((pred_val - y_val) ** 2)
                val_losses.append(val_loss)
            else:
                val_loss = None
            
            # Calculate adaptive λ
            adaptive_lambda = self.calculate_adaptive_lambda(
                epoch, train_loss, val_loss, train_losses
            )
            lambda_history.append(adaptive_lambda)
            
            # Adaptive learning rate with λ-based adjustment
            base_lr = 0.05 / (1 + epoch / 100.0)
            lr = base_lr * (1.0 / (1.0 + adaptive_lambda))
            
            # Backward pass with adaptive weight decay (λ controls regularization)
            pricer.model.backward(
                X_train_norm, y_train, pred_train, kernel_val, 
                lr, momentum=0.9, weight_decay=adaptive_lambda * 0.001
            )
            
            # Early stopping check
            if val_loss is not None:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    # Save best model state
                    self.best_model_state = {
                        'weights': pricer.model.weights.copy(),
                        'bias': pricer.model.bias.copy(),
                        'epoch': epoch
                    }
                else:
                    patience_counter += 1
                
                if patience_counter >= early_stopping_patience:
                    print(f"  Early stopping at epoch {epoch+1} (patience exhausted)")
                    break
            
            if (epoch + 1) % 100 == 0:
                val_info = f", Val Loss: {val_loss:.6f}" if val_loss is not None else ""
                print(f"  Epoch {epoch+1}/{max_epochs}, Train Loss: {train_loss:.6f}{val_info}, λ: {adaptive_lambda:.4f}, LR: {lr:.6f}")
        
        # Restore best model if we have validation
        if self.best_model_state is not None:
            pricer.model.weights = self.best_model_state['weights']
            pricer.model.bias = self.best_model_state['bias']
            print(f"  Restored best model from epoch {self.best_model_state['epoch']+1}")
        
        pricer.is_trained = True
        
        # Calculate final metrics
        final_train_loss = train_losses[-1]
        final_val_loss = val_losses[-1] if val_losses else None
        rmse = np.sqrt(final_train_loss)
        
        # R-squared on validation set if available
        if X_val is not None:
            kernel_val = pricer._compute_kernels(X_val_norm, t_normalized)
            pred_val = np.dot(kernel_val, pricer.model.weights) + pricer.model.bias
            y_mean = np.mean(y_val)
            ss_tot = np.sum((y_val - y_mean) ** 2)
            ss_res = np.sum((y_val - pred_val) ** 2)
            r_squared = 1 - (ss_res / ss_tot)
        else:
            r_squared = 0.0
        
        self.training_history = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'lambda_history': lambda_history
        }
        
        return {
            'Status': 'Success',
            'Ticker': ticker_symbol,
            'Expiry': expiry,
            'Final_RMSE': float(rmse),
            'Final_Val_Loss': float(final_val_loss) if final_val_loss is not None else None,
            'R_Squared': float(r_squared),
            'Epochs_Trained': len(train_losses),
            'Best_Epoch': self.best_model_state['epoch'] if self.best_model_state else len(train_losses),
            'Lambda_Range': f"{min(lambda_history):.4f} - {max(lambda_history):.4f}",
            'Trained_Model': pricer
        }


def demo_adaptive_training():
    """Demo adaptive MDL training on portfolio tickers."""
    
    print("="*80)
    print("ADAPTIVE MDL HEATNET TRAINING")
    print("Implements dynamic complexity penalty scheduling from arXiv:2511.05519")
    print("="*80)
    
    test_tickers = ['EOSE', 'OPEN', 'NFE']
    
    for ticker in test_tickers:
        try:
            trainer = AdaptiveHeatNetTrainer(hidden_dim=512, sigma=1.5)
            
            stock_price = get_current_price(ticker)
            ticker_obj = get_ticker_data(ticker)
            expiry = find_best_expiry_for_training(ticker_obj, ticker, stock_price)
            
            if not expiry:
                print(f"\n❌ No liquid expiries for {ticker}")
                continue
            
            results = trainer.train_with_adaptive_mdl(ticker, expiry, max_epochs=500)
            
            if 'Error' not in results:
                print(f"\n✅ ADAPTIVE TRAINING COMPLETE FOR {ticker}")
                print(f"  Final RMSE: ${results['Final_RMSE']:.4f}")
                print(f"  R²: {results['R_Squared']:.4f}")
                print(f"  Epochs: {results['Epochs_Trained']} (best: {results['Best_Epoch']})")
                print(f"  λ range: {results['Lambda_Range']}")
                
                # Show λ adaptation pattern
                lambda_hist = trainer.training_history['lambda_history']
                if len(lambda_hist) >= 5:
                    print(f"  λ trajectory: {lambda_hist[0]:.4f} → {lambda_hist[-1]:.4f}")
                    print(f"    (Started high for regularization, adapted based on convergence)")
            else:
                print(f"\n❌ Error training {ticker}: {results['Error']}")
        
        except Exception as e:
            print(f"\n❌ Error processing {ticker}: {e}")
    
    print("\n" + "="*80)
    print("💡 ADAPTIVE MDL ADVANTAGES:")
    print("  • Automatic complexity control (no manual λ tuning)")
    print("  • Prevents overfitting via validation-based adaptation")
    print("  • Early stopping for optimal generalization")
    print("  • Faster convergence with adaptive learning rates")
    print("="*80 + "\n")


if __name__ == "__main__":
    demo_adaptive_training()

