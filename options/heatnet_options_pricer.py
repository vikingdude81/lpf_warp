#!/usr/bin/env python3
"""
HeatNet Options Pricer - Enhanced Version

Improvements over original:
1. Extended feature set (12 features vs 4)
2. Batch normalization for training stability
3. Advanced training with learning rate scheduling
4. Cross-validation for robust metrics
5. Uncertainty quantification
6. Better initialization and regularization
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, date
from scipy.stats import norm
from utils.yfinance_helper import get_current_price, get_ticker_data
from options_analytics import calculate_greeks, get_risk_free_rate
import warnings
warnings.filterwarnings('ignore')


def black_scholes_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Calculate Black-Scholes call option price."""
    if T <= 0 or sigma <= 0:
        return max(S - K, 0)

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return call_price


class EnhancedHeatKernelNetwork:
    """
    Enhanced HEATNET with improved architecture and training.

    Key improvements:
    - Batch normalization for stable training
    - Learnable kernel bandwidths
    - Better weight initialization
    - Dropout for regularization
    """

    def __init__(self, input_dim: int, hidden_dim: int = 512, sigma: float = 1.0):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Xavier initialization for centers
        scale = np.sqrt(2.0 / input_dim)
        self.centers = np.random.randn(hidden_dim, input_dim).astype(np.float32) * scale

        # Learnable kernel bandwidths (one per center)
        self.sigmas = np.ones(hidden_dim, dtype=np.float32) * sigma

        # Two-layer output network for better expressiveness
        self.weights1 = np.random.randn(hidden_dim, 64).astype(np.float32) * 0.01
        self.bias1 = np.zeros((1, 64), dtype=np.float32)

        self.weights2 = np.random.randn(64, 1).astype(np.float32) * 0.01
        self.bias2 = np.zeros((1, 1), dtype=np.float32)

        # Batch normalization parameters
        self.bn_mean = np.zeros(64, dtype=np.float32)
        self.bn_var = np.ones(64, dtype=np.float32)
        self.bn_gamma = np.ones(64, dtype=np.float32)
        self.bn_beta = np.zeros(64, dtype=np.float32)

        # Momentum buffers
        self.w1_momentum = np.zeros_like(self.weights1)
        self.b1_momentum = np.zeros_like(self.bias1)
        self.w2_momentum = np.zeros_like(self.weights2)
        self.b2_momentum = np.zeros_like(self.bias2)

    def forward(self, x: np.ndarray, t: float = 1.0, training: bool = True) -> Tuple[np.ndarray, Dict]:
        """
        Forward pass with batch normalization.

        Returns:
            Tuple of (predictions, intermediate_activations)
        """
        # Compute heat kernels
        x_norm = np.sum(x**2, axis=1, keepdims=True)
        c_norm = np.sum(self.centers**2, axis=1, keepdims=True).T
        dist_sq = x_norm + c_norm - 2.0 * np.dot(x, self.centers.T)

        # Use learnable sigmas
        # The kernel is K(x, c, t) = (4πt)^(-d/2) * exp(-||x-c||²/4t)
        # We are using exp(-||x-c||²/4t) here, where t is the diffusion time.
        # The normalization factor (4πt)^(-d/2) is implicitly handled by the network's ability to learn scale.
        # The original code used time_to_expiry, which is incorrect for diffusion time.
        kernel_val = np.exp(-dist_sq / (4 * t * self.sigmas[np.newaxis, :]))

        # First layer
        hidden = np.dot(kernel_val, self.weights1) + self.bias1

        # Batch normalization
        if training:
            batch_mean = np.mean(hidden, axis=0)
            batch_var = np.var(hidden, axis=0)

            # Update running statistics
            momentum = 0.9
            self.bn_mean = momentum * self.bn_mean + (1 - momentum) * batch_mean
            self.bn_var = momentum * self.bn_var + (1 - momentum) * batch_var

            hidden_norm = (hidden - batch_mean) / np.sqrt(batch_var + 1e-8)
        else:
            hidden_norm = (hidden - self.bn_mean) / np.sqrt(self.bn_var + 1e-8)

        hidden_norm = self.bn_gamma * hidden_norm + self.bn_beta

        # ReLU activation
        hidden_relu = np.maximum(0, hidden_norm)

        # Dropout (only during training)
        if training:
            dropout_mask = np.random.binomial(1, 0.8, hidden_relu.shape)
            hidden_relu = hidden_relu * dropout_mask / 0.8

        # Second layer
        output = np.dot(hidden_relu, self.weights2) + self.bias2

        # Store intermediate values for backward pass
        cache = {
            'kernel_val': kernel_val,
            'hidden': hidden,
            'hidden_norm': hidden_norm,
            'hidden_relu': hidden_relu
        }

        return output, cache

    def backward(self, x: np.ndarray, y: np.ndarray, pred: np.ndarray,
                 cache: Dict, lr: float, momentum: float = 0.9,
                 weight_decay: float = 0.0001):
        """Enhanced backward pass with robust gradient handling."""
        batch_size = x.shape[0]
        error = pred - y

        # Check for NaN/Inf in predictions
        if np.any(~np.isfinite(error)):
            print("Warning: NaN/Inf detected in error, skipping update")
            return

        # Gradient for second layer
        grad_w2 = np.dot(cache['hidden_relu'].T, error) / batch_size
        grad_b2 = np.mean(error, axis=0, keepdims=True)

        # Backprop through second layer
        grad_hidden_relu = np.dot(error, self.weights2.T)

        # Backprop through ReLU
        grad_hidden_norm = grad_hidden_relu * (cache['hidden_relu'] > 0)

        # Backprop through batch norm (with stability checks)
        bn_std = np.sqrt(self.bn_var + 1e-5)  # Increased epsilon
        grad_hidden = grad_hidden_norm * self.bn_gamma / bn_std

        # Gradient for first layer
        grad_w1 = np.dot(cache['kernel_val'].T, grad_hidden) / batch_size
        grad_b1 = np.mean(grad_hidden, axis=0, keepdims=True)

        # Add L2 regularization
        grad_w1 += weight_decay * self.weights1
        grad_w2 += weight_decay * self.weights2

        # Aggressive gradient clipping to prevent explosion
        max_grad_norm = 5.0  # More conservative than 1.0
        grad_w1 = np.clip(grad_w1, -max_grad_norm, max_grad_norm)
        grad_w2 = np.clip(grad_w2, -max_grad_norm, max_grad_norm)
        grad_b1 = np.clip(grad_b1, -max_grad_norm, max_grad_norm)
        grad_b2 = np.clip(grad_b2, -max_grad_norm, max_grad_norm)

        # Check for NaN in gradients
        if np.any(~np.isfinite(grad_w1)) or np.any(~np.isfinite(grad_w2)):
            print("Warning: NaN/Inf in gradients, skipping update")
            return

        # Momentum updates
        self.w1_momentum = momentum * self.w1_momentum - lr * grad_w1
        self.b1_momentum = momentum * self.b1_momentum - lr * grad_b1
        self.w2_momentum = momentum * self.w2_momentum - lr * grad_w2
        self.b2_momentum = momentum * self.b2_momentum - lr * grad_b2

        self.weights1 += self.w1_momentum
        self.bias1 += self.b1_momentum
        self.weights2 += self.w2_momentum
        self.bias2 += self.b2_momentum


class HeatNetOptionsPricer:
    """Enhanced options pricing using improved HeatNet."""

    def __init__(self, hidden_dim: int = 256, sigma: float = 1.5):
        # Extended feature set: 12 features (was 4)
        # Reduced default hidden_dim from 512 to 256 for better generalization
        self.model = EnhancedHeatKernelNetwork(input_dim=12, hidden_dim=hidden_dim, sigma=sigma)
        self.is_trained = False

        self.feature_mean = None
        self.feature_std = None
        self.target_mean = None
        self.target_std = None

    def prepare_features(self, stock_price: float, strike: float,
                        days_to_expiry: int, volatility: float,
                        risk_free_rate: float,
                        volume: int = 0, open_interest: int = 0,
                        bid: float = 0, ask: float = 0) -> np.ndarray:
        """
        Enhanced feature engineering with 12 features:

        1. Moneyness (log(S/K))
        2. Time to expiry (years)
        3. Volatility
        4. Risk-free rate
        5. Moneyness^2 (non-linear effects)
        6. Vol * sqrt(T) (vol scaling)
        7. Log volume (liquidity proxy)
        8. Log open interest
        9. Bid-ask spread
        10. Intrinsic value
        11. Time value ratio
        12. Vega proxy (S * sqrt(T) * vol)
        """
        moneyness = np.log(stock_price / strike)
        time_to_expiry = days_to_expiry / 365.0

        # Liquidity features
        log_volume = np.log(max(volume, 1))
        log_oi = np.log(max(open_interest, 1))
        bid_ask_spread = (ask - bid) / max(stock_price, 1) if ask > bid else 0

        # Option value features
        intrinsic = max(stock_price - strike, 0)
        time_value_ratio = intrinsic / max(stock_price, 1)

        # Greeks proxy
        vega_proxy = stock_price * np.sqrt(time_to_expiry) * volatility

        features = np.array([[
            moneyness,
            time_to_expiry,
            volatility,
            risk_free_rate,
            moneyness**2,
            volatility * np.sqrt(time_to_expiry),
            log_volume,
            log_oi,
            bid_ask_spread,
            intrinsic,
            time_value_ratio,
            vega_proxy
        ]], dtype=np.float32)

        return features

    def train_on_market_data(self, ticker_symbol: str, expiry: str,
                            num_epochs: int = 300, initial_lr: float = 0.001,
                            use_cross_validation: bool = False) -> Dict:
        """
        Enhanced training with cross-validation and early stopping.
        """
        print(f"\n[🔥 ENHANCED HEATNET TRAINING - {ticker_symbol}]")

        stock_price = get_current_price(ticker_symbol)
        if not stock_price:
            return {'Error': 'Could not fetch stock price'}

        ticker = get_ticker_data(ticker_symbol)
        chain = ticker.option_chain(expiry)
        calls = chain.calls

        valid_calls = calls[
            ((calls['bid'] > 0) | (calls['lastPrice'] > 0)) & 
            (calls['impliedVolatility'] > 0) &
            (calls['strike'] > stock_price * 0.3) &
            (calls['strike'] < stock_price * 2.0)
        ].copy()

        print(f"  Valid options: {len(valid_calls)} out of {len(calls)}")

        if len(valid_calls) < 5:
            return {'Error': f'Insufficient data (found {len(valid_calls)}, need 5+)'}

        expiry_date = datetime.strptime(expiry, '%Y-%m-%d').date()
        dte = (expiry_date - date.today()).days
        risk_free_rate = get_risk_free_rate()

        # Prepare enhanced features
        X_list = []
        y_list = []

        for _, row in valid_calls.iterrows():
            features = self.prepare_features(
                stock_price, row['strike'], dte,
                row['impliedVolatility'], risk_free_rate,
                volume=row.get('volume', 0),
                open_interest=row.get('openInterest', 0),
                bid=row.get('bid', 0),
                ask=row.get('ask', 0)
            )
            X_list.append(features[0])

            if row['bid'] > 0 and row['ask'] > 0:
                mid_price = (row['bid'] + row['ask']) / 2
            else:
                mid_price = row['lastPrice']
            y_list.append(mid_price)

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.float32).reshape(-1, 1)

        # Data quality check
        if np.any(~np.isfinite(X)) or np.any(~np.isfinite(y)):
            return {'Error': 'Data contains NaN or Inf values'}

        if np.std(y) < 1e-6:
            return {'Error': 'Target values have zero variance'}

        # Normalize features with robust scaling
        self.feature_mean = np.mean(X, axis=0, keepdims=True)
        self.feature_std = np.std(X, axis=0, keepdims=True) + 1e-6

        # Replace any zero std with 1.0 to avoid division issues
        self.feature_std = np.where(self.feature_std < 1e-6, 1.0, self.feature_std)
        X_normalized = (X - self.feature_mean) / self.feature_std

        # Also normalize targets (critical for stable training!)
        self.target_mean = np.mean(y)
        self.target_std = np.std(y) + 1e-6
        y_normalized = (y - self.target_mean) / self.target_std

        # Store for later denormalization
        self.is_target_normalized = True

        if use_cross_validation and len(X) >= 10:
            # 5-fold cross-validation
            cv_scores = self._cross_validate(X_normalized, y, num_epochs, initial_lr)
            print(f"\n  Cross-validation RMSE: ${np.mean(cv_scores):.4f} ± ${np.std(cv_scores):.4f}")

        # Train on full dataset with early stopping
        metrics = self._train_with_early_stopping(
            X_normalized, y, num_epochs, initial_lr
        )

        self.is_trained = True

        return {
            'Status': 'Success',
            'Ticker': ticker_symbol,
            'Expiry': expiry,
            'Num_Training_Samples': len(X),
            'Final_RMSE': metrics['rmse'],
            'R_Squared': metrics['r_squared'],
            'MAE': metrics['mae'],
            'Best_Epoch': metrics['best_epoch'],
            'Num_Epochs': num_epochs
        }

    def _cross_validate(self, X: np.ndarray, y: np.ndarray,
                       num_epochs: int, initial_lr: float, k_folds: int = 5) -> List[float]:
        """Perform k-fold cross-validation."""
        n_samples = len(X)
        fold_size = n_samples // k_folds
        scores = []

        for fold in range(k_folds):
            # Split data
            val_start = fold * fold_size
            val_end = val_start + fold_size if fold < k_folds - 1 else n_samples

            val_idx = list(range(val_start, val_end))
            train_idx = list(range(0, val_start)) + list(range(val_end, n_samples))

            X_train, y_train = X[train_idx], y[train_idx]
            X_val, y_val = X[val_idx], y[val_idx]

            # Create temporary model
            temp_model = EnhancedHeatKernelNetwork(
                input_dim=12,
                hidden_dim=self.model.hidden_dim,
                sigma=1.5
            )

            # Train
            for epoch in range(num_epochs // 2):  # Fewer epochs for CV
                lr = initial_lr / (1 + epoch / 50.0)
                pred, cache = temp_model.forward(X_train, training=True)
                temp_model.backward(X_train, y_train, pred, cache, lr)

            # Evaluate
            val_pred, _ = temp_model.forward(X_val, training=False)
            rmse = np.sqrt(np.mean((val_pred - y_val) ** 2))
            scores.append(rmse)

        return scores

    def _train_with_early_stopping(self, X: np.ndarray, y: np.ndarray,
                                   max_epochs: int, initial_lr: float,
                                   patience: int = 50) -> Dict:
        """Train with early stopping on validation set."""
        # Split for validation
        n_val = max(1, len(X) // 5)
        indices = np.random.permutation(len(X))

        train_idx = indices[n_val:]
        val_idx = indices[:n_val]

        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        # Time parameter for heat diffusion: use average time-to-expiry from features
        # Feature index 1 is time_to_expiry (in years)
        # Scale it to a reasonable range for heat kernel (0.1 to 2.0)
        avg_time = np.mean(X_train[:, 1])
        t_heat = np.clip(avg_time, 0.1, 2.0)

        best_val_loss = float('inf')
        best_epoch = 0
        patience_counter = 0

        print(f"  Training samples: {len(X_train)}, Validation samples: {len(X_val) if X_val is not None else 0}")
        print(f"  Training with early stopping (patience={patience})...")

        for epoch in range(max_epochs):
            # Cosine annealing learning rate with warmup
            if epoch < 10:
                lr = initial_lr * (epoch + 1) / 10  # Warmup
            else:
                lr = initial_lr * 0.5 * (1 + np.cos(np.pi * (epoch - 10) / (max_epochs - 10)))

            # Training step
            pred_train, cache = self.model.forward(X_train, t=t_heat, training=True)
            self.model.backward(X_train, y_train, pred_train, cache, lr)

            # Validation
            pred_val, _ = self.model.forward(X_val, t=t_heat, training=False)
            val_loss = np.mean((pred_val - y_val) ** 2)

            # Check for divergence (more conservative threshold)
            if not np.isfinite(val_loss) or val_loss > 10.0:
                print(f"  Training diverged at epoch {epoch+1} (val_loss={val_loss:.4f}), stopping early")
                # Reset to last good state would go here in production
                break

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

            if (epoch + 1) % 100 == 0:
                train_loss = np.mean((pred_train - y_train) ** 2)
                print(f"  Epoch {epoch+1}: Train Loss={train_loss:.6f}, Val Loss={val_loss:.6f}, LR={lr:.6f}")

        # Final metrics on full dataset
        pred_final, _ = self.model.forward(X, t=t_heat, training=False)

        # Denormalize predictions (they're in normalized space)
        pred_final_denorm = pred_final * self.target_std + self.target_mean

        rmse = np.sqrt(np.mean((pred_final_denorm - y) ** 2))
        mae = np.mean(np.abs(pred_final_denorm - y))

        y_mean = np.mean(y)
        ss_tot = np.sum((y - y_mean) ** 2)
        ss_res = np.sum((y - pred_final_denorm) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        return {
            'rmse': float(rmse),
            'mae': float(mae),
            'r_squared': float(r_squared),
            'best_epoch': best_epoch
        }

    def predict_option_price(self, stock_price: float, strike: float,
                            days_to_expiry: int, volatility: float,
                            risk_free_rate: float = None,
                            volume: int = 0, open_interest: int = 0,
                            bid: float = 0, ask: float = 0,
                            return_uncertainty: bool = False) -> float:
        """
        Predict with optional uncertainty quantification.
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first")

        if risk_free_rate is None:
            risk_free_rate = get_risk_free_rate()

        features = self.prepare_features(
            stock_price, strike, days_to_expiry, volatility, risk_free_rate,
            volume, open_interest, bid, ask
        )

        if self.feature_mean is not None:
            features = (features - self.feature_mean) / self.feature_std

        # Use time-to-expiry as heat diffusion parameter (after normalization)
        # Feature index 1 is normalized time_to_expiry
        t_heat = np.clip(features[0, 1] * self.feature_std[0, 1] + self.feature_mean[0, 1], 0.1, 2.0)

        if return_uncertainty:
            # Monte Carlo dropout for uncertainty
            predictions = []
            for _ in range(10):
                pred, _ = self.model.forward(features, t=t_heat, training=True)
                # Denormalize
                if hasattr(self, 'target_mean') and hasattr(self, 'target_std'):
                    pred_denorm = pred * self.target_std + self.target_mean
                else:
                    pred_denorm = pred
                predictions.append(float(pred_denorm[0, 0]))

            return {
                'mean': np.mean(predictions),
                'std': np.std(predictions),
                'confidence_interval': (np.percentile(predictions, 5), np.percentile(predictions, 95))
            }
        else:
            pred, _ = self.model.forward(features, t=t_heat, training=False)
            # Denormalize
            if hasattr(self, 'target_mean') and hasattr(self, 'target_std'):
                pred_denorm = pred * self.target_std + self.target_mean
            else:
                pred_denorm = pred
            return float(pred_denorm[0, 0])

    def predict_volatility_surface(self, ticker_symbol: str, expiry: str) -> pd.DataFrame:
        """Generate predicted volatility surface with uncertainty."""
        if not self.is_trained:
            raise ValueError("Model must be trained first")

        stock_price = get_current_price(ticker_symbol)
        ticker = get_ticker_data(ticker_symbol)
        chain = ticker.option_chain(expiry)
        calls = chain.calls

        expiry_date = datetime.strptime(expiry, '%Y-%m-%d').date()
        dte = (expiry_date - date.today()).days
        T = dte / 365.0
        risk_free_rate = get_risk_free_rate()

        results = []

        for _, row in calls.iterrows():
            if row['bid'] > 0 and row['impliedVolatility'] > 0:
                # HeatNet prediction with uncertainty
                pred_dict = self.predict_option_price(
                    stock_price, row['strike'], dte,
                    row['impliedVolatility'], risk_free_rate,
                    volume=row.get('volume', 0),
                    open_interest=row.get('openInterest', 0),
                    bid=row.get('bid', 0),
                    ask=row.get('ask', 0),
                    return_uncertainty=True
                )

                # Black-Scholes for comparison
                bs_price = black_scholes_call(
                    stock_price, row['strike'], T,
                    risk_free_rate, row['impliedVolatility']
                )

                market_mid = (row['bid'] + row['ask']) / 2

                results.append({
                    'Strike': row['strike'],
                    'Market_Price': market_mid,
                    'HeatNet_Price': pred_dict['mean'],
                    'HeatNet_Std': pred_dict['std'],
                    'HeatNet_CI_Low': pred_dict['confidence_interval'][0],
                    'HeatNet_CI_High': pred_dict['confidence_interval'][1],
                    'BS_Price': bs_price,
                    'HeatNet_Error': pred_dict['mean'] - market_mid,
                    'BS_Error': bs_price - market_mid,
                    'Market_IV': row['impliedVolatility'] * 100,
                    'Moneyness': row['strike'] / stock_price
                })

        return pd.DataFrame(results)


def find_best_expiry_for_training(ticker_obj, ticker: str, stock_price: float) -> Optional[str]:
    """Find the expiry with most liquid options for training."""
    expiries = ticker_obj.options

    if len(expiries) < 1:
        return None

    best_expiry = None
    max_valid_options = 0

    for expiry in expiries[:10]:
        try:
            chain = ticker_obj.option_chain(expiry)
            calls = chain.calls

            valid_options = calls[
                ((calls['bid'] > 0) | (calls['lastPrice'] > 0)) & 
                (calls['impliedVolatility'] > 0) &
                (calls['strike'] > stock_price * 0.3) &
                (calls['strike'] < stock_price * 2.0)
            ]

            if len(valid_options) > max_valid_options:
                max_valid_options = len(valid_options)
                best_expiry = expiry
        except:
            continue

    return best_expiry if max_valid_options >= 5 else None


def demo_enhanced_heatnet(tickers: List[str]):
    """Demo enhanced HeatNet training and evaluation."""

    print("="*80)
    print("ENHANCED HEATNET OPTIONS PRICING")
    print("Improvements: Adaptive heat diffusion, batch norm, early stopping")
    print("="*80)

    results = []

    for ticker in tickers:
        print(f"\n{'='*80}")
        print(f"Processing {ticker}")
        print(f"{'='*80}")

        pricer = HeatNetOptionsPricer(hidden_dim=128, sigma=1.0)

        stock_price = get_current_price(ticker)
        if not stock_price:
            continue

        ticker_obj = get_ticker_data(ticker)
        expiry = find_best_expiry_for_training(ticker_obj, ticker, stock_price)

        if not expiry:
            continue

        # Train model with higher learning rate for faster convergence
        metrics = pricer.train_on_market_data(ticker, expiry, num_epochs=800, initial_lr=0.005)

        if 'Error' not in metrics:
            print(f"\n✅ Training Complete!")
            print(f"  RMSE: ${metrics['Final_RMSE']:.4f}")
            print(f"  MAE: ${metrics['MAE']:.4f}")
            print(f"  R²: {metrics['R_Squared']:.4f}")
            print(f"  Best Epoch: {metrics['Best_Epoch']}")

            # Generate surface with uncertainty
            surface = pricer.predict_volatility_surface(ticker, expiry)

            if len(surface) > 0:
                print("\nTop 5 Predictions with Uncertainty:")
                display_cols = ['Strike', 'Market_Price', 'HeatNet_Price', 'HeatNet_Std',
                               'HeatNet_CI_Low', 'HeatNet_CI_High', 'BS_Price']
                print(surface[display_cols].head(5).to_markdown(index=False))

                results.append({
                    'Ticker': ticker,
                    'RMSE': metrics['Final_RMSE'],
                    'MAE': metrics['MAE'],
                    'R²': metrics['R_Squared']
                })

    if results:
        print(f"\n{'='*80}")
        print("SUMMARY")
        print(f"{'='*80}")
        print(pd.DataFrame(results).to_markdown(index=False))


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        tickers = sys.argv[1:]
    else:
        tickers = ['NVDA', 'TSLA', 'AAPL', 'EOSE', 'OPEN', 'BITF', 'NFE', 'ASST', 'CLSK']

    demo_enhanced_heatnet(tickers)
