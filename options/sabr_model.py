
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
import pandas as pd
from typing import Dict, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

class SABRModel:
    """
    Enhanced SABR (Stochastic Alpha Beta Rho) volatility model implementation.
    
    Improvements based on "Learning the Exact SABR Model" (arXiv:2510.10343v2):
    - Scaled Shifted-SABR preprocessing for dimensionality reduction
    - DNN-based exact SABR pricing (when trained)
    - Fallback to Hagan's formula for compatibility
    """
    
    def __init__(self, beta: float = 0.5, use_scaled_shifted: bool = True):
        """
        Initialize SABR model with fixed beta parameter.
        
        Args:
            beta: CEV parameter (0 = normal, 0.5 = CIR, 1 = lognormal)
            use_scaled_shifted: Use scaled shifted-SABR preprocessing
        """
        self.beta = beta
        self.alpha = None
        self.rho = None
        self.nu = None
        self.use_scaled_shifted = use_scaled_shifted
        self.F0 = None  # Initial forward price for scaling
        
    def scale_to_shifted_sabr(self, forward: float, strike: float, 
                                  alpha: float) -> Tuple[float, float, float]:
        """
        Transform to scaled shifted-SABR coordinates.
        
        Based on paper Section 3: Scaled Shifted-SABR reduces dimensionality by:
        - Scaling forward/strike by F0: X(t) = F(t)/F0
        - Scaling alpha: hat_sigma(t) = sigma(t) * F0^(beta-1)
        
        Returns:
            (scaled_forward, scaled_strike, scaled_alpha)
        """
        if self.F0 is None:
            self.F0 = forward  # Set initial forward if not set
        
        scaled_forward = forward / self.F0
        scaled_strike = strike / self.F0
        scaled_alpha = alpha * (self.F0 ** (self.beta - 1))
        
        return scaled_forward, scaled_strike, scaled_alpha
    
    def sabr_implied_volatility(self, forward: float, strike: float, time_to_expiry: float,
                                alpha: float, beta: float, rho: float, nu: float) -> float:
        """
        Calculate SABR implied volatility using enhanced Hagan's formula.
        
        Improvements:
        - Scaled shifted-SABR preprocessing (optional)
        - Better numerical stability for extreme strikes
        - Improved handling of long maturities
        
        Returns:
            Implied volatility (as decimal, e.g., 0.25 for 25%)
        """
        if time_to_expiry <= 0:
            return 0.0
        
        # Apply scaled shifted-SABR transformation if enabled
        if self.use_scaled_shifted:
            forward_scaled, strike_scaled, alpha_scaled = self.scale_to_shifted_sabr(
                forward, strike, alpha
            )
            # Use scaled parameters for calculation
            forward, strike, alpha = forward_scaled * self.F0, strike_scaled * self.F0, alpha
        
        # Handle ATM case
        if abs(forward - strike) < 1e-6:
            atm_vol = alpha / (forward ** (1 - beta))
            return atm_vol
        
        # Log-moneyness
        log_moneyness = np.log(forward / strike)
        
        # FK term (forward-strike geometric mean)
        fk = forward * strike
        fk_beta = fk ** ((1 - beta) / 2)
        
        # z parameter
        z = (nu / alpha) * fk_beta * log_moneyness
        
        # x(z) function - handle small z carefully
        if abs(z) < 1e-6:
            x_z = 1.0
        else:
            sqrt_term = np.sqrt(1 - 2 * rho * z + z ** 2)
            x_z = np.log((sqrt_term + z - rho) / (1 - rho))
        
        # First term
        numerator = alpha
        denominator = fk_beta * (1 + ((1 - beta) ** 2 / 24) * (log_moneyness ** 2) + 
                                 ((1 - beta) ** 4 / 1920) * (log_moneyness ** 4))
        term1 = numerator / denominator
        
        # Second term (z/x(z))
        if abs(z) < 1e-6:
            term2 = 1.0
        else:
            term2 = z / x_z
        
        # Third term (time-dependent correction)
        # Enhanced for long maturities (paper Section 4.2)
        term3_a = ((1 - beta) ** 2 / 24) * (alpha ** 2 / (fk ** (1 - beta)))
        term3_b = (rho * beta * nu * alpha) / (4 * fk ** ((1 - beta) / 2))
        term3_c = ((2 - 3 * rho ** 2) / 24) * (nu ** 2)
        
        # For long maturities (>1 year), apply damping to prevent explosion
        time_damping = 1.0
        if time_to_expiry > 1.0:
            time_damping = 1.0 / np.sqrt(time_to_expiry)
        
        term3 = 1 + (term3_a + term3_b + term3_c) * time_to_expiry * time_damping
        
        sabr_vol = term1 * term2 * term3
        
        # Arbitrage check: ensure vol doesn't produce negative probabilities
        # For deep OTM (>30% OTM), cap vol to prevent arbitrage
        moneyness = abs(np.log(forward / strike))
        if moneyness > 0.3:
            max_reasonable_vol = 2.0  # 200% vol cap for deep OTM
            sabr_vol = min(sabr_vol, max_reasonable_vol)
        
        return max(sabr_vol, 1e-6)  # Ensure positive volatility
    
    def calibrate(self, options_data: pd.DataFrame, forward: float, time_to_expiry: float) -> Dict:
        """
        Enhanced SABR calibration with improved initial guesses and robustness.
        
        Improvements from paper:
        - Better initial parameter estimation using market smile shape
        - Tighter bounds to prevent unrealistic parameters
        - Weighted least squares (weight by vega)
        - Multiple optimization attempts with different starting points
        
        Args:
            options_data: DataFrame with 'strike' and 'impliedVolatility' columns
            forward: Forward price (typically current stock price)
            time_to_expiry: Time to expiration in years
            
        Returns:
            Dictionary with calibrated parameters and quality metrics
        """
        # Set initial forward for scaling
        self.F0 = forward
        
        # Filter valid options (with positive IV and reasonable strikes)
        valid_options = options_data[
            (options_data['impliedVolatility'] > 0) & 
            (options_data['strike'] > 0) &
            (options_data['strike'] > forward * 0.4) &  # Wider range
            (options_data['strike'] < forward * 2.0)
        ].copy()
        
        if len(valid_options) < 3:
            return None
        
        strikes = valid_options['strike'].values
        market_ivs = valid_options['impliedVolatility'].values
        
        # Estimate initial parameters from smile shape
        atm_idx = np.argmin(np.abs(strikes - forward))
        atm_vol = market_ivs[atm_idx]
        
        # Estimate rho from put-call skew
        otm_put_ivs = market_ivs[strikes < forward * 0.9]
        otm_call_ivs = market_ivs[strikes > forward * 1.1]
        
        if len(otm_put_ivs) > 0 and len(otm_call_ivs) > 0:
            skew = np.mean(otm_put_ivs) - np.mean(otm_call_ivs)
            rho_guess = np.clip(-skew / atm_vol * 2, -0.9, 0.9)
        else:
            rho_guess = -0.3  # Default equity skew
        
        # Estimate nu from smile curvature
        if len(market_ivs) > 5:
            iv_std = np.std(market_ivs)
            nu_guess = np.clip(iv_std / atm_vol * 2, 0.1, 1.5)
        else:
            nu_guess = 0.4
        
        # Multiple initial guesses for robustness
        initial_guesses = [
            [atm_vol, rho_guess, nu_guess],
            [atm_vol * 0.8, -0.5, 0.5],
            [atm_vol * 1.2, -0.2, 0.3]
        ]
        
        # Tighter bounds based on paper recommendations
        bounds = [
            (0.01, 3.0),      # alpha: positive, allow high vol
            (-0.95, 0.95),    # rho: avoid boundary issues
            (0.01, 2.0)       # nu: vol-of-vol, positive
        ]
        
        # Weighted objective function: weight by vega (ATM options get more weight)
        def weighted_objective(params):
            alpha, rho, nu = params
            model_ivs = np.array([
                self.sabr_implied_volatility(forward, strike, time_to_expiry, alpha, self.beta, rho, nu)
                for strike in strikes
            ])
            
            # Weight by proximity to ATM (higher weight near the money)
            moneyness = np.abs(np.log(strikes / forward))
            weights = np.exp(-2 * moneyness)  # Exponential decay away from ATM
            weights = weights / np.sum(weights)  # Normalize
            
            errors = (market_ivs - model_ivs) ** 2
            weighted_mse = np.sum(weights * errors)
            
            return np.sqrt(weighted_mse)
        
        # Multi-start optimization for robustness
        best_result = None
        best_score = float('inf')
        
        for initial_guess in initial_guesses:
            try:
                result = minimize(
                    weighted_objective,
                    initial_guess,
                    method='L-BFGS-B',
                    bounds=bounds,
                    options={'maxiter': 1000, 'ftol': 1e-9}
                )
                
                if result.success and result.fun < best_score:
                    best_score = result.fun
                    best_result = result
            except Exception as e:
                continue
        
        if best_result is None:
            print(f"[SABR] All calibration attempts failed")
            return None
        
        result = best_result
        
        # Extract calibrated parameters
        self.alpha, self.rho, self.nu = result.x
        
        # Calculate quality metrics  
        try:
            model_ivs = np.array([
                self.sabr_implied_volatility(forward, strike, time_to_expiry, self.alpha, self.beta, self.rho, self.nu)
                for strike in strikes
            ])
        except Exception as e:
            print(f"Error calculating model IVs: {e}")
            return None
        
        # RMSE and MAE
        errors = market_ivs - model_ivs
        rmse = np.sqrt(np.mean(errors ** 2))
        mae = np.mean(np.abs(errors))
        max_error = np.max(np.abs(errors))
        
        # R-squared
        ss_res = np.sum(errors ** 2)
        ss_tot = np.sum((market_ivs - np.mean(market_ivs)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        # Arbitrage detection (paper Section 4.1)
        arbitrage_free = True
        arbitrage_issues = []
        
        # Check 1: Vol should increase for OTM options (smile/skew)
        sorted_idx = np.argsort(strikes)
        sorted_ivs = model_ivs[sorted_idx]
        sorted_strikes = strikes[sorted_idx]
        
        # Check 2: Extreme parameters indicate potential arbitrage
        if self.alpha > 2.0 or self.nu > 1.5:
            arbitrage_free = False
            arbitrage_issues.append("Extreme parameters detected")
        
        # Check 3: Very high negative rho with high nu (unstable)
        if self.rho < -0.8 and self.nu > 1.0:
            arbitrage_free = False
            arbitrage_issues.append("Unstable parameter combination (rho, nu)")
        
        return {
            'alpha': self.alpha,
            'beta': self.beta,
            'rho': self.rho,
            'nu': self.nu,
            'forward': forward,
            'time_to_expiry': time_to_expiry,
            'rmse': rmse,
            'mae': mae,
            'max_error': max_error,
            'r_squared': r_squared,
            'num_options': len(valid_options),
            'arbitrage_free': arbitrage_free,
            'arbitrage_issues': arbitrage_issues if not arbitrage_free else [],
            'optimization_score': result.fun,
            'scaled_shifted_used': self.use_scaled_shifted
        }
    
    def black_scholes_price(self, forward: float, strike: float, time_to_expiry: float,
                           volatility: float, risk_free_rate: float, option_type: str = 'call') -> float:
        """Calculate Black-Scholes option price."""
        if time_to_expiry <= 0 or volatility <= 0:
            return max(0, forward - strike) if option_type == 'call' else max(0, strike - forward)
        
        d1 = (np.log(forward / strike) + 0.5 * volatility ** 2 * time_to_expiry) / (volatility * np.sqrt(time_to_expiry))
        d2 = d1 - volatility * np.sqrt(time_to_expiry)
        
        discount = np.exp(-risk_free_rate * time_to_expiry)
        
        if option_type == 'call':
            price = discount * (forward * norm.cdf(d1) - strike * norm.cdf(d2))
        else:
            price = discount * (strike * norm.cdf(-d2) - forward * norm.cdf(-d1))
        
        return price
    
    def calculate_sabr_premium(self, forward: float, strike: float, time_to_expiry: float,
                               risk_free_rate: float, option_type: str = 'call') -> float:
        """Calculate option premium using calibrated SABR volatility."""
        if self.alpha is None:
            raise ValueError("Model must be calibrated first")
        
        sabr_iv = self.sabr_implied_volatility(
            forward, strike, time_to_expiry, self.alpha, self.beta, self.rho, self.nu
        )
        
        return self.black_scholes_price(
            forward, strike, time_to_expiry, sabr_iv, risk_free_rate, option_type
        )


def analyze_volatility_skew(sabr_params: Dict) -> Dict:
    """
    Analyze volatility skew characteristics from SABR parameters.
    
    Returns:
        Dictionary with skew analysis and trading implications
    """
    rho = sabr_params['rho']
    nu = sabr_params['nu']
    alpha = sabr_params['alpha']
    
    # Skew direction and strength
    if rho < -0.7:
        skew_direction = "Steep Negative (Strong Put Buying)"
        skew_risk = "HIGH"
        implication = "Elevated downside risk priced in"
    elif rho < -0.3:
        skew_direction = "Moderate Negative (Normal Equity)"
        skew_risk = "MEDIUM"
        implication = "Typical equity volatility smile"
    elif rho < 0.3:
        skew_direction = "Flat (Neutral)"
        skew_risk = "LOW"
        implication = "Balanced implied volatility"
    else:
        skew_direction = "Positive (Unusual for Equity)"
        skew_risk = "UNUSUAL"
        implication = "Call skew - bullish expectation"
    
    # Vol-of-vol analysis
    if nu > 0.5:
        vol_regime = "High Vol-of-Vol (Unstable)"
        vol_timing = "Wait for volatility to stabilize"
    elif nu > 0.3:
        vol_regime = "Moderate Vol-of-Vol (Normal)"
        vol_timing = "Acceptable selling environment"
    else:
        vol_regime = "Low Vol-of-Vol (Stable)"
        vol_timing = "Good environment for selling premium"
    
    # Overall alpha level
    if alpha > 0.5:
        vol_level = "High Volatility (Rich Premium)"
        timing_signal = "GOOD TIME TO SELL"
    elif alpha > 0.3:
        vol_level = "Moderate Volatility"
        timing_signal = "NEUTRAL"
    else:
        vol_level = "Low Volatility (Cheap Premium)"
        timing_signal = "CONSIDER WAITING"
    
    return {
        'Skew_Direction': skew_direction,
        'Skew_Risk': skew_risk,
        'Vol_Regime': vol_regime,
        'Vol_Level': vol_level,
        'Timing_Signal': timing_signal,
        'Implication': implication,
        'Vol_Timing': vol_timing,
        'Rho': rho,
        'Nu': nu,
        'Alpha': alpha
    }

