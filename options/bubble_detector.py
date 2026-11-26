
"""
Bubble Detector Module
Based on "Time Asset Bubbles: When Can You Predict A Crash?" (arXiv:2512.21115)

Implements Log-Periodic Power Law (LPPL) fitting to detect bubble regimes
and estimate crash probabilities for options trading risk management.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize, differential_evolution
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import yfinance as yf
from dataclasses import dataclass

from src.utils.yfinance_helper import get_historical_data
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class BubbleSignal:
    """Container for bubble detection results"""
    ticker: str
    is_bubble: bool
    crash_probability: float
    critical_time: Optional[datetime]
    confidence: float
    lppl_params: Dict[str, float]
    regime: str  # NORMAL, WARNING, BUBBLE, CRITICAL
    recommendation: str
    risk_metrics: Dict[str, float]


class BubbleDetector:
    """
    Detects asset price bubbles using Log-Periodic Power Law (LPPL) model.
    
    LPPL Model: ln(p(t)) = A + B*(tc - t)^m * [1 + C*cos(ω*ln(tc - t) + φ)]
    
    Where:
    - tc: Critical time (predicted crash time)
    - m: Power law exponent (typically 0.1-0.9 for bubbles)
    - ω: Log-periodic frequency
    - C: Amplitude of oscillations
    - φ: Phase shift
    """
    
    def __init__(self, lookback_days: int = 252):
        """
        Args:
            lookback_days: Historical window for bubble detection (default 1 year)
        """
        self.lookback_days = lookback_days
        self.min_bubble_duration = 60  # Minimum days for valid bubble
        
    def detect_bubble(self, ticker: str, include_fundamentals: bool = True) -> BubbleSignal:
        """
        Main detection method - analyzes if ticker is in bubble regime.
        
        Args:
            ticker: Stock symbol
            include_fundamentals: Whether to include valuation metrics
            
        Returns:
            BubbleSignal with detection results and recommendations
        """
        logger.info(f"[BUBBLE DETECTOR] Analyzing {ticker}...")
        
        # Get price data
        prices = self._get_price_data(ticker)
        if prices is None or len(prices) < self.min_bubble_duration:
            return self._create_insufficient_data_signal(ticker)
        
        # Fit LPPL model
        lppl_params, fit_quality = self._fit_lppl(prices)
        
        # Calculate bubble metrics
        bubble_indicators = self._calculate_bubble_indicators(prices, lppl_params)
        
        # Estimate crash probability
        crash_prob = self._estimate_crash_probability(
            lppl_params, bubble_indicators, fit_quality
        )
        
        # Determine regime
        regime = self._classify_regime(crash_prob, bubble_indicators, fit_quality)
        
        # Generate recommendation
        recommendation = self._generate_recommendation(regime, crash_prob, bubble_indicators)
        
        # Calculate critical time (if in bubble)
        critical_time = self._calculate_critical_time(lppl_params) if regime in ['BUBBLE', 'CRITICAL'] else None
        
        # Build risk metrics
        risk_metrics = {
            'fit_quality': fit_quality,
            'price_acceleration': bubble_indicators['price_acceleration'],
            'volatility_ratio': bubble_indicators['volatility_ratio'],
            'drawdown_risk': bubble_indicators['drawdown_risk'],
            'days_to_critical': (critical_time - datetime.now()).days if critical_time else None
        }
        
        return BubbleSignal(
            ticker=ticker,
            is_bubble=(regime in ['BUBBLE', 'CRITICAL']),
            crash_probability=crash_prob,
            critical_time=critical_time,
            confidence=fit_quality,
            lppl_params=lppl_params,
            regime=regime,
            recommendation=recommendation,
            risk_metrics=risk_metrics
        )
    
    def _get_price_data(self, ticker: str) -> Optional[pd.Series]:
        """Fetch historical price data"""
        try:
            df = get_historical_data(ticker, period='1y')
            if df is None or df.empty:
                return None
            return df['Close']
        except Exception as e:
            logger.error(f"Error fetching data for {ticker}: {e}")
            return None
    
    def _fit_lppl(self, prices: pd.Series) -> Tuple[Dict[str, float], float]:
        """
        Fit Log-Periodic Power Law model to price data.
        
        Returns:
            (lppl_params, fit_quality): Parameters and R² goodness of fit
        """
        # Convert to log prices
        log_prices = np.log(prices.values)
        t = np.arange(len(log_prices))
        
        # Initial parameter guesses
        tc_init = len(log_prices) + 30  # Predict crash ~30 days out
        
        def lppl_residuals(params):
            """LPPL model residual function"""
            A, B, tc, m, omega, C, phi = params
            
            # Prevent tc from being too close or in the past
            if tc <= len(log_prices) or tc > len(log_prices) + 180:
                return 1e10
            
            # Model prediction
            dt = tc - t
            dt = np.maximum(dt, 0.01)  # Prevent division by zero
            
            predicted = A + B * (dt ** m) * (1 + C * np.cos(omega * np.log(dt) + phi))
            
            # Calculate residuals
            residuals = np.sum((log_prices - predicted) ** 2)
            return residuals
        
        # Parameter bounds: (A, B, tc, m, omega, C, phi)
        bounds = [
            (log_prices.min(), log_prices.max()),  # A
            (-5, 0),  # B (negative for bubble)
            (len(log_prices), len(log_prices) + 180),  # tc
            (0.1, 0.9),  # m (power law exponent)
            (1, 20),  # omega (frequency)
            (-1, 1),  # C (oscillation amplitude)
            (-np.pi, np.pi)  # phi (phase)
        ]
        
        # Use differential evolution for global optimization
        result = differential_evolution(
            lppl_residuals,
            bounds,
            maxiter=500,
            seed=42,
            atol=1e-6,
            tol=1e-6
        )
        
        params = result.x
        
        # Calculate R² fit quality
        A, B, tc, m, omega, C, phi = params
        dt = tc - t
        dt = np.maximum(dt, 0.01)
        predicted = A + B * (dt ** m) * (1 + C * np.cos(omega * np.log(dt) + phi))
        
        ss_res = np.sum((log_prices - predicted) ** 2)
        ss_tot = np.sum((log_prices - np.mean(log_prices)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)
        
        lppl_params = {
            'A': A, 'B': B, 'tc': tc, 'm': m, 
            'omega': omega, 'C': C, 'phi': phi
        }
        
        return lppl_params, max(0, r_squared)
    
    def _calculate_bubble_indicators(self, prices: pd.Series, lppl_params: Dict) -> Dict[str, float]:
        """Calculate auxiliary bubble indicators"""
        # Price acceleration (second derivative of log price)
        log_prices = np.log(prices.values)
        price_acceleration = np.mean(np.diff(np.diff(log_prices)))
        
        # Recent vs historical volatility
        recent_vol = prices.pct_change().tail(20).std()
        hist_vol = prices.pct_change().std()
        volatility_ratio = recent_vol / hist_vol if hist_vol > 0 else 1.0
        
        # Maximum drawdown from peak
        cummax = prices.cummax()
        drawdown = ((prices - cummax) / cummax).min()
        drawdown_risk = abs(drawdown) * 100
        
        # Price deviation from trend
        from scipy.signal import detrend
        detrended = detrend(log_prices)
        deviation = np.std(detrended[-30:]) / np.std(detrended)
        
        return {
            'price_acceleration': price_acceleration,
            'volatility_ratio': volatility_ratio,
            'drawdown_risk': drawdown_risk,
            'trend_deviation': deviation
        }
    
    def _estimate_crash_probability(
        self, 
        lppl_params: Dict, 
        indicators: Dict,
        fit_quality: float
    ) -> float:
        """
        Estimate probability of crash using multiple signals.
        
        Based on paper's framework combining:
        - LPPL model fit quality
        - Power law exponent (m closer to 0.5 = higher risk)
        - Oscillation amplitude (high C = instability)
        - Auxiliary indicators
        """
        # Component 1: LPPL fit quality (0-30 points)
        fit_score = min(30, fit_quality * 30)
        
        # Component 2: Power law exponent (0-25 points)
        # m near 0.5 indicates classic bubble regime
        m = lppl_params['m']
        m_score = 25 * (1 - abs(m - 0.5) / 0.4)
        
        # Component 3: Oscillation amplitude (0-20 points)
        # High |C| indicates instability
        C = abs(lppl_params['C'])
        c_score = min(20, C * 20)
        
        # Component 4: Volatility acceleration (0-15 points)
        vol_score = min(15, (indicators['volatility_ratio'] - 1) * 15)
        
        # Component 5: Price acceleration (0-10 points)
        accel_score = min(10, abs(indicators['price_acceleration']) * 100)
        
        # Combine scores (0-100)
        total_score = fit_score + m_score + c_score + vol_score + accel_score
        
        # Convert to probability (0-1)
        probability = np.clip(total_score / 100, 0, 1)
        
        return probability
    
    def _classify_regime(
        self, 
        crash_prob: float, 
        indicators: Dict,
        fit_quality: float
    ) -> str:
        """
        Classify current regime based on bubble signals.
        
        Returns: NORMAL, WARNING, BUBBLE, CRITICAL
        """
        if fit_quality < 0.3:
            return 'NORMAL'  # Poor fit = no clear bubble pattern
        
        if crash_prob >= 0.7:
            return 'CRITICAL'
        elif crash_prob >= 0.5:
            return 'BUBBLE'
        elif crash_prob >= 0.3:
            return 'WARNING'
        else:
            return 'NORMAL'
    
    def _generate_recommendation(
        self, 
        regime: str, 
        crash_prob: float,
        indicators: Dict
    ) -> str:
        """Generate trading recommendation based on regime"""
        recommendations = {
            'NORMAL': "✅ NORMAL REGIME - Standard covered call strategy appropriate",
            'WARNING': "⚠️ WARNING - Reduce position sizes by 25%, favor shorter DTE",
            'BUBBLE': "🚨 BUBBLE DETECTED - Reduce positions by 50%, avoid selling new calls",
            'CRITICAL': "🔴 CRITICAL - Close positions, avoid new trades, high crash risk"
        }
        return recommendations.get(regime, "Unknown regime")
    
    def _calculate_critical_time(self, lppl_params: Dict) -> Optional[datetime]:
        """Calculate estimated crash time (tc) from LPPL parameters"""
        tc_days = int(lppl_params['tc'])
        start_date = datetime.now() - timedelta(days=self.lookback_days)
        critical_time = start_date + timedelta(days=tc_days)
        return critical_time
    
    def _create_insufficient_data_signal(self, ticker: str) -> BubbleSignal:
        """Return default signal when data is insufficient"""
        return BubbleSignal(
            ticker=ticker,
            is_bubble=False,
            crash_probability=0.0,
            critical_time=None,
            confidence=0.0,
            lppl_params={},
            regime='INSUFFICIENT_DATA',
            recommendation="❌ Insufficient data for bubble analysis",
            risk_metrics={}
        )


def analyze_portfolio_bubble_risk(tickers: List[str]) -> pd.DataFrame:
    """
    Analyze bubble risk across entire portfolio.
    
    Args:
        tickers: List of stock symbols
        
    Returns:
        DataFrame with bubble analysis for each ticker
    """
    detector = BubbleDetector()
    results = []
    
    for ticker in tickers:
        signal = detector.detect_bubble(ticker)
        results.append({
            'Ticker': signal.ticker,
            'Regime': signal.regime,
            'Crash_Probability': f"{signal.crash_probability:.1%}",
            'Is_Bubble': '🚨' if signal.is_bubble else '✅',
            'Confidence': f"{signal.confidence:.1%}",
            'Critical_Time': signal.critical_time.strftime('%Y-%m-%d') if signal.critical_time else 'N/A',
            'Recommendation': signal.recommendation,
            'Drawdown_Risk': f"{signal.risk_metrics.get('drawdown_risk', 0):.1f}%" if signal.risk_metrics else 'N/A'
        })
    
    df = pd.DataFrame(results)
    return df


if __name__ == '__main__':
    # Example usage
    from positions_config import USER_POSITIONS
    
    print("=" * 80)
    print("PORTFOLIO BUBBLE RISK ANALYSIS")
    print("=" * 80)
    
    tickers = [pos['ticker'] for pos in USER_POSITIONS]
    results_df = analyze_portfolio_bubble_risk(tickers)
    
    print("\n" + results_df.to_string(index=False))
    
    # Detailed analysis for high-risk positions
    print("\n" + "=" * 80)
    print("DETAILED ANALYSIS FOR HIGH-RISK POSITIONS")
    print("=" * 80)
    
    detector = BubbleDetector()
    for ticker in tickers:
        signal = detector.detect_bubble(ticker)
        if signal.crash_probability > 0.3:
            print(f"\n🚨 {ticker} - {signal.regime} REGIME")
            print(f"   Crash Probability: {signal.crash_probability:.1%}")
            print(f"   {signal.recommendation}")
            if signal.critical_time:
                print(f"   Estimated Critical Time: {signal.critical_time.strftime('%Y-%m-%d')}")
            print(f"   LPPL Parameters: m={signal.lppl_params.get('m', 0):.3f}, C={signal.lppl_params.get('C', 0):.3f}")

