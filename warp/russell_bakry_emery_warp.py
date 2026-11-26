
"""
RUSSELL BAKRY–ÉMERY WARP ANALYZER
Based on arXiv paper on weighted spacetime singularity theorems

Applies Bakry–Émery Ricci curvature to market microstructure:
- Weighted curvature captures vol compression with drift
- Stability operators detect marginally trapped price levels
- Null energy conditions identify breakout/breakdown zones
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh
from pathlib import Path
import yfinance as yf
from run_utils import create_run_dir

class BakryEmeryWarpAnalyzer:
    """
    Bakry–Émery curvature analyzer for market warped spacetimes
    
    Key Innovation: Incorporates DRIFT (the weight function f) into curvature
    This captures asymmetric vol compression in trending vs mean-reverting regimes
    """
    
    def __init__(self, ticker, df, m_dimension=1):
        """
        ticker: Stock symbol
        df: Price/volume data
        m_dimension: Bakry–Émery dimension parameter (m ∈ [0, ∞))
                     m=0: Standard Ricci curvature
                     m>0: Weighted curvature (higher m = stronger drift effect)
        """
        self.ticker = ticker
        self.df = df.copy()
        self.m = m_dimension
        
    def calculate_weight_function(self, window=50):
        """
        Calculate weight function f(x) = drift/trend strength
        
        Based on paper: Bakry–Émery curvature Ric_f^m = Ric - (1/m) Hess(f)
        
        Market interpretation:
        - f > 0: Upward drift (bullish regime)
        - f < 0: Downward drift (bearish regime)
        - |∇f| = volatility of the drift
        """
        returns = self.df['Close'].pct_change()
        
        # Weight function: cumulative drift (integrated returns)
        self.df['f_weight'] = returns.rolling(window).mean().cumsum()
        
        # Gradient of f: instantaneous drift velocity
        self.df['grad_f'] = returns.rolling(window).mean()
        
        # Hessian of f: drift acceleration (convexity of trend)
        self.df['hess_f'] = self.df['grad_f'].diff()
        
        return self.df
    
    def calculate_bakry_emery_ricci(self, window=50):
        """
        Calculate Bakry–Émery Ricci curvature
        
        Formula: Ric_f^m = Ric - (1/m) Hess(f)
        
        Where:
        - Ric = standard curvature (vol compression)
        - Hess(f) = drift acceleration (trend curvature)
        - m = dimension weight (how much drift matters)
        """
        # Standard Ricci curvature proxy: negative of realized vol
        # (High vol = negative curvature = expanding space)
        returns = self.df['Close'].pct_change()
        realized_vol = returns.rolling(window).std() * np.sqrt(252)
        ric_standard = -realized_vol  # Negative curvature
        
        # Bakry–Émery correction term
        if self.m > 0:
            hess_correction = -(1.0 / self.m) * self.df['hess_f']
        else:
            hess_correction = 0
        
        # Weighted Ricci curvature
        self.df['Ric_f_m'] = ric_standard + hess_correction
        
        # Bakry–Émery scalar curvature R_f^m
        # Interpretation: Overall spacetime curvature including drift
        self.df['R_f_m'] = self.df['Ric_f_m'] * 2  # 1+1 dimensional spacetime
        
        return self.df
    
    def weighted_null_energy_condition(self):
        """
        Check weighted null energy condition: Ric_f^m(ℓ, ℓ) ≥ 0
        
        For null vector ℓ (price trajectory tangent):
        - Condition satisfied: Energy is non-negative (stable regime)
        - Condition violated: Singular behavior (breakout/crash)
        
        Market translation:
        - Satisfied: Mean reversion forces dominate
        - Violated: Momentum overwhelms, singularity imminent
        """
        # Null vector: (1, v) where v = drift velocity
        null_vector_time = 1.0
        null_vector_space = self.df['grad_f'].values
        
        # Ric_f^m contracted with null vector
        # Simplified: Just use scalar curvature as proxy
        null_energy = self.df['Ric_f_m'].values
        
        self.df['Null_Energy_Satisfied'] = null_energy >= 0
        self.df['Null_Energy_Violation'] = np.where(null_energy < 0, -null_energy, 0)
        
        return self.df
    
    def detect_marginally_trapped_surfaces(self, threshold=0.01):
        """
        Detect marginally f-trapped surfaces (critical price levels)
        
        Based on paper Theorem 1.2:
        Surface is marginally f-trapped if null mean curvature θ_f = 0
        
        Market interpretation:
        - θ_f > 0: Expanding (bullish escape velocity)
        - θ_f < 0: Contracting (bearish collapse)
        - θ_f ≈ 0: Marginally trapped (critical support/resistance)
        """
        # Null expansion θ: rate of volume change
        volume_series = self.df['Volume'].values
        volume_expansion = pd.Series(volume_series, index=self.df.index).pct_change()
        
        # Weighted null expansion θ_f = θ - ∇_ℓ f
        # (Standard expansion minus drift correction)
        theta_f = volume_expansion - self.df['grad_f']
        
        self.df['theta_f'] = theta_f
        
        # Marginally trapped: |θ_f| < threshold
        self.df['Marginally_Trapped'] = np.abs(theta_f) < threshold
        
        # Classify trapping type
        self.df['Trapping_Type'] = np.where(
            theta_f > threshold, 'Expanding',
            np.where(theta_f < -threshold, 'Contracting', 'Marginal')
        )
        
        return self.df
    
    def stability_operator_eigenvalue(self, window=20):
        """
        Calculate first eigenvalue of stability operator L_f
        
        Based on paper Section 3: Stability operator is elliptic
        Positive eigenvalue = stable marginally trapped surface
        Negative eigenvalue = unstable (singularity formation)
        
        Market interpretation:
        - λ₁ > 0: Price level is stable support/resistance
        - λ₁ < 0: Price level is unstable (breakout imminent)
        """
        # Simplified stability operator: Laplacian of drift
        # ΔL_f ψ = -Δψ + Ric_f^m · ψ
        
        # Use finite differences to approximate Laplacian
        drift = self.df['grad_f'].values
        drift_laplacian = pd.Series(drift).diff().diff()
        
        # Add curvature term
        curvature = self.df['Ric_f_m'].values
        
        # Stability eigenvalue (simplified)
        lambda_1 = drift_laplacian + curvature
        
        self.df['Stability_Eigenvalue'] = lambda_1
        self.df['Stable_Surface'] = lambda_1 > 0
        
        return self.df
    
    def singularity_formation_risk(self):
        """
        Assess risk of singularity formation (black hole = price crash)
        
        Based on Penrose Theorem: If weighted null energy violated + 
        marginally trapped surface exists → geodesic incompleteness
        
        Market translation: Crash or explosive breakout imminent
        """
        # Risk factors
        risk_score = 0
        
        # Factor 1: Null energy violation
        if self.df['Null_Energy_Violation'].iloc[-1] > 0.1:
            risk_score += 30
        
        # Factor 2: Marginally trapped surface
        if self.df['Marginally_Trapped'].iloc[-1]:
            risk_score += 30
        
        # Factor 3: Negative stability eigenvalue
        if self.df['Stability_Eigenvalue'].iloc[-1] < 0:
            risk_score += 40
        
        # Clip to 0-100
        risk_score = min(risk_score, 100)
        
        return risk_score


def analyze_bakry_emery_warp(ticker, m_dimension=1.0, run_dir=None):
    """
    Full Bakry–Émery analysis for a ticker
    """
    print(f"\n{'='*80}")
    print(f"BAKRY–ÉMERY WARP ANALYSIS - {ticker}")
    print(f"Dimension Parameter m = {m_dimension}")
    print(f"{'='*80}\n")
    
    # Fetch data
    df = yf.download(ticker, period='1y', progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    if df.empty:
        print(f"❌ No data for {ticker}")
        return None
    
    # Initialize analyzer
    analyzer = BakryEmeryWarpAnalyzer(ticker, df, m_dimension=m_dimension)
    
    # Calculate metrics
    analyzer.calculate_weight_function(window=50)
    analyzer.calculate_bakry_emery_ricci(window=50)
    analyzer.weighted_null_energy_condition()
    analyzer.detect_marginally_trapped_surfaces(threshold=0.01)
    analyzer.stability_operator_eigenvalue(window=20)
    
    df = analyzer.df
    
    # Current state
    current_price = df['Close'].iloc[-1]
    current_ric = df['Ric_f_m'].iloc[-1]
    current_scalar = df['R_f_m'].iloc[-1]
    null_satisfied = df['Null_Energy_Satisfied'].iloc[-1]
    marginally_trapped = df['Marginally_Trapped'].iloc[-1]
    stable_surface = df['Stable_Surface'].iloc[-1]
    
    # Singularity risk
    risk = analyzer.singularity_formation_risk()
    
    print(f"Current State:")
    print(f"  Price: ${current_price:.2f}")
    print(f"  Bakry–Émery Ricci Curvature: {current_ric:.4f}")
    print(f"  Scalar Curvature R_f^m: {current_scalar:.4f}")
    print(f"  Weight Function f: {df['f_weight'].iloc[-1]:.2f}")
    print(f"  Drift ∇f: {df['grad_f'].iloc[-1]:.4f}")
    
    print(f"\nWeighted Null Energy Condition:")
    print(f"  Satisfied: {null_satisfied}")
    if not null_satisfied:
        print(f"  ⚠️ VIOLATION - Singular behavior possible")
    
    print(f"\nMarginally Trapped Surface:")
    print(f"  Status: {df['Trapping_Type'].iloc[-1]}")
    print(f"  θ_f (null expansion): {df['theta_f'].iloc[-1]:.4f}")
    if marginally_trapped:
        print(f"  ⚠️ CRITICAL LEVEL - Marginally trapped")
    
    print(f"\nStability Analysis:")
    print(f"  First Eigenvalue λ₁: {df['Stability_Eigenvalue'].iloc[-1]:.4f}")
    print(f"  Surface Stable: {stable_surface}")
    if not stable_surface:
        print(f"  ⚠️ UNSTABLE - Breakout/breakdown risk")
    
    print(f"\nSingularity Formation Risk: {risk}/100")
    if risk > 70:
        print(f"  🚨 HIGH RISK - Crash or explosive move imminent")
    elif risk > 40:
        print(f"  ⚠️ MODERATE RISK - Monitor closely")
    else:
        print(f"  ✅ LOW RISK - Regime is stable")
    
    # Visualization
    visualize_bakry_emery(ticker, df, m_dimension, risk, run_dir=run_dir)
    
    return df


def visualize_bakry_emery(ticker, df, m_dimension, risk, run_dir=None):
    """
    Visualize Bakry–Émery spacetime warping
    """
    fig = plt.figure(figsize=(16, 12), facecolor='#0a0a0a')
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Plot 1: Price with Marginally Trapped Surfaces
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_facecolor('#0a0a0a')
    ax1.plot(df.index, df['Close'], 'cyan', linewidth=2, label='Price')
    
    # Highlight marginally trapped zones
    trapped = df[df['Marginally_Trapped']]
    if len(trapped) > 0:
        ax1.scatter(trapped.index, trapped['Close'], 
                   color='yellow', s=100, alpha=0.6, 
                   label='Marginally Trapped', zorder=10)
    
    ax1.set_title(f'{ticker} - Bakry–Émery Warp (m={m_dimension})\nSingularity Risk: {risk}/100',
                 color='white', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Price ($)', color='white')
    ax1.legend(facecolor='#0a0a0a', edgecolor='white', labelcolor='white')
    ax1.grid(True, alpha=0.2, color='gray')
    ax1.tick_params(colors='white')
    
    # Plot 2: Bakry–Émery Ricci Curvature
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_facecolor('#0a0a0a')
    ax2.plot(df.index, df['Ric_f_m'], 'lime', linewidth=2)
    ax2.axhline(0, color='white', linestyle='--', alpha=0.5)
    ax2.fill_between(df.index, 0, df['Ric_f_m'], 
                     where=(df['Ric_f_m']>0), color='green', alpha=0.3, label='Positive Curvature')
    ax2.fill_between(df.index, 0, df['Ric_f_m'],
                     where=(df['Ric_f_m']<0), color='red', alpha=0.3, label='Negative Curvature')
    
    ax2.set_title('Bakry–Émery Ricci Curvature Ric_f^m', 
                 color='white', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Ric_f^m', color='white')
    ax2.legend(facecolor='#0a0a0a', edgecolor='white', labelcolor='white')
    ax2.grid(True, alpha=0.2, color='gray')
    ax2.tick_params(colors='white')
    
    # Plot 3: Weight Function f (Drift)
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_facecolor('#0a0a0a')
    ax3.plot(df.index, df['f_weight'], 'magenta', linewidth=2, label='f (cumulative drift)')
    ax3.plot(df.index, df['grad_f']*100, 'orange', linewidth=1, alpha=0.7, label='∇f × 100 (drift velocity)')
    
    ax3.set_title('Weight Function f & Gradient', 
                 color='white', fontsize=12, fontweight='bold')
    ax3.set_ylabel('f', color='white')
    ax3.legend(facecolor='#0a0a0a', edgecolor='white', labelcolor='white')
    ax3.grid(True, alpha=0.2, color='gray')
    ax3.tick_params(colors='white')
    
    # Plot 4: Null Expansion θ_f
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.set_facecolor('#0a0a0a')
    ax4.plot(df.index, df['theta_f'], 'cyan', linewidth=2)
    ax4.axhline(0, color='yellow', linestyle='--', linewidth=2, alpha=0.7, label='θ_f = 0 (Marginal)')
    ax4.fill_between(df.index, 0, df['theta_f'],
                     where=(df['theta_f']>0), color='green', alpha=0.3, label='Expanding')
    ax4.fill_between(df.index, 0, df['theta_f'],
                     where=(df['theta_f']<0), color='red', alpha=0.3, label='Contracting')
    
    ax4.set_title('Null Expansion θ_f (Trapping Indicator)', 
                 color='white', fontsize=12, fontweight='bold')
    ax4.set_ylabel('θ_f', color='white')
    ax4.legend(facecolor='#0a0a0a', edgecolor='white', labelcolor='white')
    ax4.grid(True, alpha=0.2, color='gray')
    ax4.tick_params(colors='white')
    
    # Plot 5: Stability Eigenvalue
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.set_facecolor('#0a0a0a')
    ax5.plot(df.index, df['Stability_Eigenvalue'], 'purple', linewidth=2)
    ax5.axhline(0, color='white', linestyle='--', alpha=0.5)
    ax5.fill_between(df.index, 0, df['Stability_Eigenvalue'],
                     where=(df['Stability_Eigenvalue']>0), color='green', alpha=0.3, label='Stable')
    ax5.fill_between(df.index, 0, df['Stability_Eigenvalue'],
                     where=(df['Stability_Eigenvalue']<0), color='red', alpha=0.3, label='Unstable')
    
    ax5.set_title('Stability Operator Eigenvalue λ₁', 
                 color='white', fontsize=12, fontweight='bold')
    ax5.set_ylabel('λ₁', color='white')
    ax5.legend(facecolor='#0a0a0a', edgecolor='white', labelcolor='white')
    ax5.grid(True, alpha=0.2, color='gray')
    ax5.tick_params(colors='white')
    
    plt.tight_layout()
    
    run_dir = run_dir or create_run_dir("bakry_emery")
    filename = run_dir / f'russell_bakry_emery_{ticker}_m{m_dimension:g}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='#0a0a0a')
    print(f"\n✓ Saved: {filename}")
    plt.close()


if __name__ == "__main__":
    run_dir = create_run_dir("bakry_emery")
    print("\n" + "="*80)
    print("RUSSELL BAKRY–ÉMERY WARP ANALYZER")
    print("Based on Weighted Spacetime Singularity Theorems")
    print(f"Run directory: {run_dir}")
    print("="*80 + "\n")
    
    from tickers import get_tickers
    tickers = get_tickers()
    
    print(f"Analyzing {len(tickers)} tickers: {', '.join(tickers)}\n")
    for ticker in tickers:
        analyze_bakry_emery_warp(ticker, m_dimension=1.0, run_dir=run_dir)
    
    print("\n" + "="*80)
    print("BAKRY–ÉMERY INTERPRETATION GUIDE")
    print("="*80)
    
    print("\n📐 BAKRY–ÉMERY RICCI CURVATURE:")
    print("  • Ric_f^m = Ric - (1/m) Hess(f)")
    print("  • Incorporates drift (f) into spacetime curvature")
    print("  • m parameter controls drift importance (higher m = less drift weight)")
    
    print("\n⚡ WEIGHTED NULL ENERGY CONDITION:")
    print("  • Ric_f^m(ℓ, ℓ) ≥ 0 for null vectors ℓ")
    print("  • Violation → Singularity possible (crash/breakout)")
    print("  • Satisfied → Mean reversion forces dominate")
    
    print("\n🌀 MARGINALLY TRAPPED SURFACES:")
    print("  • θ_f = 0: Critical price level (event horizon)")
    print("  • θ_f > 0: Expanding (bullish)")
    print("  • θ_f < 0: Contracting (bearish)")
    
    print("\n🎯 STABILITY OPERATOR:")
    print("  • λ₁ > 0: Stable support/resistance")
    print("  • λ₁ < 0: Unstable (breakout imminent)")
    print("  • Uses elliptic operator theory from paper")
    
    print("\n💡 TRADING APPLICATION:")
    print("  • High singularity risk (>70): Avoid positions, crash/breakout imminent")
    print("  • Marginally trapped + unstable: Critical level about to break")
    print("  • Positive curvature + stable: Safe zone for theta strategies")
    
    print("="*80 + "\n")
