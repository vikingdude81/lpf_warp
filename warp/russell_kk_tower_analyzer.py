
"""
RUSSELL KALUZA-KLEIN TOWER ANALYZER
Based on "Constraining Extra Dimensions with Superradiant Instabilities" (Black Holes & Spin-2 Fields)

Maps the physics of warped graviton KK towers to multi-timeframe market microstructure:
- KK mass gaps → Timeframe resolution hierarchy
- Superradiant instability → Gamma squeeze amplification zones
- Black hole spin exclusion → Unsustainable price levels
- Warping parameter krc → Volatility compression factor
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from pathlib import Path
import yfinance as yf
from run_utils import create_run_dir

class KKTowerAnalyzer:
    """
    Kaluza-Klein tower analyzer for multi-timeframe instabilities
    Based on arXiv paper on black hole superradiance
    """
    
    def __init__(self, ticker, timeframes=['1d', '1h', '5m', '1m']):
        """
        ticker: Stock symbol
        timeframes: List of timeframe resolutions (KK modes)
        """
        self.ticker = ticker
        self.timeframes = timeframes
        self.data = {}
        
    def fetch_multiscale_data(self, period='1mo'):
        """
        Fetch data at multiple timeframes (KK tower levels)
        Each timeframe represents a KK mode with different 'mass'
        """
        for tf in self.timeframes:
            try:
                if tf == '1d':
                    df = yf.download(self.ticker, period='1y', interval=tf, progress=False)
                elif tf == '1h':
                    df = yf.download(self.ticker, period='1mo', interval=tf, progress=False)
                elif tf == '5m':
                    df = yf.download(self.ticker, period='5d', interval=tf, progress=False)
                elif tf == '1m':
                    df = yf.download(self.ticker, period='1d', interval=tf, progress=False)
                
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                
                self.data[tf] = df
            except:
                pass
    
    def calculate_kk_mass_gap(self, tf1, tf2):
        """
        Calculate KK mass gap between two timeframes
        
        Based on paper equation: m_n ~ n/R (R = extra dimension size)
        Market analogy: Mass gap ~ Information flow time difference
        """
        # Convert timeframe strings to minutes
        tf_minutes = {
            '1m': 1,
            '5m': 5,
            '1h': 60,
            '1d': 60 * 24
        }
        
        t1 = tf_minutes.get(tf1, 1)
        t2 = tf_minutes.get(tf2, 1)
        
        # Mass gap proportional to log of time ratio (like KK spectrum)
        mass_gap = np.log(max(t1, t2) / min(t1, t2))
        return mass_gap
    
    def calculate_warping_parameter(self, df, window=50):
        """
        Calculate krc (warping strength parameter)
        
        Based on paper: krc controls suppression of KK mode masses
        Market analogy: Volatility compression ratio
        
        krc > 28.5 → Strongly warped (high vol compression)
        krc < 10 → Weakly warped (normal vol regime)
        """
        # Calculate realized volatility
        returns = df['Close'].pct_change()
        realized_vol = returns.rolling(window).std() * np.sqrt(252)
        
        # Calculate implied vol proxy (ATR / Price)
        high_low_range = (df['High'] - df['Low']) / df['Close']
        implied_vol_proxy = high_low_range.rolling(window).mean() * np.sqrt(252)
        
        # Warping = Ratio of long-term vol to short-term vol
        long_vol = realized_vol.rolling(window*2).mean()
        short_vol = realized_vol.rolling(window//2).mean()
        
        # krc ~ suppression factor
        krc = (long_vol / short_vol).fillna(1.0)
        
        # Normalize to match paper's scale (krc ~ 10-30)
        krc = 10 + 20 * (krc - krc.min()) / (krc.max() - krc.min() + 1e-6)
        
        return krc
    
    def superradiant_instability_rate(self, black_hole_spin, boson_mass):
        """
        Calculate superradiant instability growth rate
        
        Based on paper Eq (2.3):
        Γ ~ α^(2ℓ+5) where α = M·μ (M=BH mass, μ=boson mass)
        
        Market translation:
        - BH spin → Momentum (price velocity)
        - Boson mass → Volatility frequency
        - Growth rate → How fast instability develops
        """
        # For spin-2 fields (ℓ=2), the dominant mode has special properties
        # Instability condition: 0 < ω < m·Ω (paper Eq 2.2)
        
        # Dimensionless coupling
        alpha = black_hole_spin * boson_mass
        
        # Growth rate for spin-2 dipole mode (strongest instability)
        # Simplified from paper's numerical results
        if 0.1 < alpha < 0.5:
            # Peak instability region
            gamma = 1e-4 * alpha**9  # ℓ=2 → exponent 2*2+5=9
        elif alpha < 0.1:
            # Below threshold
            gamma = 0
        else:
            # Above threshold (too massive to be unstable)
            gamma = 1e-4 * (0.5 / alpha)**2
        
        return gamma
    
    def detect_exclusion_zones(self, df, krc):
        """
        Detect price exclusion zones (paper Fig 6)
        
        Regions where KK tower superradiance forbids BH existence
        Market analogy: Price levels that trigger cascading instability
        """
        price = df['Close'].values
        returns = df['Close'].pct_change().values
        
        # Calculate "black hole spin" proxy (momentum)
        momentum = pd.Series(returns).rolling(20).mean().values
        momentum = np.abs(momentum)
        
        # Calculate "boson mass" proxy (volatility frequency)
        vol = pd.Series(returns).rolling(20).std().values
        
        exclusion_zones = []
        
        for i in range(len(price) - 1):
            if np.isnan(momentum[i]) or np.isnan(vol[i]):
                continue
            
            # Check superradiant condition
            spin_proxy = momentum[i] / (vol[i] + 1e-6)
            mass_proxy = vol[i]
            
            # Instability rate
            gamma = self.superradiant_instability_rate(spin_proxy, mass_proxy)
            
            # Strong warping (high krc) makes instability more likely
            gamma_warped = gamma * (krc.iloc[i] / 20.0)
            
            # Mark as exclusion zone if instability grows too fast
            if gamma_warped > 1e-5:
                exclusion_zones.append({
                    'Index': i,
                    'Price': price[i],
                    'Gamma': gamma_warped,
                    'Spin': spin_proxy,
                    'Mass': mass_proxy,
                    'krc': krc.iloc[i]
                })
        
        return pd.DataFrame(exclusion_zones)
    
    def kk_tower_collective_effect(self, exclusion_df):
        """
        Calculate collective instability from entire KK tower
        
        Based on paper Section 3.3:
        "The collective contribution of many modes does not significantly
        enhance the instability rate beyond individual contributions"
        
        But: Multiple modes can cover wider mass range → broader exclusions
        """
        if len(exclusion_df) == 0:
            return 0
        
        # Sum instability rates (paper Eq 3.7)
        total_gamma = exclusion_df['Gamma'].sum()
        
        # Dominant mode contribution (largest single gamma)
        dominant_gamma = exclusion_df['Gamma'].max()
        
        # Enhancement factor (typically small per paper)
        enhancement = total_gamma / (dominant_gamma + 1e-10)
        
        return {
            'Total_Gamma': total_gamma,
            'Dominant_Gamma': dominant_gamma,
            'Enhancement_Factor': enhancement,
            'Num_Modes': len(exclusion_df)
        }


def analyze_kk_tower_instabilities(ticker, run_dir=None):
    """
    Full analysis: Map black hole superradiance to market microstructure
    """
    print(f"\n{'='*80}")
    print(f"KK TOWER SUPERRADIANT INSTABILITY ANALYSIS - {ticker}")
    print(f"{'='*80}\n")
    
    analyzer = KKTowerAnalyzer(ticker)
    analyzer.fetch_multiscale_data()
    
    # Use daily data for main analysis
    if '1d' not in analyzer.data:
        print(f"❌ No data for {ticker}")
        return None
    
    df = analyzer.data['1d']
    
    # Calculate warping parameter
    krc = analyzer.calculate_warping_parameter(df)
    
    # Detect exclusion zones
    exclusion_df = analyzer.detect_exclusion_zones(df, krc)
    
    # Collective KK tower effect
    collective = analyzer.kk_tower_collective_effect(exclusion_df)
    
    # Current state
    current_krc = krc.iloc[-1]
    current_price = df['Close'].iloc[-1]
    
    print(f"Current State:")
    print(f"  Price: ${current_price:.2f}")
    print(f"  Warping Parameter (krc): {current_krc:.2f}")
    
    if current_krc > 28.5:
        print(f"  Regime: STRONGLY WARPED (High Vol Compression)")
    elif current_krc > 18:
        print(f"  Regime: MODERATELY WARPED")
    else:
        print(f"  Regime: WEAKLY WARPED (Normal Vol)")
    
    print(f"\nExclusion Zone Analysis:")
    print(f"  Active Exclusion Zones: {len(exclusion_df)}")
    
    if len(exclusion_df) > 0:
        print(f"  Strongest Instability (Γ): {collective['Dominant_Gamma']:.2e}")
        print(f"  Collective Enhancement: {collective['Enhancement_Factor']:.2f}x")
        print(f"  KK Tower Modes Contributing: {collective['Num_Modes']}")
        
        # Find nearest exclusion zone
        recent_exclusions = exclusion_df.tail(20)
        if len(recent_exclusions) > 0:
            nearest = recent_exclusions.iloc[-1]
            print(f"\n  ⚠️ NEAREST EXCLUSION ZONE:")
            print(f"     Price Level: ${nearest['Price']:.2f}")
            print(f"     Instability Rate: {nearest['Gamma']:.2e}")
            print(f"     Action: Price cannot sustain this level")
    
    # Visualize
    fig = plt.figure(figsize=(16, 12), facecolor='#0a0a0a')
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Plot 1: Price with Exclusion Zones
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_facecolor('#0a0a0a')
    ax1.plot(df.index, df['Close'], 'cyan', linewidth=2, label='Price')
    
    if len(exclusion_df) > 0:
        ax1.scatter(df.index[exclusion_df['Index']], 
                   exclusion_df['Price'],
                   c=exclusion_df['Gamma'], 
                   cmap='hot', s=100, alpha=0.6, 
                   edgecolors='yellow', linewidths=2,
                   label='Superradiant Exclusion Zones')
        cbar = plt.colorbar(ax1.collections[0], ax=ax1)
        cbar.set_label('Instability Rate Γ', color='white')
        cbar.ax.yaxis.set_tick_params(color='white')
        plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    ax1.set_title(f'{ticker} - Black Hole Superradiant Exclusion Zones\n(Warped KK Tower Instabilities)',
                 color='white', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Price ($)', color='white')
    ax1.legend(facecolor='#0a0a0a', edgecolor='white', labelcolor='white')
    ax1.grid(True, alpha=0.2, color='gray')
    ax1.tick_params(colors='white')
    
    # Plot 2: Warping Parameter (krc)
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_facecolor('#0a0a0a')
    ax2.plot(df.index, krc, 'lime', linewidth=2)
    ax2.axhline(28.5, color='red', linestyle='--', linewidth=2, 
               label='Strong Warping Threshold', alpha=0.7)
    ax2.axhline(18.8, color='yellow', linestyle='--', linewidth=2,
               label='Moderate Warping', alpha=0.7)
    ax2.fill_between(df.index, 28.5, 50, color='red', alpha=0.1)
    ax2.set_title('Warping Parameter krc\n(Vol Compression Ratio)', 
                 color='white', fontsize=12, fontweight='bold')
    ax2.set_ylabel('krc', color='white')
    ax2.legend(facecolor='#0a0a0a', edgecolor='white', labelcolor='white', fontsize=9)
    ax2.grid(True, alpha=0.2, color='gray')
    ax2.tick_params(colors='white')
    
    # Plot 3: Instability Growth Rates
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_facecolor('#0a0a0a')
    
    if len(exclusion_df) > 0:
        ax3.scatter(exclusion_df['Index'], 
                   np.log10(exclusion_df['Gamma'] + 1e-10),
                   c=exclusion_df['krc'], cmap='plasma', s=50, alpha=0.8)
        cbar = plt.colorbar(ax3.collections[0], ax=ax3)
        cbar.set_label('krc', color='white')
        cbar.ax.yaxis.set_tick_params(color='white')
        plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    ax3.set_title('Superradiant Instability Growth Rate\nlog₁₀(Γ)', 
                 color='white', fontsize=12, fontweight='bold')
    ax3.set_ylabel('log₁₀(Γ)', color='white')
    ax3.grid(True, alpha=0.2, color='gray')
    ax3.tick_params(colors='white')
    
    # Plot 4: KK Mass Spectrum (Multi-timeframe)
    ax4 = fig.add_subplot(gs[2, :])
    ax4.set_facecolor('#0a0a0a')
    
    # Show KK tower structure across timeframes
    tf_list = list(analyzer.data.keys())
    if len(tf_list) > 1:
        mass_gaps = []
        for i in range(len(tf_list) - 1):
            gap = analyzer.calculate_kk_mass_gap(tf_list[i], tf_list[i+1])
            mass_gaps.append(gap)
        
        ax4.bar(range(len(mass_gaps)), mass_gaps, color='magenta', alpha=0.7,
               edgecolor='cyan', linewidth=2)
        ax4.set_xticks(range(len(mass_gaps)))
        ax4.set_xticklabels([f"{tf_list[i]} → {tf_list[i+1]}" 
                            for i in range(len(tf_list)-1)], 
                           rotation=45, ha='right', color='white')
    
    ax4.set_title('KK Tower Mass Gaps (Multi-Timeframe Hierarchy)',
                 color='white', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Mass Gap (log scale)', color='white')
    ax4.grid(True, alpha=0.2, color='gray', axis='y')
    ax4.tick_params(colors='white')
    
    plt.suptitle(f'{ticker} - KALUZA-KLEIN TOWER ANALYSIS\nkrc = {current_krc:.2f}',
                fontsize=16, fontweight='bold', color='white', y=0.98)
    
    plt.tight_layout()
    
    run_dir = run_dir or create_run_dir("kk_tower")
    filename = run_dir / f'russell_kk_tower_{ticker}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='#0a0a0a')
    print(f"\n✓ Saved: {filename}")
    
    plt.close()
    
    return {
        'Ticker': ticker,
        'Current_krc': current_krc,
        'Exclusion_Zones': len(exclusion_df),
        'Max_Gamma': collective['Dominant_Gamma'] if len(exclusion_df) > 0 else 0,
        'KK_Enhancement': collective['Enhancement_Factor'] if len(exclusion_df) > 0 else 0
    }


if __name__ == "__main__":
    run_dir = create_run_dir("kk_tower")
    print("\n" + "="*80)
    print("RUSSELL KALUZA-KLEIN TOWER ANALYZER")
    print("Based on Black Hole Superradiance Paper (Extra Dimensions)")
    print(f"Run directory: {run_dir}")
    print("="*80 + "\n")
    
    from tickers import get_tickers
    tickers = get_tickers()
    print(f"Analyzing {len(tickers)} tickers: {', '.join(tickers)}\n")
    
    results = []
    for ticker in tickers:
        try:
            result = analyze_kk_tower_instabilities(ticker, run_dir=run_dir)
            if result:
                results.append(result)
        except Exception as e:
            print(f"Error analyzing {ticker}: {e}")
    
    # Summary
    if results:
        df_results = pd.DataFrame(results)
        print("\n" + "="*80)
        print("KK TOWER SUMMARY")
        print("="*80)
        print(df_results.to_string(index=False))
        
        results_file = run_dir / 'russell_kk_tower_results.csv'
        df_results.to_csv(results_file, index=False)
        print(f"✓ Saved results to: {results_file}")
    
    print("\n" + "="*80)
    print("PHYSICS INTERPRETATION GUIDE")
    print("="*80)
    
    print("\n🌀 KALUZA-KLEIN TOWER:")
    print("  • Extra dimensions → Multiple timeframe resolutions")
    print("  • KK mass gaps → Information flow time differences")
    print("  • Higher KK modes → Finer timeframe granularity")
    
    print("\n⚫ BLACK HOLE SUPERRADIANCE:")
    print("  • Rotating BH → High-momentum price moves")
    print("  • Spin-2 field → Volatility oscillations")
    print("  • Superradiant instability → Cascading gamma squeeze")
    
    print("\n📏 WARPING PARAMETER (krc):")
    print("  • krc > 28.5: STRONGLY WARPED (high vol compression)")
    print("  •             → Suppressed KK masses → Wider exclusions")
    print("  • krc < 18.8: WEAKLY WARPED (normal regime)")
    
    print("\n⚠️ EXCLUSION ZONES:")
    print("  • Price levels forbidden by superradiant instability")
    print("  • Cannot sustain → Rapid breakdown expected")
    print("  • Strongest for spin-2 dipole mode (paper Eq 2.7)")
    
    print("\n🎯 TRADING STRATEGY:")
    print("  • AVOID holding through exclusion zones")
    print("  • High krc + high Γ → Imminent collapse")
    print("  • KK tower enhancement → Multiple modes amplify risk")
    
    print("="*80 + "\n")
