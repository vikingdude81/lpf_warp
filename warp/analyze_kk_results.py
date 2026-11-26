
"""
KK TOWER RESULTS ANALYZER
Analyzes the Kaluza-Klein tower superradiance results
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
from run_utils import create_run_dir, latest_run_dir

def resolve_results_path(run_path=None, latest=False):
    """Resolve an explicit KK run, the newest run, or a legacy root file."""
    if run_path:
        candidate = Path(run_path)
        return candidate / 'russell_kk_tower_results.csv' if candidate.is_dir() else candidate

    latest_dir = latest_run_dir("kk_tower")
    if latest_dir is not None:
        latest_results = latest_dir / 'russell_kk_tower_results.csv'
        if latest_results.exists() or latest:
            return latest_results

    return Path('outputs/kk_tower/russell_kk_tower_results.csv')


def analyze_kk_results(run_path=None, latest=False):
    """Comprehensive analysis of KK Tower results"""
    results_path = resolve_results_path(run_path=run_path, latest=latest)
    
    if results_path is None or not results_path.exists():
        print("❌ No KK Tower results found. Run the analyzer first:")
        print("   python russell_kk_tower_analyzer.py")
        print("   Then use: python analyze_kk_results.py --latest")
        return
    
    df = pd.read_csv(results_path)
    print(f"Source results: {results_path}")
    
    print("\n" + "="*80)
    print("KK TOWER SUPERRADIANCE ANALYSIS SUMMARY")
    print("="*80 + "\n")
    
    # Current market state
    print("📊 CURRENT MARKET STATE:\n")
    print(df.to_string(index=False))
    
    print("\n" + "="*80)
    print("REGIME CLASSIFICATION")
    print("="*80 + "\n")
    
    # Classify warping regimes
    df['Regime'] = df['Current_krc'].apply(lambda x: 
        'STRONGLY WARPED' if x > 28.5 else 
        'MODERATELY WARPED' if x > 18.8 else 
        'WEAKLY WARPED'
    )
    
    regime_counts = df['Regime'].value_counts()
    print("Warping Parameter (krc) Distribution:")
    for regime, count in regime_counts.items():
        pct = count / len(df) * 100
        print(f"  • {regime}: {count} tickers ({pct:.1f}%)")
    
    # Statistics
    print("\n" + "="*80)
    print("STATISTICAL ANALYSIS")
    print("="*80 + "\n")
    
    print(f"Average krc: {df['Current_krc'].mean():.2f}")
    print(f"Median krc: {df['Current_krc'].median():.2f}")
    print(f"Min krc: {df['Current_krc'].min():.2f} ({df.loc[df['Current_krc'].idxmin(), 'Ticker']})")
    print(f"Max krc: {df['Current_krc'].max():.2f} ({df.loc[df['Current_krc'].idxmax(), 'Ticker']})")
    
    print(f"\nTotal Exclusion Zones: {df['Exclusion_Zones'].sum()}")
    print(f"Tickers with Active Exclusions: {(df['Exclusion_Zones'] > 0).sum()}")
    
    if df['Max_Gamma'].max() > 0:
        print(f"\nHighest Instability Rate (Γ): {df['Max_Gamma'].max():.2e}")
        print(f"  Ticker: {df.loc[df['Max_Gamma'].idxmax(), 'Ticker']}")
    
    # Physics interpretation
    print("\n" + "="*80)
    print("PHYSICS INTERPRETATION")
    print("="*80 + "\n")
    
    print("🌀 WARPING PARAMETER (krc):")
    print("  The warping parameter measures volatility compression.")
    print(f"  • Current market is predominantly: {regime_counts.index[0]}")
    print(f"  • Average krc = {df['Current_krc'].mean():.2f}")
    
    if df['Current_krc'].mean() < 18.8:
        print("\n  ✓ INTERPRETATION: Normal volatility regime")
        print("    → KK modes have standard mass gaps")
        print("    → Price information flows at normal speeds")
        print("    → Low risk of superradiant instabilities")
    elif df['Current_krc'].mean() < 28.5:
        print("\n  ⚠️ INTERPRETATION: Moderate volatility compression")
        print("    → KK masses slightly suppressed")
        print("    → Watch for emerging instabilities")
    else:
        print("\n  🚨 INTERPRETATION: High volatility compression")
        print("    → Strongly warped extra dimensions")
        print("    → KK tower modes suppressed → wider exclusion zones")
        print("    → HIGH RISK: Cascading gamma squeeze likely")
    
    print("\n⚫ BLACK HOLE SUPERRADIANCE:")
    if df['Exclusion_Zones'].sum() == 0:
        print("  ✓ No active exclusion zones detected")
        print("  → Price can sustain current levels")
        print("  → No superradiant instabilities imminent")
    else:
        print(f"  ⚠️ {df['Exclusion_Zones'].sum()} total exclusion zones detected")
        print("  → Some price levels cannot be sustained")
        print("  → Superradiant instability conditions met")
        
        active_tickers = df[df['Exclusion_Zones'] > 0]['Ticker'].tolist()
        print(f"  → Active in: {', '.join(active_tickers)}")
    
    # Trading implications
    print("\n" + "="*80)
    print("TRADING IMPLICATIONS")
    print("="*80 + "\n")
    
    print("🎯 POSITION MANAGEMENT:")
    
    # High risk tickers
    high_krc = df[df['Current_krc'] > 25]
    if len(high_krc) > 0:
        print(f"\n⚠️ HIGH WARPING RISK ({len(high_krc)} tickers):")
        print(f"   {', '.join(high_krc['Ticker'].tolist())}")
        print("   → Reduce position sizes")
        print("   → Wider stop losses (compressed vol can expand rapidly)")
        print("   → Consider hedging with options")
    
    # Exclusion zone warnings
    exclusions = df[df['Exclusion_Zones'] > 0]
    if len(exclusions) > 0:
        print(f"\n🚨 SUPERRADIANT EXCLUSION ZONES ({len(exclusions)} tickers):")
        for _, row in exclusions.iterrows():
            print(f"   {row['Ticker']}: {row['Exclusion_Zones']} zones, Γ = {row['Max_Gamma']:.2e}")
        print("   → AVOID selling calls (price may break out)")
        print("   → Price cannot sustain these levels")
        print("   → Expect rapid moves through thin liquidity")
    
    # Safe tickers
    safe = df[(df['Current_krc'] < 15) & (df['Exclusion_Zones'] == 0)]
    if len(safe) > 0:
        print(f"\n✓ LOW RISK REGIME ({len(safe)} tickers):")
        print(f"   {', '.join(safe['Ticker'].tolist())}")
        print("   → Normal volatility environment")
        print("   → Standard position sizing OK")
        print("   → Safe for theta strategies")
    
    # Visualization
    analysis_dir = create_analysis_visualizations(df)
    
    print("\n" + "="*80)
    print("MULTI-TIMEFRAME HIERARCHY")
    print("="*80 + "\n")
    
    print("📏 KK TOWER STRUCTURE:")
    print("  The KK tower represents multiple timeframe resolutions:")
    print("  • 1d (Daily) = Fundamental KK mode (n=0)")
    print("  • 1h (Hourly) = First excited mode (n=1)")
    print("  • 5m (5-min) = Second excited mode (n=2)")
    print("  • 1m (1-min) = Third excited mode (n=3)")
    print("\n  Mass gap = Information flow time difference")
    print("  → Larger gaps = Slower information propagation")
    print("  → Smaller gaps = Faster multi-timeframe coupling")
    
    print("\n✓ Analysis complete!")
    print(f"✓ Visualizations saved to: {analysis_dir}")

def create_analysis_visualizations(df):
    """Create comprehensive visualization of KK results"""
    output_dir = create_run_dir("kk_tower/analysis")
    
    fig = plt.figure(figsize=(16, 10), facecolor='#0a0a0a')
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    # Plot 1: Warping parameter distribution
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor('#0a0a0a')
    
    bars = ax1.barh(df['Ticker'], df['Current_krc'], 
                     color=['red' if x > 28.5 else 'yellow' if x > 18.8 else 'lime' 
                            for x in df['Current_krc']],
                     alpha=0.7, edgecolor='white', linewidth=2)
    
    ax1.axvline(28.5, color='red', linestyle='--', linewidth=2, 
                label='Strong Warping', alpha=0.7)
    ax1.axvline(18.8, color='yellow', linestyle='--', linewidth=2,
                label='Moderate Warping', alpha=0.7)
    
    ax1.set_title('Warping Parameter (krc) by Ticker\nVolatility Compression Ratio',
                  color='white', fontsize=12, fontweight='bold')
    ax1.set_xlabel('krc', color='white')
    ax1.legend(facecolor='#0a0a0a', edgecolor='white', labelcolor='white')
    ax1.grid(True, alpha=0.2, color='gray', axis='x')
    ax1.tick_params(colors='white')
    
    # Plot 2: Exclusion zones
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor('#0a0a0a')
    
    if df['Exclusion_Zones'].sum() > 0:
        exclusions = df[df['Exclusion_Zones'] > 0]
        bars = ax2.barh(exclusions['Ticker'], exclusions['Exclusion_Zones'],
                        color='red', alpha=0.7, edgecolor='yellow', linewidth=2)
        
        ax2.set_title('Active Superradiant Exclusion Zones\n(Price Levels That Cannot Sustain)',
                      color='white', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Number of Exclusion Zones', color='white')
    else:
        ax2.text(0.5, 0.5, 'No Active Exclusion Zones\n✓ All Price Levels Stable',
                 transform=ax2.transAxes, ha='center', va='center',
                 color='lime', fontsize=14, fontweight='bold')
        ax2.set_title('Superradiant Exclusion Zones',
                      color='white', fontsize=12, fontweight='bold')
    
    ax2.grid(True, alpha=0.2, color='gray', axis='x')
    ax2.tick_params(colors='white')
    
    # Plot 3: Regime classification
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor('#0a0a0a')
    
    df['Regime'] = df['Current_krc'].apply(lambda x: 
        'Strongly\nWarped' if x > 28.5 else 
        'Moderately\nWarped' if x > 18.8 else 
        'Weakly\nWarped'
    )
    
    regime_counts = df['Regime'].value_counts()
    colors = ['red' if 'Strongly' in r else 'yellow' if 'Moderately' in r else 'lime' 
              for r in regime_counts.index]
    
    ax3.pie(regime_counts.values, labels=regime_counts.index, autopct='%1.1f%%',
            colors=colors, textprops={'color': 'white', 'fontweight': 'bold'},
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
    
    ax3.set_title('Volatility Regime Distribution\n(Based on Warping Parameter)',
                  color='white', fontsize=12, fontweight='bold')
    
    # Plot 4: Risk matrix
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor('#0a0a0a')
    
    # Create risk score
    df['Risk_Score'] = (
        (df['Current_krc'] / 30 * 50) +  # Warping contributes 50%
        (df['Exclusion_Zones'] / df['Exclusion_Zones'].max() * 50 if df['Exclusion_Zones'].max() > 0 else 0)
    )
    
    scatter = ax4.scatter(df['Current_krc'], df['Exclusion_Zones'],
                         s=200, c=df['Risk_Score'], cmap='hot',
                         alpha=0.7, edgecolors='white', linewidths=2)
    
    for _, row in df.iterrows():
        ax4.annotate(row['Ticker'], 
                    (row['Current_krc'], row['Exclusion_Zones']),
                    xytext=(5, 5), textcoords='offset points',
                    color='white', fontsize=8, fontweight='bold')
    
    ax4.axvline(28.5, color='red', linestyle='--', alpha=0.5, linewidth=1)
    ax4.axvline(18.8, color='yellow', linestyle='--', alpha=0.5, linewidth=1)
    
    ax4.set_title('Risk Matrix: Warping vs Exclusion Zones',
                  color='white', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Warping Parameter (krc)', color='white')
    ax4.set_ylabel('Number of Exclusion Zones', color='white')
    
    cbar = plt.colorbar(scatter, ax=ax4)
    cbar.set_label('Risk Score', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')
    
    ax4.grid(True, alpha=0.2, color='gray')
    ax4.tick_params(colors='white')
    
    plt.suptitle('KALUZA-KLEIN TOWER ANALYSIS SUMMARY',
                 fontsize=16, fontweight='bold', color='white', y=0.98)
    
    filename = output_dir / 'kk_tower_analysis_summary.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='#0a0a0a')
    print(f"\n✓ Saved summary: {filename}")
    
    plt.close()
    return output_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze a KK Tower producer run or the legacy root results file."
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--run",
        dest="run_path",
        help="Producer run directory or CSV file to analyze.",
    )
    selection.add_argument(
        "--latest",
        action="store_true",
        help="Analyze the newest outputs/kk_tower/run_* producer run.",
    )
    args = parser.parse_args()
    analyze_kk_results(run_path=args.run_path, latest=args.latest)
