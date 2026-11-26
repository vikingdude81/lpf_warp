import yfinance as yf
import pandas as pd
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt
from pathlib import Path
from run_utils import create_run_dir

def calculate_hermite_delta(S, K, T, r, sigma, skew_val, kurt_val, option_type='call'):
    """
    Calculates Delta using Gram-Charlier expansion (Hermite Polynomials).
    Adjusts Black-Scholes for 'Alien Physics' (Skew/Kurtosis).
    """
    if sigma <= 0 or T <= 0:
        return 0

    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    phi_d1 = norm.pdf(d1)
    Phi_d1 = norm.cdf(d1)

    # Hermite Adjustments
    skew_adj = (skew_val / 6) * (2 * sigma * np.sqrt(T) - d1)
    excess_kurt = kurt_val - 3
    kurt_adj = (excess_kurt / 24) * (1 - d1**2 + 3 * d1 * sigma * np.sqrt(T))

    if option_type == 'call':
        delta = Phi_d1 + phi_d1 * (skew_adj + kurt_adj)
    else:
        delta = (Phi_d1 - 1) + phi_d1 * (skew_adj + kurt_adj)

    return max(min(delta, 1.0), -1.0)

def calculate_fpt_probability(S, Target, mu, sigma, T_days):
    """
    Calculates First Passage Time Probability:
    The chance of hitting 'Target' within 'T_days'.
    """
    if T_days <= 0:
        return 0.0
    if Target <= S:
        return 1.0

    T = T_days / 252.0
    nu = mu - 0.5 * sigma**2

    term1 = np.log(Target/S) - nu*T
    term2 = np.log(Target/S) + nu*T
    denom = sigma * np.sqrt(T)

    p1 = 1 - norm.cdf(term1 / denom)
    p2 = np.exp(2 * nu * np.log(Target/S) / sigma**2) * norm.cdf(-term2 / denom)

    return p1 + p2

def estimate_half_life(zone_score, volatility):
    """
    Estimates the 'Decay Half-Life' of the trend based on Nuclear Stability Island theory.
    Returns estimated days until trend breaks.

    Key Insight from arXiv:2511.02999:
    "Heavy elements" (Zone 4) exhibit SLOWER decay rates than standard models predict.
    This creates an "Island of Stability" at extreme zones.
    """
    abs_score = abs(zone_score)

    # The "Island of Stability" Logic
    if abs_score > 3.5:
        # Heavy Element (Zone 4): Decay is SUPPRESSED
        # It defies gravity. Half-life extends.
        # Higher volatility actually stabilizes the spin (Gyroscopic effect)
        return 14.0 * (1 + volatility)

    elif abs_score > 2.0:
        # Unstable Isotope (Zone 2): Standard Mean Reversion
        # Decay is fast
        return 3.0 / (volatility + 0.1)

    else:
        # Stable/Inert (Zone 0): Random Walk
        return 5.0

def fetch_market_data(tickers, period='1y'):
    """Fetch real market data from Yahoo Finance"""
    print(f"Fetching data for {len(tickers)} tickers...")
    data_dict = {}

    for ticker in tickers:
        try:
            df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
            if not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                data_dict[ticker] = df[['Close']].copy()
                print(f"✓ {ticker}: {len(df)} days")
            else:
                print(f"✗ No data for {ticker}")
        except Exception as e:
            print(f"✗ Error downloading {ticker}: {e}")

    return data_dict

def run_nuclear_engine(data_dict, window=50):
    """
    The Nuclear Engine: Combines Russell Zones + Hermite Physics + Beta Decay
    """
    results = []
    r_rate = 0.045

    for ticker, df in data_dict.items():
        if len(df) < window:
            continue

        df = df.copy()

        # A. Basic Physics
        df['Returns'] = df['Close'].pct_change()
        df['Inertia'] = df['Close'].rolling(window).mean()
        df['Pressure'] = df['Close'].rolling(window).std()

        # B. Wave Shape (Hermite Inputs)
        rolling_returns = df['Returns'].rolling(window)
        curr_skew = rolling_returns.skew().iloc[-1]
        curr_kurt = rolling_returns.kurt().iloc[-1]
        if np.isnan(curr_skew):
            curr_skew = 0
        if np.isnan(curr_kurt):
            curr_kurt = 0

        # C. Current State
        latest = df.iloc[-1]
        price = latest['Close']
        inertia = latest['Inertia']
        pressure = latest['Pressure']

        if pd.isna(pressure) or pressure == 0:
            continue

        # Zone Calculation
        zone_score = (price - inertia) / pressure

        # Volatility & Drift
        sigma = df['Returns'].tail(window).std() * np.sqrt(252)
        mu = df['Returns'].tail(window).mean() * 252

        if pd.isna(sigma) or sigma <= 0:
            continue

        # D. Targets
        zone_2_target = inertia + (2.0 * pressure)
        zone_3_5_target = inertia + (3.5 * pressure)
        zone_4_target = inertia + (4.0 * pressure)

        # E. Advanced Metrics

        # 1. Hermite Delta at Zone 4
        T_expiry = 30/365.0
        hermite_delta = calculate_hermite_delta(
            price, zone_4_target, T_expiry, r_rate, sigma, 
            curr_skew, curr_kurt + 3
        )

        # 2. Probability of Hitting Zone 4 in 60 Days
        prob_z4_60d = calculate_fpt_probability(price, zone_4_target, mu, sigma, 60)

        # 3. Nuclear Half-Life (The Key Innovation)
        half_life = estimate_half_life(zone_score, sigma)

        # F. Status Logic (The "Beta Decay" Signal)
        status = "INERT"
        action = "WAIT"
        risk_level = "LOW"

        if zone_score > 3.5:
            if half_life > 10:
                status = "⚛️ STABLE ISOTOPE"
                action = "HOLD (Ride the Bubble)"
                risk_level = "MEDIUM"
            else:
                status = "☢️ RADIOACTIVE DECAY"
                action = "SELL NOW / SHORT"
                risk_level = "HIGH"

        elif zone_score > 2.0:
            if prob_z4_60d > 0.40:
                status = "🚀 CENTRIFUGAL LAUNCH"
                action = "TARGET ZONE 3.5"
                risk_level = "MEDIUM"
            else:
                status = "⚠️ OVER-EXTENDED"
                action = "TAKE PROFIT (Zone 2)"
                risk_level = "MEDIUM"

        elif zone_score < -3.5:
            status = "💎 COMPRESSION ZONE"
            action = "BUY (Max Expansion)"
            risk_level = "LOW"

        results.append({
            'Ticker': ticker,
            'Price': round(price, 2),
            'Zone_Score': round(zone_score, 2),
            'Target_Z2': round(zone_2_target, 2),
            'Target_Z3.5': round(zone_3_5_target, 2),
            'Target_Z4': round(zone_4_target, 2),
            'Skew': round(curr_skew, 2),
            'Kurt': round(curr_kurt, 2),
            'Half_Life_Days': round(half_life, 1),
            'Prob_Z4_60d_%': round(prob_z4_60d * 100, 1),
            'Hermite_Delta': round(hermite_delta, 3),
            'Vol_%': round(sigma * 100, 1),
            'Status': status,
            'Action': action,
            'Risk': risk_level
        })

    return pd.DataFrame(results).sort_values('Zone_Score', ascending=False)

def visualize_zone_trend_chart(ticker, df, result, window=50, run_dir=None):
    """
    Create the 'Island of Stability' chart showing Price and Half-Life overlay
    This matches the Nuclear Beta-Decay paper visualization
    """
    df = df.copy()
    df['Returns'] = df['Close'].pct_change()
    df['Inertia'] = df['Close'].rolling(window).mean()
    df['Pressure'] = df['Close'].rolling(window).std()
    df['Zone_Score'] = (df['Close'] - df['Inertia']) / df['Pressure']

    # Calculate rolling half-life
    sigma_rolling = df['Returns'].rolling(window).std() * np.sqrt(252)
    df['Half_Life'] = df.apply(
        lambda row: estimate_half_life(row['Zone_Score'], sigma_rolling.loc[row.name]) 
        if not pd.isna(sigma_rolling.loc[row.name]) else np.nan, 
        axis=1
    )

    # Create time axis in days
    df['Days'] = np.arange(len(df))

    # Create figure with black background
    fig, ax1 = plt.subplots(figsize=(16, 8), facecolor='black')
    ax1.set_facecolor('black')

    # Plot Price (left Y-axis) - Blue Line
    ax1.plot(df['Days'], df['Close'], color='#00BFFF', linewidth=2.5, label='Price (Zone 4 Formation)')
    ax1.set_xlabel('Time (Days)', fontsize=14, color='white')
    ax1.set_ylabel('Price (Zone 4 Formation)', fontsize=14, color='#00BFFF')
    ax1.tick_params(axis='y', labelcolor='#00BFFF', colors='white')
    ax1.tick_params(axis='x', colors='white')
    ax1.spines['left'].set_color('#00BFFF')
    ax1.spines['bottom'].set_color('white')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Create secondary Y-axis for Half-Life - Orange Line
    ax2 = ax1.twinx()
    ax2.plot(df['Days'], df['Half_Life'], color='#FF8C00', linewidth=2.5, 
             linestyle='--', label='Predicted Trend Half-Life (Days)')
    ax2.set_ylabel('Predicted Trend Half-Life (Days)', fontsize=14, color='#FF8C00')
    ax2.tick_params(axis='y', labelcolor='#FF8C00', colors='white')
    ax2.spines['right'].set_color('#FF8C00')
    ax2.spines['top'].set_visible(False)
    ax2.spines['left'].set_visible(False)

    # Highlight Zone 4 regions with vertical orange bars
    zone_4_mask = df['Zone_Score'] > 3.5
    zone_4_transitions = zone_4_mask.astype(int).diff()

    # Find entries and exits
    entries = df[zone_4_transitions == 1]['Days'].values
    exits = df[zone_4_transitions == -1]['Days'].values

    # Handle edge cases
    if zone_4_mask.iloc[0]:
        entries = np.insert(entries, 0, df['Days'].iloc[0])
    if zone_4_mask.iloc[-1]:
        exits = np.append(exits, df['Days'].iloc[-1])

    # Draw vertical orange bars at Zone 4 entries/exits
    y_max_price = df['Close'].max() * 1.1
    y_min_price = df['Close'].min() * 0.9

    for entry, exit in zip(entries, exits):
        ax1.axvspan(entry, exit, alpha=0.15, color='#FF8C00', zorder=0)
        ax1.axvline(entry, color='#FF8C00', linestyle='-.', linewidth=2.5, alpha=0.8)
        if exit != df['Days'].iloc[-1]:
            ax1.axvline(exit, color='#FF8C00', linestyle='-.', linewidth=2.5, alpha=0.8)

    # Add horizontal line at Half-Life = 10 days (stability threshold)
    ax2.axhline(10, color='red', linestyle='--', linewidth=1.5, alpha=0.5, 
               label='Stability Threshold (10d)')

    # Add title
    title = f'Applying Nuclear Beta-Decay Logic to Market Trends\n(Insight: Extreme Zones = Longer Half-Life)\n{ticker}'
    ax1.set_title(title, fontsize=16, fontweight='bold', color='white', pad=20)

    # Grid
    ax1.grid(True, alpha=0.2, color='gray')

    # Legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', 
              facecolor='black', edgecolor='white', fontsize=10, labelcolor='white')

    plt.tight_layout()
    run_dir = run_dir or create_run_dir("nuclear_engine")
    filename = run_dir / f'russell_zone_trend_{ticker}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='black')
    plt.close()
    print(f"✓")

def visualize_nuclear_analysis(ticker, df, result, window=50, run_dir=None):
    """
    Visualize the Nuclear Engine output with Half-Life analysis
    """
    df = df.copy()
    df['Returns'] = df['Close'].pct_change()
    df['Inertia'] = df['Close'].rolling(window).mean()
    df['Pressure'] = df['Close'].rolling(window).std()
    df['Zone_Score'] = (df['Close'] - df['Inertia']) / df['Pressure']
    df['Zone_2'] = df['Inertia'] + 2 * df['Pressure']
    df['Zone_3.5'] = df['Inertia'] + 3.5 * df['Pressure']
    df['Zone_4'] = df['Inertia'] + 4 * df['Pressure']

    # Calculate rolling half-life
    sigma_rolling = df['Returns'].rolling(window).std() * np.sqrt(252)
    df['Half_Life'] = df.apply(
        lambda row: estimate_half_life(row['Zone_Score'], sigma_rolling.loc[row.name]) 
        if not pd.isna(sigma_rolling.loc[row.name]) else np.nan, 
        axis=1
    )

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

    # Plot 1: Price with Zones
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(df.index, df['Close'], color='black', linewidth=2, label='Price', zorder=5)
    ax1.plot(df.index, df['Inertia'], color='blue', linestyle='--', alpha=0.7, label='Inertia (Zone 0)')
    ax1.plot(df.index, df['Zone_2'], color='green', linestyle='--', alpha=0.6, label='Zone 2')
    ax1.plot(df.index, df['Zone_3.5'], color='orange', linestyle='--', alpha=0.7, label='Zone 3.5')
    ax1.plot(df.index, df['Zone_4'], color='red', linestyle='--', alpha=0.7, label='Zone 4')

    # Mark current position
    current_price = result['Price']
    ax1.scatter([df.index[-1]], [current_price], color='cyan', s=200, marker='o',
               edgecolors='black', linewidths=2, zorder=10)

    ax1.set_title(f'{ticker} - Nuclear Engine Analysis\n{result["Status"]} | {result["Action"]}',
                 fontsize=14, fontweight='bold')
    ax1.set_ylabel('Price ($)', fontsize=12)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)

    # Plot 2: Zone Score History
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(df.index, df['Zone_Score'], color='purple', linewidth=2)
    ax2.axhline(3.5, color='red', linestyle='--', alpha=0.7, label='Zone 4 Threshold')
    ax2.axhline(2.0, color='orange', linestyle='--', alpha=0.7, label='Zone 2 Threshold')
    ax2.axhline(0, color='blue', linestyle='-', alpha=0.5)
    ax2.axhline(-3.5, color='green', linestyle='--', alpha=0.7, label='Compression Zone')

    ax2.scatter([df.index[-1]], [result['Zone_Score']], color='cyan', s=100, 
               edgecolors='black', linewidths=2, zorder=10)

    ax2.set_title('Zone Score Evolution', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Zone Score', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Half-Life (The Innovation!)
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(df.index, df['Half_Life'], color='darkred', linewidth=2, label='Trend Half-Life')
    ax3.axhline(10, color='orange', linestyle='--', alpha=0.7, label='Stability Threshold (10d)')

    ax3.scatter([df.index[-1]], [result['Half_Life_Days']], color='cyan', s=100,
               edgecolors='black', linewidths=2, zorder=10)

    ax3.set_title('Beta Decay Half-Life Analysis', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Half-Life (Days)', fontsize=12)
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Plot 4: Summary Stats
    ax4 = fig.add_subplot(gs[2, :])

    summary_text = f"NUCLEAR ENGINE ANALYSIS - {ticker}\n\n"
    summary_text += f"Current State:\n"
    summary_text += f"  Price: ${result['Price']:.2f}\n"
    summary_text += f"  Zone Score: {result['Zone_Score']:.2f}\n"
    summary_text += f"  Volatility: {result['Vol_%']:.1f}%\n\n"

    summary_text += f"Targets:\n"
    summary_text += f"  Zone 2:   ${result['Target_Z2']:.2f}\n"
    summary_text += f"  Zone 3.5: ${result['Target_Z3.5']:.2f}\n"
    summary_text += f"  Zone 4:   ${result['Target_Z4']:.2f}\n\n"

    summary_text += f"Nuclear Physics:\n"
    summary_text += f"  Skew: {result['Skew']:.2f}\n"
    summary_text += f"  Kurtosis: {result['Kurt']:.2f}\n"
    summary_text += f"  Hermite Delta: {result['Hermite_Delta']:.3f}\n\n"

    summary_text += f"Beta Decay Analysis:\n"
    summary_text += f"  Half-Life: {result['Half_Life_Days']:.1f} days\n"
    summary_text += f"  Prob(Zone 4 in 60d): {result['Prob_Z4_60d_%']:.1f}%\n\n"

    summary_text += f"Strategy:\n"
    summary_text += f"  Status: {result['Status']}\n"
    summary_text += f"  Action: {result['Action']}\n"
    summary_text += f"  Risk Level: {result['Risk']}"

    box_color = 'lightgreen' if result['Risk'] == 'LOW' else 'lightyellow' if result['Risk'] == 'MEDIUM' else 'lightcoral'

    ax4.text(0.05, 0.5, summary_text, fontsize=10, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.8), family='monospace')
    ax4.axis('off')

    plt.tight_layout()
    run_dir = run_dir or create_run_dir("nuclear_engine")
    filename = run_dir / f'russell_nuclear_{ticker}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓")

def main():
    run_dir = create_run_dir("nuclear_engine")

    print("\n" + "="*80)
    print("RUSSELL NUCLEAR ENGINE")
    print("Beta Decay Half-Life Analysis for Trend Persistence")
    print("Based on arXiv:2511.02999 - 'Islands of Stability'")
    print(f"Run directory: {run_dir}")
    print("="*80 + "\n")

    # Import centralized ticker list
    from tickers import get_tickers
    tickers = get_tickers()

    print(f"Analyzing {len(tickers)} tickers: {', '.join(tickers)}\n")

    # Fetch data
    market_data = fetch_market_data(tickers, period='1y')

    if not market_data:
        print("\n✗ No data fetched.")
        return

    print(f"\nSuccessfully fetched data for {len(market_data)} tickers\n")

    # Run Nuclear Engine
    print("="*80)
    print("RUNNING NUCLEAR ENGINE...")
    print("="*80 + "\n")

    results_df = run_nuclear_engine(market_data)

    # Display results
    print("\n" + "="*80)
    print("NUCLEAR ENGINE RESULTS")
    print("="*80 + "\n")

    print(results_df.to_string(index=False))
    print("\n" + "="*80 + "\n")

    # Save results
    results_file = run_dir / 'russell_nuclear_engine_results.csv'
    results_df.to_csv(results_file, index=False)
    print(f"✓ Saved results to: {results_file}\n")

    # Generate visualizations
    print("="*80)
    print("GENERATING VISUALIZATIONS...")
    print("="*80 + "\n")

    print("Creating TWO chart types for each ticker:")
    print("  1. Zone Trend Chart (Beta-Decay Style - Black Background)")
    print("  2. Nuclear Analysis (4-Panel Comprehensive Analysis)\n")

    for _, row in results_df.iterrows():
        ticker = row['Ticker']
        if ticker in market_data:
            print(f"\n{ticker}:")
            # Generate zone trend chart (Beta-Decay style)
            print("  ├─ Beta-Decay Zone Trend Chart...", end=" ")
            visualize_zone_trend_chart(ticker, market_data[ticker], row, run_dir=run_dir)
            # Generate full nuclear analysis
            print("  └─ Full Nuclear Analysis Chart...", end=" ")
            visualize_nuclear_analysis(ticker, market_data[ticker], row, run_dir=run_dir)

    # Strategy Summary
    print("\n" + "="*80)
    print("NUCLEAR ENGINE STRATEGY GUIDE")
    print("="*80)

    print("\n⚛️ STABLE ISOTOPE (Zone > 3.5, Half-Life > 10 days):")
    print("   • The trend has entered an 'Island of Stability'")
    print("   • Despite being at Zone 4, decay is SUPPRESSED")
    print("   • Action: HOLD and ride the bubble")
    print("   • Risk: Medium (eventual decay inevitable)")

    print("\n☢️ RADIOACTIVE DECAY (Zone > 3.5, Half-Life < 10 days):")
    print("   • The trend is unstable and decaying rapidly")
    print("   • Mean reversion imminent")
    print("   • Action: SELL NOW or SHORT")
    print("   • Risk: High (rapid collapse expected)")

    print("\n🚀 CENTRIFUGAL LAUNCH (Zone 2-3.5, Prob(Z4) > 40%):")
    print("   • Strong probability of reaching Zone 4")
    print("   • Target Zone 3.5 for optimal risk/reward")
    print("   • Action: HOLD with Zone 3.5 profit target")
    print("   • Risk: Medium")

    print("\n⚠️ OVER-EXTENDED (Zone 2-3.5, Prob(Z4) < 40%):")
    print("   • Limited upside probability")
    print("   • Take profits at Zone 2")
    print("   • Action: SELL covered calls at Zone 2-3")
    print("   • Risk: Medium")

    print("\n💎 COMPRESSION ZONE (Zone < -3.5):")
    print("   • Maximum expansion reached")
    print("   • Centripetal reversal zone")
    print("   • Action: BUY shares, wait for Zone 0")
    print("   • Risk: Low (maximum pessimism)")

    print("\n💡 KEY INSIGHT FROM NUCLEAR PHYSICS:")
    print("   Just like heavy atomic nuclei can exist in 'Islands of Stability',")
    print("   parabolic stocks at Zone 4 can persist longer than Gaussian models predict.")
    print("   The Half-Life metric tells you WHEN the decay will occur.")
    print("="*80 + "\n")

    # Top 3 Trades
    print("="*80)
    print("🎯 TOP 3 NUCLEAR TRADES")
    print("="*80 + "\n")

    stable_isotopes = results_df[
        (results_df['Zone_Score'] > 3.5) & 
        (results_df['Half_Life_Days'] > 10)
    ]

    centrifugal = results_df[
        (results_df['Zone_Score'] > 2.0) & 
        (results_df['Zone_Score'] <= 3.5) & 
        (results_df['Prob_Z4_60d_%'] > 40)
    ]

    compression = results_df[results_df['Zone_Score'] < -3.5]

    if len(stable_isotopes) > 0:
        print("⚛️ STABLE ISOTOPES (Ride the Bubble):")
        for _, row in stable_isotopes.head(3).iterrows():
            print(f"   • {row['Ticker']}: Zone {row['Zone_Score']:.2f}, Half-Life {row['Half_Life_Days']:.1f}d")
        print()

    if len(centrifugal) > 0:
        print("🚀 CENTRIFUGAL LAUNCHES (Target Zone 3.5):")
        for _, row in centrifugal.head(3).iterrows():
            print(f"   • {row['Ticker']}: Zone {row['Zone_Score']:.2f}, P(Z4)={row['Prob_Z4_60d_%']:.1f}%")
        print()

    if len(compression) > 0:
        print("💎 COMPRESSION ZONES (Buy Signal):")
        for _, row in compression.head(3).iterrows():
            print(f"   • {row['Ticker']}: Zone {row['Zone_Score']:.2f}")
        print()

    if len(stable_isotopes) == 0 and len(centrifugal) == 0 and len(compression) == 0:
        print("No extreme setups detected. Market in normal distribution zone.")

    print("="*80 + "\n")

if __name__ == "__main__":
    main()