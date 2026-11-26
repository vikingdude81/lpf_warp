import yfinance as yf
import pandas as pd
import numpy as np
from scipy.stats import norm
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from pathlib import Path
from run_utils import (
    create_run_dir,
    list_result_paths,
    resolve_results_path as resolve_report_path,
)


RESULTS_CATEGORY = "strike_recommender"
RESULTS_FILENAME = "russell_strike_recommendations.csv"


def list_result_runs(root="outputs"):
    """List strike recommendation CSVs, newest run first."""
    return list_result_paths(RESULTS_CATEGORY, RESULTS_FILENAME, root)


def resolve_results_path(run_path=None, root="outputs"):
    """Resolve an explicit strike recommendation run or the newest run."""
    return resolve_report_path(
        RESULTS_CATEGORY,
        RESULTS_FILENAME,
        run_path=run_path,
        root=root,
    )


def load_results(run_path=None, root="outputs"):
    """Load strike recommendations from an explicit or newest run."""
    return pd.read_csv(resolve_results_path(run_path=run_path, root=root))

def calculate_hit_prob(S, Target, mu, sigma, days):
    """
    Calculates probability of hitting 'Target' within 'days'
    using the Reflection Principle for Brownian Motion.
    """
    if days <= 0 or Target <= S:
        return 0.0

    T = days / 252.0  # Convert to years
    nu = mu - 0.5 * sigma**2
    log_ratio = np.log(Target / S)

    term1 = log_ratio - nu * T
    term2 = log_ratio + nu * T
    denom = sigma * np.sqrt(T)

    p1 = 1 - norm.cdf(term1 / denom)
    p2 = np.exp(2 * nu * log_ratio / sigma**2) * norm.cdf(-term2 / denom)

    return p1 + p2

def calculate_delta(S, K, T, r, sigma, option_type='call'):
    """
    Calculate Black-Scholes Delta
    """
    if sigma <= 0 or T <= 0:
        return 0

    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))

    if option_type == 'call':
        return norm.cdf(d1)
    else:
        return norm.cdf(d1) - 1

def calculate_drift(df, window=50):
    """
    Calculate the drift (mu) from the Inertia Line slope
    """
    df = df.copy()
    df['Inertia_Line'] = df['Close'].rolling(window=window).mean()

    if len(df) >= 5:
        y_values = df['Inertia_Line'].iloc[-5:].values
        x_values = np.arange(5)
        slope, _ = np.polyfit(x_values, y_values, 1)

        current_price = df['Close'].iloc[-1]
        daily_drift = slope / current_price
        annualized_drift = daily_drift * 252

        return annualized_drift

    return 0.0

def fetch_market_data(tickers, period='1y'):
    """Fetch real market data from Yahoo Finance"""
    print(f"Fetching data for {len(tickers)} tickers from Yahoo Finance...")
    data_dict = {}

    for ticker in tickers:
        try:
            df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
            if not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                data_dict[ticker] = df[['Close']].copy()
                print(f"✓ Downloaded {ticker}: {len(df)} days of data")
            else:
                print(f"✗ No data for {ticker}")
        except Exception as e:
            print(f"✗ Error downloading {ticker}: {e}")

    return data_dict

def find_optimal_strikes(ticker, df, window=50, risk_free_rate=0.045):
    """
    Find optimal strike prices for covered calls based on:
    1. Zone 4 Timeline (when will it arrive?)
    2. Zone 3.5 Target (93% achievement)
    3. Delta ranges (0.20-0.35 for covered calls)
    """
    df = df.copy()

    # Calculate Russell metrics
    df['Returns'] = df['Close'].pct_change()
    df['Inertia'] = df['Close'].rolling(window).mean()
    df['Pressure'] = df['Close'].rolling(window).std()
    df['Drift'] = df['Returns'].rolling(window).mean() * 252
    df['Vol'] = df['Returns'].rolling(window).std() * np.sqrt(252)
    df['Zone_4'] = df['Inertia'] + 4 * df['Pressure']
    df['Zone_35'] = df['Inertia'] + 3.5 * df['Pressure']
    df['Zone_3'] = df['Inertia'] + 3 * df['Pressure']
    df['Zone_2'] = df['Inertia'] + 2 * df['Pressure']
    df['Zone_Score'] = (df['Close'] - df['Inertia']) / df['Pressure']

    # Get latest values
    latest = df.iloc[-1]
    current_price = latest['Close']
    inertia = latest['Inertia']
    pressure = latest['Pressure']
    zone_4_target = latest['Zone_4']
    zone_35_target = latest['Zone_35']
    zone_3_target = latest['Zone_3']
    zone_2_target = latest['Zone_2']
    drift = latest['Drift']
    vol = latest['Vol']
    zone_score = latest['Zone_Score']

    if pd.isna(vol) or vol <= 0:
        return None

    # Calculate timeline probabilities
    horizons = [14, 21, 30, 45, 60, 90]
    timeline_probs = []

    for days in horizons:
        prob_z4 = calculate_hit_prob(current_price, zone_4_target, drift, vol, days)
        prob_z35 = calculate_hit_prob(current_price, zone_35_target, drift, vol, days)
        timeline_probs.append({
            'Days': days,
            'Prob_Z4': prob_z4,
            'Prob_Z35': prob_z35
        })

    # Find optimal expiration (when Z3.5 probability crosses 50%)
    optimal_dte = None
    for tp in timeline_probs:
        if tp['Prob_Z35'] >= 0.50:
            optimal_dte = tp['Days']
            break

    if optimal_dte is None:
        optimal_dte = 60  # Default to 60 days if never crosses 50%

    # Generate strike recommendations
    strikes = []

    # Standard expiration cycles
    dte_options = [30, 45, 60]

    for dte in dte_options:
        T = dte / 365.0

        # Strike 1: Zone 2 (Conservative - High premium, likely assignment)
        strike_z2 = zone_2_target
        delta_z2 = calculate_delta(current_price, strike_z2, T, risk_free_rate, vol, 'call')
        prob_z2 = calculate_hit_prob(current_price, strike_z2, drift, vol, dte)

        # Strike 2: Zone 3 (Moderate - Balanced risk/reward)
        strike_z3 = zone_3_target
        delta_z3 = calculate_delta(current_price, strike_z3, T, risk_free_rate, vol, 'call')
        prob_z3 = calculate_hit_prob(current_price, strike_z3, drift, vol, dte)

        # Strike 3: Zone 3.5 (Optimal - Target based on backtest)
        strike_z35 = zone_35_target
        delta_z35 = calculate_delta(current_price, strike_z35, T, risk_free_rate, vol, 'call')
        prob_z35 = calculate_hit_prob(current_price, strike_z35, drift, vol, dte)

        strikes.append({
            'DTE': dte,
            'Strike_Z2': strike_z2,
            'Delta_Z2': delta_z2,
            'Prob_Z2_%': prob_z2 * 100,
            'Strike_Z3': strike_z3,
            'Delta_Z3': delta_z3,
            'Prob_Z3_%': prob_z3 * 100,
            'Strike_Z35': strike_z35,
            'Delta_Z35': delta_z35,
            'Prob_Z35_%': prob_z35 * 100,
        })

    # Determine recommendation based on zone score
    if zone_score > 3.5:
        recommendation = "🎯 SELL NOW - At Zone 4"
        recommended_strike = zone_35_target
        recommended_dte = 30
        risk_level = "LOW"
    elif zone_score > 2.0:
        recommendation = "⚡ ACTIVE ZONE - Sell Zone 3.5"
        recommended_strike = zone_35_target
        recommended_dte = optimal_dte if optimal_dte <= 60 else 45
        risk_level = "MODERATE"
    elif zone_score > 0:
        recommendation = "⏳ WAIT FOR SETUP - Monitor"
        recommended_strike = zone_35_target
        recommended_dte = optimal_dte if optimal_dte <= 90 else 60
        risk_level = "MODERATE"
    else:
        recommendation = "📈 BUY SHARES - Below Equilibrium"
        recommended_strike = None
        recommended_dte = None
        risk_level = "N/A"

    return {
        'Ticker': ticker,
        'Price': current_price,
        'Zone_Score': zone_score,
        'Inertia': inertia,
        'Volatility_%': vol * 100,
        'Optimal_DTE': optimal_dte,
        'Strikes': strikes,
        'Recommendation': recommendation,
        'Recommended_Strike': recommended_strike,
        'Recommended_DTE': recommended_dte,
        'Risk_Level': risk_level
    }

def visualize_strike_recommendations(ticker, result, df, run_dir=None):
    """
    Create visualization showing strike recommendations with timeline
    """
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

    # Calculate zones for plotting
    df = df.copy()
    df['Inertia'] = df['Close'].rolling(50).mean()
    df['Pressure'] = df['Close'].rolling(50).std()
    df['Zone_2'] = df['Inertia'] + 2 * df['Pressure']
    df['Zone_3'] = df['Inertia'] + 3 * df['Pressure']
    df['Zone_35'] = df['Inertia'] + 3.5 * df['Pressure']
    df['Zone_4'] = df['Inertia'] + 4 * df['Pressure']

    current_price = result['Price']

    # Plot 1: Price Chart with Strike Zones
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(df.index, df['Close'], color='black', linewidth=2, label='Price', zorder=5)
    ax1.plot(df.index, df['Inertia'], color='blue', linestyle='--', alpha=0.7, label='Inertia (Zone 0)')
    ax1.plot(df.index, df['Zone_2'], color='green', linestyle='--', alpha=0.6, label='Zone 2 (Conservative)')
    ax1.plot(df.index, df['Zone_3'], color='orange', linestyle='--', alpha=0.6, label='Zone 3 (Moderate)')
    ax1.plot(df.index, df['Zone_35'], color='red', linestyle='--', alpha=0.7, linewidth=2, label='Zone 3.5 (Optimal)')
    ax1.plot(df.index, df['Zone_4'], color='darkred', linestyle=':', alpha=0.5, label='Zone 4 (Ceiling)')

    ax1.scatter([df.index[-1]], [current_price], color='cyan', s=200, marker='o',
               edgecolors='black', linewidths=2, zorder=10)

    ax1.set_title(f'{ticker} - Options Strike Recommendations\n{result["Recommendation"]}',
                 fontsize=14, fontweight='bold')
    ax1.set_ylabel('Price ($)', fontsize=12)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)

    # Plot 2: Strike Table (30 DTE)
    ax2 = fig.add_subplot(gs[1, 0])
    strike_30 = [s for s in result['Strikes'] if s['DTE'] == 30][0]

    table_text = f"30-DAY OPTIONS STRIKES\n\n"
    table_text += f"Current Price: ${current_price:.2f}\n"
    table_text += f"Zone Score: {result['Zone_Score']:.2f}\n\n"
    table_text += "="*50 + "\n"
    table_text += "ZONE 2 (Conservative):\n"
    table_text += f"  Strike: ${strike_30['Strike_Z2']:.2f}\n"
    table_text += f"  Delta: {strike_30['Delta_Z2']:.3f}\n"
    table_text += f"  Hit Prob: {strike_30['Prob_Z2_%']:.1f}%\n"
    table_text += f"  Distance: {((strike_30['Strike_Z2']/current_price - 1)*100):.1f}%\n\n"

    table_text += "ZONE 3 (Moderate):\n"
    table_text += f"  Strike: ${strike_30['Strike_Z3']:.2f}\n"
    table_text += f"  Delta: {strike_30['Delta_Z3']:.3f}\n"
    table_text += f"  Hit Prob: {strike_30['Prob_Z3_%']:.1f}%\n"
    table_text += f"  Distance: {((strike_30['Strike_Z3']/current_price - 1)*100):.1f}%\n\n"

    table_text += "ZONE 3.5 (Optimal - Backtest Target):\n"
    table_text += f"  Strike: ${strike_30['Strike_Z35']:.2f}\n"
    table_text += f"  Delta: {strike_30['Delta_Z35']:.3f}\n"
    table_text += f"  Hit Prob: {strike_30['Prob_Z35_%']:.1f}%\n"
    table_text += f"  Distance: {((strike_30['Strike_Z35']/current_price - 1)*100):.1f}%\n"

    box_color = 'lightgreen' if result['Risk_Level'] == 'LOW' else 'lightyellow' if result['Risk_Level'] == 'MODERATE' else 'lightcoral'

    ax2.text(0.05, 0.5, table_text, fontsize=9, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.8), family='monospace')
    ax2.axis('off')
    ax2.set_title('30-Day Expiration', fontsize=12, fontweight='bold')

    # Plot 3: Strike Table (60 DTE)
    ax3 = fig.add_subplot(gs[1, 1])
    strike_60 = [s for s in result['Strikes'] if s['DTE'] == 60][0]

    table_text = f"60-DAY OPTIONS STRIKES\n\n"
    table_text += f"Current Price: ${current_price:.2f}\n"
    table_text += f"Optimal DTE: {result['Optimal_DTE']} days\n\n"
    table_text += "="*50 + "\n"
    table_text += "ZONE 2 (Conservative):\n"
    table_text += f"  Strike: ${strike_60['Strike_Z2']:.2f}\n"
    table_text += f"  Delta: {strike_60['Delta_Z2']:.3f}\n"
    table_text += f"  Hit Prob: {strike_60['Prob_Z2_%']:.1f}%\n"
    table_text += f"  Distance: {((strike_60['Strike_Z2']/current_price - 1)*100):.1f}%\n\n"

    table_text += "ZONE 3 (Moderate):\n"
    table_text += f"  Strike: ${strike_60['Strike_Z3']:.2f}\n"
    table_text += f"  Delta: {strike_60['Delta_Z3']:.3f}\n"
    table_text += f"  Hit Prob: {strike_60['Prob_Z3_%']:.1f}%\n"
    table_text += f"  Distance: {((strike_60['Strike_Z3']/current_price - 1)*100):.1f}%\n\n"

    table_text += "ZONE 3.5 (Optimal - Backtest Target):\n"
    table_text += f"  Strike: ${strike_60['Strike_Z35']:.2f}\n"
    table_text += f"  Delta: {strike_60['Delta_Z35']:.3f}\n"
    table_text += f"  Hit Prob: {strike_60['Prob_Z35_%']:.1f}%\n"
    table_text += f"  Distance: {((strike_60['Strike_Z35']/current_price - 1)*100):.1f}%\n"

    ax3.text(0.05, 0.5, table_text, fontsize=9, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.8), family='monospace')
    ax3.axis('off')
    ax3.set_title('60-Day Expiration', fontsize=12, fontweight='bold')

    # Plot 4: Delta Comparison Chart
    ax4 = fig.add_subplot(gs[2, 0])

    dtes = [s['DTE'] for s in result['Strikes']]
    delta_z2 = [s['Delta_Z2'] for s in result['Strikes']]
    delta_z3 = [s['Delta_Z3'] for s in result['Strikes']]
    delta_z35 = [s['Delta_Z35'] for s in result['Strikes']]

    x = np.arange(len(dtes))
    width = 0.25

    ax4.bar(x - width, delta_z2, width, label='Zone 2', color='green', alpha=0.7)
    ax4.bar(x, delta_z3, width, label='Zone 3', color='orange', alpha=0.7)
    ax4.bar(x + width, delta_z35, width, label='Zone 3.5', color='red', alpha=0.7)

    ax4.set_xticks(x)
    ax4.set_xticklabels([f'{d}d' for d in dtes])
    ax4.set_ylabel('Delta')
    ax4.set_xlabel('Days to Expiration')
    ax4.set_title('Delta by Strike and Expiration', fontsize=12, fontweight='bold')
    ax4.axhline(0.20, color='blue', linestyle='--', alpha=0.5, label='Ideal Min (0.20)')
    ax4.axhline(0.35, color='blue', linestyle='--', alpha=0.5, label='Ideal Max (0.35)')
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')

    # Plot 5: Probability Comparison
    ax5 = fig.add_subplot(gs[2, 1])

    prob_z2 = [s['Prob_Z2_%'] for s in result['Strikes']]
    prob_z3 = [s['Prob_Z3_%'] for s in result['Strikes']]
    prob_z35 = [s['Prob_Z35_%'] for s in result['Strikes']]

    ax5.bar(x - width, prob_z2, width, label='Zone 2', color='green', alpha=0.7)
    ax5.bar(x, prob_z3, width, label='Zone 3', color='orange', alpha=0.7)
    ax5.bar(x + width, prob_z35, width, label='Zone 3.5', color='red', alpha=0.7)

    ax5.set_xticks(x)
    ax5.set_xticklabels([f'{d}d' for d in dtes])
    ax5.set_ylabel('Probability (%)')
    ax5.set_xlabel('Days to Expiration')
    ax5.set_title('Hit Probability by Strike and Expiration', fontsize=12, fontweight='bold')
    ax5.axhline(50, color='cyan', linestyle='--', alpha=0.7, label='50% Threshold')
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    run_dir = run_dir or create_run_dir("strike_recommender")
    filename = run_dir / f'russell_strikes_{ticker}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved strike recommendations: {filename}")

def main():
    run_dir = create_run_dir("strike_recommender")

    print("\n" + "="*80)
    print("RUSSELL OPTIONS STRIKE RECOMMENDER")
    print("Combining Zone 4 Timeline + Zone 3.5 Backtest Strategy")
    print("Optimal Covered Call Strike Selection")
    print(f"Run directory: {run_dir}")
    print("="*80 + "\n")

    # Import centralized ticker list
    from tickers import get_tickers
    tickers = get_tickers()

    print(f"Analyzing {len(tickers)} tickers: {', '.join(tickers)}\n")

    # Fetch data from Yahoo Finance
    market_data = fetch_market_data(tickers, period='1y')

    if not market_data:
        print("\n✗ No data fetched.")
        return

    print(f"\nSuccessfully fetched data for {len(market_data)} tickers\n")

    # Analyze each ticker
    print("="*80)
    print("GENERATING STRIKE RECOMMENDATIONS...")
    print("="*80 + "\n")

    all_results = []

    for ticker, df in market_data.items():
        print(f"Analyzing {ticker}...")
        result = find_optimal_strikes(ticker, df)

        if result:
            all_results.append(result)
            visualize_strike_recommendations(ticker, result, df, run_dir=run_dir)
            print(f"  Zone Score: {result['Zone_Score']:.2f} | Optimal DTE: {result['Optimal_DTE']} days")
            print(f"  {result['Recommendation']}\n")

    # Create summary table
    print("\n" + "="*80)
    print("STRIKE RECOMMENDATION SUMMARY")
    print("="*80 + "\n")

    summary_data = []
    for result in all_results:
        # Get 30-day strikes
        strike_30 = [s for s in result['Strikes'] if s['DTE'] == 30][0]

        summary_data.append({
            'Ticker': result['Ticker'],
            'Price': f"${result['Price']:.2f}",
            'Zone': f"{result['Zone_Score']:.2f}",
            'Vol_%': f"{result['Volatility_%']:.1f}",
            'Optimal_DTE': result['Optimal_DTE'],
            'Z2_Strike': f"${strike_30['Strike_Z2']:.2f}",
            'Z2_Delta': f"{strike_30['Delta_Z2']:.3f}",
            'Z3_Strike': f"${strike_30['Strike_Z3']:.2f}",
            'Z3_Delta': f"{strike_30['Delta_Z3']:.3f}",
            'Z35_Strike': f"${strike_30['Strike_Z35']:.2f}",
            'Z35_Delta': f"{strike_30['Delta_Z35']:.3f}",
            'Recommendation': result['Recommendation']
        })

    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))
    print("="*80 + "\n")

    # Save to CSV
    results_file = run_dir / 'russell_strike_recommendations.csv'
    summary_df.to_csv(results_file, index=False)
    print(f"✓ Saved strike recommendations to: {results_file}\n")

    # Top 3 Trades Filter
    print("="*80)
    print("🎯 TOP 3 TRADES TODAY")
    print("="*80)

    top_trades = []
    for result in all_results:
        # Get 30-day and optimal DTE strikes
        strike_30 = [s for s in result['Strikes'] if s['DTE'] == 30][0]
        optimal_strike = [s for s in result['Strikes'] if s['DTE'] == result['Optimal_DTE']]
        if optimal_strike:
            optimal_strike = optimal_strike[0]
        else:
            optimal_strike = strike_30

        # Filter criteria
        zone_score = result['Zone_Score']
        volatility = result['Volatility_%']
        delta_z35 = optimal_strike['Delta_Z35']

        # In setup zone, realistic vol, good delta
        if 0 < zone_score < 2.5 and volatility < 80 and 0.10 <= delta_z35 <= 0.25:
            top_trades.append({
                'Ticker': result['Ticker'],
                'Zone_Score': zone_score,
                'Price': result['Price'],
                'Strike': optimal_strike['Strike_Z35'],
                'Delta': delta_z35,
                'DTE': result['Optimal_DTE'],
                'Prob_%': optimal_strike['Prob_Z35_%'],
                'Vol_%': volatility,
                'Premium_Quality': 'High' if delta_z35 >= 0.15 else 'Medium'
            })

    # Sort by zone score (closer to 2.0 = more active)
    top_trades.sort(key=lambda x: abs(x['Zone_Score'] - 2.0))

    if len(top_trades) > 0:
        print(f"\nFound {len(top_trades)} qualifying setups. Top 3:\n")

        for i, trade in enumerate(top_trades[:3], 1):
            print(f"#{i} - {trade['Ticker']}")
            print(f"  Current Price: ${trade['Price']:.2f}")
            print(f"  Zone Score: {trade['Zone_Score']:.2f} (in setup range)")
            print(f"  Recommended Strike: ${trade['Strike']:.2f}")
            print(f"  Delta: {trade['Delta']:.3f} ({trade['Premium_Quality']} premium)")
            print(f"  Optimal DTE: {trade['DTE']} days")
            print(f"  Hit Probability: {trade['Prob_%']:.1f}%")
            print(f"  Volatility: {trade['Vol_%']:.1f}%")
            print(f"  📊 Action: SELL {trade['DTE']}-day covered call at ${trade['Strike']:.2f}")
            print()
    else:
        print("\n⚠️ No setups meet Top 3 criteria today.")
        print("   Requirements: Zone Score 0-2.5, Vol <80%, Delta 0.10-0.25")
        print("\n   Current market state:")

        # Show why stocks don't qualify
        for result in all_results[:5]:
            zone = result['Zone_Score']
            vol = result['Volatility_%']
            strike_30 = [s for s in result['Strikes'] if s['DTE'] == 30][0]
            delta = strike_30['Delta_Z35']

            reasons = []
            if zone <= 0:
                reasons.append(f"Zone {zone:.2f} (below equilibrium)")
            elif zone >= 2.5:
                reasons.append(f"Zone {zone:.2f} (too extended)")
            if vol >= 80:
                reasons.append(f"Vol {vol:.0f}% (too high)")
            if delta < 0.10 or delta > 0.25:
                reasons.append(f"Delta {delta:.3f} (out of range)")

            if reasons:
                print(f"   • {result['Ticker']}: {', '.join(reasons)}")
        print()

    print("="*80)
    print()

    # Strategy guide
    print("="*80)
    print("OPTIONS STRIKE SELECTION GUIDE")
    print("="*80)
    print("\n📊 STRIKE ZONES EXPLAINED:\n")
    print("ZONE 2 (Conservative):")
    print("  • Delta: Usually 0.35-0.50 (higher premium, higher assignment risk)")
    print("  • Use when: Already at Zone 3+ or want maximum income")
    print("  • Risk: Likely to be assigned, caps upside early")

    print("\nZONE 3 (Moderate):")
    print("  • Delta: Usually 0.25-0.35 (balanced risk/reward)")
    print("  • Use when: At Zone 2-3, want balance of premium and upside")
    print("  • Risk: Moderate assignment probability")

    print("\nZONE 3.5 (Optimal - Backtest Validated):")
    print("  • Delta: Usually 0.15-0.25 (lower premium, lower risk)")
    print("  • Use when: Backtest shows 49.5% hit rate with 210% avg achievement")
    print("  • Risk: Lower assignment risk, allows for explosive wins")

    print("\n⏰ EXPIRATION TIMING:\n")
    print("• 30 Days: Standard monthly cycle, good liquidity")
    print("• 45 Days: Sweet spot for theta decay")
    print("• 60 Days: Use when Optimal DTE is 60+, gives time for setup")

    print("\n🎯 DECISION MATRIX:\n")
    print("Zone Score > 3.5:")
    print("  → SELL NOW at Zone 3.5 strike (30 DTE)")
    print("  → Risk: LOW - Already at ceiling")

    print("\nZone Score 2.0-3.5:")
    print("  → SELL at Zone 3.5 strike (30-45 DTE)")
    print("  → Risk: MODERATE - Active climb zone")

    print("\nZone Score 0-2.0:")
    print("  → WAIT or sell Zone 3.5 (45-60 DTE)")
    print("  → Risk: MODERATE - Room to run")

    print("\nZone Score < 0:")
    print("  → BUY SHARES, hold covered calls")
    print("  → Risk: N/A - Below equilibrium")

    print("\n💡 PRO TIPS:")
    print("• Match DTE to 'Optimal DTE' column for best probability")
    print("• Zone 3.5 strikes have 49.5% hit rate but 13:1 payoff ratio")
    print("• Use Zone 2 strikes only when already at Zone 4 (maximizes income)")
    print("• Roll up and out if price breaks through strike early")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()