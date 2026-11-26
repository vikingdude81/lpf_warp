import yfinance as yf
import pandas as pd
import numpy as np
from scipy.stats import norm, skew, kurtosis
import matplotlib.pyplot as plt
from pathlib import Path
from run_utils import (
    create_run_dir,
    list_result_paths,
    resolve_results_path as resolve_report_path,
)


RESULTS_CATEGORY = "hermite_delta"
RESULTS_FILENAME = "russell_hermite_delta_results.csv"


def list_result_runs(root="outputs"):
    """List Hermite delta CSVs, newest run first."""
    return list_result_paths(RESULTS_CATEGORY, RESULTS_FILENAME, root)


def resolve_results_path(run_path=None, root="outputs"):
    """Resolve an explicit Hermite delta run or the newest run."""
    return resolve_report_path(
        RESULTS_CATEGORY,
        RESULTS_FILENAME,
        run_path=run_path,
        root=root,
    )


def load_results(run_path=None, root="outputs"):
    """Load Hermite delta results from an explicit or newest run."""
    return pd.read_csv(resolve_results_path(run_path=run_path, root=root))

def calculate_hermite_delta(S, K, T, r, sigma, skew_val, kurt_val, option_type='call'):
    """
    Calculates Delta using Gram-Charlier expansion (Hermite Polynomials).
    This adjusts standard Black-Scholes for Skewness and Kurtosis.

    Russell Translation: This accounts for the "wave shape distortion" at Zone 4
    """
    if sigma <= 0 or T <= 0:
        return 0

    # A. Standard Black-Scholes d1
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))

    # B. Standard Normal PDF (phi) and CDF (Phi)
    phi_d1 = norm.pdf(d1)
    Phi_d1 = norm.cdf(d1)

    # C. The Hermite Adjustment Terms (The "Quantum Correction")
    # These formulas adjust the probability mass based on the wave shape

    # Term 1: Skewness Adjustment
    # Adjusts for the "lean" of the distribution (Centripetal vs Centrifugal)
    skew_adj = (skew_val / 6) * (2 * sigma * np.sqrt(T) - d1)

    # Term 2: Kurtosis Adjustment (Excess Kurtosis)
    # Adjusts for the "fat tails" or extreme pressure at Zone 4
    excess_kurt = kurt_val - 3  # Normal distribution has kurtosis of 3
    kurt_adj = (excess_kurt / 24) * (1 - d1**2 + 3 * d1 * sigma * np.sqrt(T))

    # D. Combine
    if option_type == 'call':
        # BS Delta + Density * (Hermite Corrections)
        adjusted_delta = Phi_d1 + phi_d1 * (skew_adj + kurt_adj)
    else:
        # Put Delta is Call Delta - 1 (approx, retaining the adjustment)
        adjusted_delta = (Phi_d1 - 1) + phi_d1 * (skew_adj + kurt_adj)

    # Clamp result between -1 and 1 (Physics limit)
    return max(min(adjusted_delta, 1.0), -1.0)

def fetch_market_data(tickers, period='1y'):
    """Fetch real market data from Yahoo Finance"""
    print(f"Fetching data for {len(tickers)} tickers from Yahoo Finance...")
    data_dict = {}

    for ticker in tickers:
        try:
            df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
            if not df.empty:
                # Flatten MultiIndex columns if present
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                data_dict[ticker] = df[['Close', 'Volume']].copy()
                print(f"✓ Downloaded {ticker}: {len(df)} days of data")
            else:
                print(f"✗ No data for {ticker}")
        except Exception as e:
            print(f"✗ Error downloading {ticker}: {e}")

    return data_dict

def run_hermite_russell_screener(data_dict, window=50, days_to_expiration=30, risk_free_rate=0.045):
    """
    Enhanced Russell Screener with Hermite-Adjusted Delta
    Compares standard Black-Scholes vs. Quantum Harmonic Oscillator approach
    """
    results = []
    T = days_to_expiration / 365.0

    for ticker, df in data_dict.items():
        df = df.copy()

        if len(df) < window:
            print(f"Skipping {ticker}: Not enough data")
            continue

        # A. Russell Zones (Standard)
        df['Inertia_Line'] = df['Close'].rolling(window=window).mean()
        df['Pressure_Unit'] = df['Close'].rolling(window=window).std()

        # B. "Wave Shape" Analysis (New)
        # Calculate rolling Skew and Kurtosis to feed the Hermite model
        df['Returns'] = df['Close'].pct_change()
        rolling_returns = df['Returns'].rolling(window=window)

        current_skew = rolling_returns.skew().iloc[-1]
        current_kurt = rolling_returns.kurt().iloc[-1] 

        # Handle NaN (beginning of data)
        if np.isnan(current_skew):
            current_skew = 0
        if np.isnan(current_kurt):
            current_kurt = 3

        # Get Latest Data
        latest = df.iloc[-1]
        S = latest['Close']
        inertia = latest['Inertia_Line']
        pressure = latest['Pressure_Unit']

        if pd.isna(inertia) or pd.isna(pressure) or pressure == 0:
            continue

        # Calculate Sigma (Annualized Vol)
        sigma = df['Returns'].tail(window).std() * np.sqrt(252)
        if pd.isna(sigma) or sigma <= 0:
            sigma = 0.3  # Default

        # Define Zone Strikes
        K_zone0 = inertia
        K_zone2 = inertia + (2 * pressure)
        K_zone4 = inertia + (4 * pressure)

        # C. Calculate Zone Score
        zone_score = (S - inertia) / pressure

        # D. Compare Deltas: Standard vs. Hermite for all zones

        # Zone 0 (Equilibrium)
        d1_z0 = (np.log(S / K_zone0) + (risk_free_rate + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        delta_std_z0 = norm.cdf(d1_z0)
        delta_hermite_z0 = calculate_hermite_delta(S, K_zone0, T, risk_free_rate, sigma, current_skew, current_kurt, 'call')

        # Zone 2
        d1_z2 = (np.log(S / K_zone2) + (risk_free_rate + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        delta_std_z2 = norm.cdf(d1_z2)
        delta_hermite_z2 = calculate_hermite_delta(S, K_zone2, T, risk_free_rate, sigma, current_skew, current_kurt, 'call')

        # Zone 4 (The Ceiling)
        d1_z4 = (np.log(S / K_zone4) + (risk_free_rate + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        delta_std_z4 = norm.cdf(d1_z4)
        delta_hermite_z4 = calculate_hermite_delta(S, K_zone4, T, risk_free_rate, sigma, current_skew, current_kurt, 'call')

        # E. Determine Strategy based on Hermite insights
        signal = "HOLD"
        risk_assessment = ""

        # The "Alpha" is in the difference between models
        z4_diff = delta_hermite_z4 - delta_std_z4

        if zone_score > 3.5:
            if z4_diff > 0.05:
                signal = "⚠️ HERMITE WARNING: Fat Tail Risk Detected"
                risk_assessment = f"Hermite sees +{z4_diff:.3f} higher assignment risk. Avoid selling calls."
            elif z4_diff < -0.05:
                signal = "🎯 HERMITE PRIME: Zone 4 Call Safe"
                risk_assessment = f"Hermite confirms mean reversion. Delta correction: {z4_diff:.3f}"
            else:
                signal = "SELL ZONE 4 CALL (Standard)"
                risk_assessment = "Models agree. Normal distribution assumption valid."
        elif zone_score > 2.0:
            signal = "SELL ZONE 4 CALL (Monitor)"
            risk_assessment = f"Active zone. Hermite adjustment: {z4_diff:.3f}"
        elif zone_score < -3.5:
            signal = "BUY SHARES (Zone -4 Expansion)"
            risk_assessment = "Maximum expansion. Reversal zone."

        results.append({
            'Ticker': ticker,
            'Price': round(S, 2),
            'Zone_Score': round(zone_score, 2),
            'Skew': round(current_skew, 2),
            'Kurtosis': round(current_kurt, 2),
            'Z4_Strike': round(K_zone4, 2),
            'BS_Delta_Z4': round(delta_std_z4, 3),
            'Hermite_Delta_Z4': round(delta_hermite_z4, 3),
            'Delta_Diff': round(z4_diff, 3),
            'Strategy': signal,
            'Risk_Assessment': risk_assessment,
            'Vol_%': round(sigma * 100, 1)
        })

    return pd.DataFrame(results).sort_values('Zone_Score', ascending=False)

def visualize_hermite_comparison(ticker, df, result_row, window=50, run_dir=None):
    """
    Visualize the difference between Standard and Hermite Delta across price ranges
    """
    df = df.copy()

    # Calculate Russell metrics
    df['Inertia_Line'] = df['Close'].rolling(window=window).mean()
    df['Pressure_Unit'] = df['Close'].rolling(window=window).std()
    df['Returns'] = df['Close'].pct_change()

    # Get wave shape
    rolling_returns = df['Returns'].rolling(window=window)
    current_skew = rolling_returns.skew().iloc[-1]
    current_kurt = rolling_returns.kurt().iloc[-1]

    if np.isnan(current_skew):
        current_skew = 0
    if np.isnan(current_kurt):
        current_kurt = 3

    # Calculate volatility
    sigma = df['Returns'].tail(window).std() * np.sqrt(252)

    # Create figure
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

    # Get key values
    S = result_row['Price']
    inertia = df['Inertia_Line'].iloc[-1]
    pressure = df['Pressure_Unit'].iloc[-1]
    z4_strike = result_row['Z4_Strike']

    # Plot 1: Price chart with zones
    ax1.plot(df.index, df['Close'], color='black', linewidth=1.5, label='Price')
    ax1.plot(df.index, df['Inertia_Line'], color='blue', linestyle='--', linewidth=2, alpha=0.7, label='Inertia Line')
    ax1.axhline(y=z4_strike, color='red', linestyle='--', linewidth=2, alpha=0.8, label=f'Zone 4: ${z4_strike:.2f}')
    ax1.scatter([df.index[-1]], [S], color='cyan', s=200, marker='o', edgecolors='black', linewidths=2, zorder=10)
    ax1.set_title(f'{ticker} - Price and Russell Zones', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Price ($)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Delta Surface Comparison
    # Create a range of strikes around current price
    strike_range = np.linspace(S * 0.8, S * 1.3, 100)
    T = 30 / 365.0
    r = 0.045

    deltas_bs = [norm.cdf((np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))) for K in strike_range]
    deltas_hermite = [calculate_hermite_delta(S, K, T, r, sigma, current_skew, current_kurt, 'call') for K in strike_range]

    ax2.plot(strike_range, deltas_bs, color='blue', linewidth=2, label='Black-Scholes Delta')
    ax2.plot(strike_range, deltas_hermite, color='red', linewidth=2, label='Hermite-Adjusted Delta')
    ax2.axvline(x=z4_strike, color='orange', linestyle='--', linewidth=1.5, alpha=0.7, label='Zone 4 Strike')
    ax2.axvline(x=S, color='green', linestyle='--', linewidth=1.5, alpha=0.7, label='Current Price')
    ax2.set_title('Delta Surface: Standard vs Hermite', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Strike Price ($)')
    ax2.set_ylabel('Delta')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Delta Difference (The Alpha)
    delta_diff = [h - b for h, b in zip(deltas_hermite, deltas_bs)]
    ax3.fill_between(strike_range, 0, delta_diff, where=np.array(delta_diff) > 0, color='red', alpha=0.3, label='Hermite > BS (Higher Risk)')
    ax3.fill_between(strike_range, 0, delta_diff, where=np.array(delta_diff) < 0, color='green', alpha=0.3, label='Hermite < BS (Lower Risk)')
    ax3.plot(strike_range, delta_diff, color='purple', linewidth=2)
    ax3.axhline(y=0, color='black', linewidth=1, linestyle='-', alpha=0.5)
    ax3.axvline(x=z4_strike, color='orange', linestyle='--', linewidth=1.5, alpha=0.7)
    ax3.set_title('Delta Difference (Hermite - Black-Scholes)', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Strike Price ($)')
    ax3.set_ylabel('Delta Difference')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Plot 4: Wave Shape Metrics
    wave_metrics = f"Wave Shape Analysis:\n\n"
    wave_metrics += f"Skewness: {current_skew:.3f}\n"
    wave_metrics += f"Kurtosis: {current_kurt:.3f}\n"
    wave_metrics += f"Excess Kurtosis: {current_kurt - 3:.3f}\n\n"
    wave_metrics += f"Zone 4 Delta Comparison:\n"
    wave_metrics += f"Black-Scholes: {result_row['BS_Delta_Z4']:.3f}\n"
    wave_metrics += f"Hermite-Adjusted: {result_row['Hermite_Delta_Z4']:.3f}\n"
    wave_metrics += f"Difference: {result_row['Delta_Diff']:.3f}\n\n"
    wave_metrics += f"Strategy: {result_row['Strategy']}\n\n"
    wave_metrics += f"Risk Assessment:\n{result_row['Risk_Assessment']}"

    ax4.text(0.1, 0.5, wave_metrics, fontsize=11, verticalalignment='center', 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), family='monospace')
    ax4.axis('off')
    ax4.set_title('Hermite Analysis Summary', fontsize=12, fontweight='bold')

    plt.tight_layout()
    run_dir = run_dir or create_run_dir("hermite_delta")
    filename = run_dir / f'russell_hermite_{ticker}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved Hermite analysis: {filename}")

def main():
    run_dir = create_run_dir("hermite_delta")

    print("\n" + "="*80)
    print("RUSSELL HERMITE-ADJUSTED DELTA SCREENER")
    print("Quantum Harmonic Oscillator Approach to Options Pricing")
    print("Bridging Walter Russell's Physics with Gram-Charlier Expansion")
    print(f"Run directory: {run_dir}")
    print("="*80 + "\n")

    # Import centralized ticker list
    from tickers import get_tickers
    tickers = get_tickers()

    print(f"Analyzing {len(tickers)} tickers: {', '.join(tickers)}\n")

    # Fetch data
    market_data = fetch_market_data(tickers, period='1y')

    if not market_data:
        print("\n✗ No data fetched. Please check your internet connection or ticker symbols.")
        return

    print(f"\nSuccessfully fetched data for {len(market_data)} tickers\n")

    # Run Hermite Screener
    print("Running Hermite-Russell Analysis...\n")
    results = run_hermite_russell_screener(market_data, window=50, days_to_expiration=30)

    if results.empty:
        print("No results generated.")
        return

    # Display results
    print("\n" + "="*80)
    print("HERMITE-ADJUSTED DELTA RESULTS")
    print("="*80)
    print(results.to_string(index=False))
    print("="*80 + "\n")

    # Save to CSV
    results_file = run_dir / 'russell_hermite_delta_results.csv'
    results.to_csv(results_file, index=False)
    print(f"✓ Saved results to: {results_file}\n")

    # Generate visualizations
    print("="*80)
    print("GENERATING HERMITE VISUALIZATIONS")
    print("="*80 + "\n")

    for _, row in results.iterrows():
        ticker = row['Ticker']
        if ticker in market_data:
            visualize_hermite_comparison(ticker, market_data[ticker], row, window=50, run_dir=run_dir)

    print()

    # Interpretation guide
    print("="*80)
    print("HERMITE INTERPRETATION GUIDE:")
    print("="*80)
    print("\n🔬 THE HERMITE BRIDGE:")
    print("  • Standard Black-Scholes assumes Normal Distribution (Flat Wave)")
    print("  • Hermite Expansion uses Quantum Harmonic Oscillator math")
    print("  • Accounts for Skewness (Wave Lean) and Kurtosis (Wave Peak Intensity)")
    print("\n📊 DELTA DIFFERENCE ANALYSIS:")
    print("  • Positive Diff (Hermite > BS): Fat tail risk detected")
    print("    → Price more likely to stay high or break out")
    print("    → AVOID selling calls at this strike")
    print("  • Negative Diff (Hermite < BS): Mean reversion confirmed")
    print("    → Price pressure is overextended")
    print("    → SAFE to sell calls - Hermite validates Russell Zone 4")
    print("  • Near-Zero Diff: Normal distribution assumption valid")
    print("\n🌊 WAVE SHAPE METRICS:")
    print("  • Skewness > 0: Centrifugal lean (upward bias)")
    print("  • Skewness < 0: Centripetal lean (downward bias)")
    print("  • Excess Kurtosis > 0: Fat tails (Zone 4 breakout risk)")
    print("  • Excess Kurtosis < 0: Thin tails (mean reversion likely)")
    print("\n⚡ THE ALPHA:")
    print("  • The difference between models reveals hidden risk")
    print("  • Hermite 'sees' the pressure that Black-Scholes ignores")
    print("  • Use this to validate or override standard Russell signals")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()