"""
RUSSELL SHADOW WARP ANALYZER
Based on "Shadow-Induced Warps in Protoplanetary Disks" (arXiv:2511.11358)

Applies hydrodynamic warp theory to volatility surface analysis:
- Fourier-Hermite modal decomposition (m=0,1,2 azimuthal, n=0,1,2 vertical)
- Detects "thermal forcing" (order flow asymmetry) causing IV skew warps
- Identifies "nozzle shocks" (gamma squeeze zones)
- Measures "cooling time" (mean reversion speed)
"""

import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from scipy.signal import hilbert
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from run_utils import create_run_dir
from russell_shadow_warp_vortex import analyze_vortex_dynamics, visualize_vortex_field

def fetch_market_data(tickers, period='1y'):
    """Fetch historical market data"""
    market_data = {}
    for ticker in tickers:
        try:
            df = yf.download(ticker, period=period, progress=False)
            if df is not None and len(df) > 0:
                # Flatten multi-level columns if present
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                market_data[ticker] = df
        except:
            pass
    return market_data

def calculate_hermite_modes(df, window=50):
    """
    Decompose price action into Fourier-Hermite modes

    Modal Interpretation:
    - n=0 (Breathing): Overall volatility expansion/contraction
    - n=1 (Bending): Directional skew/trend changes (THE KEY MODE)
    - n=2 (Twisting): Higher-order nonlinear distortions

    Returns DataFrame with modal amplitudes
    """
    df = df.copy()

    # Ensure Close is a Series (handle yfinance multi-level columns)
    if isinstance(df['Close'], pd.DataFrame):
        df['Close'] = df['Close'].iloc[:, 0]

    close_series = df['Close'].squeeze()

    df['Returns'] = close_series.pct_change()
    df['LogReturns'] = np.log(close_series / close_series.shift(1))

    # Calculate rolling statistics (the "thermal profile")
    mean_series = close_series.rolling(window).mean()
    std_series = close_series.rolling(window).std()

    df['Mean'] = mean_series
    df['Std'] = std_series
    df['Normalized'] = (close_series - mean_series) / (std_series + 1e-10)

    # Hermite polynomial basis (orthogonal decomposition)
    z = df['Normalized'].values

    # Mode n=0: Breathing (just the normalized price itself)
    df['Mode_n0'] = z

    # Mode n=1: Bending (H₁(z) = z)
    df['Mode_n1'] = z * (z**2 - 1)

    # Mode n=2: Twisting (H₂(z) = z² - 1)
    df['Mode_n2'] = z * (z**4 - 6*z**2 + 3)

    # Calculate modal energies (RMS over window)
    df['Energy_n0'] = df['Mode_n0'].rolling(window).std()
    df['Energy_n1'] = df['Mode_n1'].rolling(window).std()
    df['Energy_n2'] = df['Mode_n2'].rolling(window).std()

    # Bending-to-Breathing ratio (the key diagnostic!)
    df['Bending_Ratio'] = df['Energy_n1'] / (df['Energy_n0'] + 1e-10)

    return df

def detect_shadow_events(df, threshold=1.5):
    """
    Detect "shadow" events (information asymmetry causing thermal forcing)

    Shadow Signature:
    - Sudden increase in Bending Mode (n=1) energy
    - Price compression into narrow range (low volatility)
    - Followed by rapid "warp" (trend change)
    
    ENHANCED with Bakry–Émery marginally trapped surface detection
    """
    df = df.copy()

    # Ensure Close is a Series
    close_series = df['Close'].squeeze() if isinstance(df['Close'], pd.DataFrame) else df['Close']

    # Shadow Detection: High bending ratio + low breathing
    df['Shadow_Signal'] = (df['Bending_Ratio'] > threshold) & (df['Energy_n0'] < df['Energy_n0'].rolling(50).mean())

    # Identify shadow events (consecutive True values)
    df['Shadow_Duration'] = df['Shadow_Signal'].astype(int).groupby((df['Shadow_Signal'] != df['Shadow_Signal'].shift()).cumsum()).cumsum()

    # Warp Detection: Large price move after shadow
    df['Price_Change_5d'] = close_series.pct_change(5)
    df['Warp_Occurred'] = (df['Shadow_Duration'].shift(5) > 3) & (abs(df['Price_Change_5d']) > 0.05)
    
    # BAKRY–ÉMERY ENHANCEMENT: Marginally trapped surface detection
    # Calculate drift (weight function f)
    returns = close_series.pct_change()
    drift = returns.rolling(20).mean()
    
    # Null expansion θ_f = volume expansion - drift correction
    volume_expansion = df['Volume'].pct_change()
    theta_f = volume_expansion - drift
    
    # Marginally trapped: θ_f ≈ 0 (critical event horizon)
    df['Marginally_Trapped_BE'] = np.abs(theta_f) < 0.02
    
    # Enhanced shadow detection: Shadow + marginally trapped = HIGH RISK
    df['Shadow_Signal_Enhanced'] = df['Shadow_Signal'] & df['Marginally_Trapped_BE']

    return df

def calculate_nozzle_shocks(df, window=20):
    """
    Identify "nozzle shocks" (gamma squeeze zones)

    Shock Signature:
    - Vertical compression (low volatility)
    - Followed by rapid expansion (high volume + price move)
    - Creates high "accretion rate" (α >> 1)
    """
    df = df.copy()

    # Ensure Volume is a Series (handle yfinance multi-level columns)
    if isinstance(df['Volume'], pd.DataFrame):
        df['Volume'] = df['Volume'].iloc[:, 0]

    volume_series = df['Volume'].squeeze()
    close_series = df['Close'].squeeze() if isinstance(df['Close'], pd.DataFrame) else df['Close']

    # Volume-weighted price momentum (proxy for "accretion")
    volume_ma = volume_series.rolling(window).mean()
    df['Volume_MA'] = volume_ma
    df['Vol_Ratio'] = volume_series / (volume_ma + 1e-10)
    df['Momentum'] = close_series.pct_change(5)

    # Accretion Rate (α): Volume * |Momentum|
    df['Accretion_Alpha'] = df['Vol_Ratio'] * abs(df['Momentum']) * 100

    # Shock Detection: α > 1 (high accretion)
    df['Shock_Event'] = df['Accretion_Alpha'] > 1.0

    # Classify shock strength
    df['Shock_Strength'] = pd.cut(df['Accretion_Alpha'], 
                                   bins=[0, 0.5, 1.0, 2.0, np.inf],
                                   labels=['None', 'Weak', 'Moderate', 'Strong'])

    return df

def estimate_cooling_time(df, window=50):
    """
    Estimate "cooling time" (mean reversion speed)

    Fast Cooling = High volatility asset (crypto, meme stocks)
    Slow Cooling = Low volatility asset (blue chips, utilities)

    Uses autocorrelation decay to measure reversion speed
    """
    df = df.copy()

    # Initialize cooling time column with NaN
    df['Cooling_Time'] = np.nan

    # Calculate autocorrelation of returns
    returns = df['Returns'].values

    for i in range(window, len(returns)):
        if not np.isnan(returns[i-window:i]).any():
            segment = returns[i-window:i]
            autocorr = np.correlate(segment - segment.mean(), segment - segment.mean(), mode='full')
            autocorr = autocorr[len(autocorr)//2:]
            autocorr = autocorr / autocorr[0]

            # Find lag where autocorr drops below 0.5 (half-life)
            try:
                cooling_lag = np.where(autocorr < 0.5)[0][0]
            except:
                cooling_lag = window

            df.loc[df.index[i], 'Cooling_Time'] = cooling_lag

    return df

def analyze_shadow_side(df, window=20):
    """
    Determines Shadow Location via 'Temperature Antisymmetry'
    Based on Zhang et al. (2025) arXiv:2511.11358

    Physics Principle:
    - Shadow = Suppressed Volatility (Cold Region)
    - Illuminated = Active Volatility (Hot Region)
    - Disk aligns toward shadow (path of least resistance)

    Market Translation:
    - Shadow on Bids (Buy Wall) -> Downside cooled -> BULLISH WARP
    - Shadow on Asks (Sell Wall) -> Upside cooled -> BEARISH WARP
    """
    returns = df['Returns'].dropna()

    # Separate upside vs downside returns
    upside_returns = returns[returns > 0].tail(window)
    downside_returns = returns[returns < 0].tail(window)

    # Calculate "Temperature" (Volatility) of each side
    temp_upside = upside_returns.std()
    temp_downside = abs(downside_returns.std())

    # Shadow Asymmetry Ratio
    # Ratio > 1.0: Upside is Hotter (Shadow on Bids/Downside) -> BULLISH
    # Ratio < 1.0: Downside is Hotter (Shadow on Asks/Upside) -> BEARISH
    shadow_asymmetry = temp_upside / (temp_downside + 1e-9)

    if shadow_asymmetry > 1.1:
        direction = "BULLISH"
        confidence = min((shadow_asymmetry - 1.0) * 100, 100)
        desc = "Shadow on BIDS (Downside Cooled)"
        emoji = "🚀"
    elif shadow_asymmetry < 0.9:
        direction = "BEARISH" 
        confidence = min((1.0 - shadow_asymmetry) * 100, 100)
        desc = "Shadow on ASKS (Upside Cooled)"
        emoji = "📉"
    else:
        direction = "NEUTRAL"
        confidence = max(0, 100 - abs(shadow_asymmetry - 1.0) * 100)
        desc = "Symmetric Temperature"
        emoji = "⚖️"

    return {
        'Direction': direction,
        'Confidence': confidence,
        'Shadow_Side': desc,
        'Asymmetry_Ratio': shadow_asymmetry,
        'Temp_Upside': temp_upside,
        'Temp_Downside': temp_downside,
        'Emoji': emoji
    }

def analyze_shadow_direction(ticker, df):
    """
    Analyze the likely direction of a shadow-induced warp

    PRIMARY METHOD: Shadow Localization (Temperature Antisymmetry)
    SECONDARY FACTORS: Price position, momentum, volume flow

    Based on arXiv:2511.11358 - "Alignment Rule": 
    Inner disk tilts toward alignment with the shadow
    """
    current_idx = -1
    close_series = df['Close'].squeeze() if isinstance(df['Close'], pd.DataFrame) else df['Close']

    # PRIMARY: Shadow Side Detection (Physics-Based)
    shadow_analysis = analyze_shadow_side(df, window=20)
    primary_direction = shadow_analysis['Direction']
    primary_confidence = shadow_analysis['Confidence']

    # SECONDARY FACTORS (for confidence adjustment)

    # 1. Price Position Analysis
    ma_50 = df['Mean'].iloc[current_idx]
    current_price = close_series.iloc[current_idx]
    recent_high = close_series.iloc[-20:].max()
    recent_low = close_series.iloc[-20:].min()

    price_range = recent_high - recent_low
    price_position = (current_price - recent_low) / (price_range + 1e-10)

    if price_position > 0.7:
        position_bias = "At RESISTANCE (bearish compression)"
        position_agreement = -1 if primary_direction == "BULLISH" else 1
    elif price_position < 0.3:
        position_bias = "At SUPPORT (bullish compression)"
        position_agreement = 1 if primary_direction == "BULLISH" else -1
    else:
        position_bias = "MID-RANGE (neutral)"
        position_agreement = 0

    # 2. Volume Flow Analysis
    price_momentum_5d = close_series.pct_change(5).iloc[current_idx]
    accretion = df['Accretion_Alpha'].iloc[current_idx]

    if accretion > 1.0:
        if price_momentum_5d > 0:
            volume_flow = "BUYING PRESSURE"
            volume_agreement = 1 if primary_direction == "BULLISH" else -1
        else:
            volume_flow = "SELLING PRESSURE"
            volume_agreement = 1 if primary_direction == "BEARISH" else -1
    else:
        volume_flow = "LOW VOLUME"
        volume_agreement = 0

    # 3. Recent Momentum
    shadow_duration = int(df['Shadow_Duration'].iloc[current_idx])
    if shadow_duration > 5:
        shadow_start_idx = current_idx - shadow_duration
        shadow_price_change = (current_price - close_series.iloc[shadow_start_idx]) / close_series.iloc[shadow_start_idx]
        if shadow_price_change > 0.02:
            momentum_bias = "ASCENDING (bullish compression)"
            momentum_agreement = 1 if primary_direction == "BULLISH" else -1
        elif shadow_price_change < -0.02:
            momentum_bias = "DESCENDING (bearish compression)"
            momentum_agreement = 1 if primary_direction == "BEARISH" else -1
        else:
            momentum_bias = "SIDEWAYS"
            momentum_agreement = 0
    else:
        momentum_bias = "N/A"
        momentum_agreement = 0

    # Adjust Confidence Based on Agreement
    agreement_score = position_agreement + volume_agreement + momentum_agreement
    confidence_adjustment = agreement_score * 5  # ±5% per agreeing factor
    final_confidence = np.clip(primary_confidence + confidence_adjustment, 0, 100)

    # Determine Final Direction
    if primary_direction == "BULLISH":
        predicted_direction = "UPWARD BREAKOUT"
        directional_emoji = "🚀"
    elif primary_direction == "BEARISH":
        predicted_direction = "DOWNWARD BREAKDOWN"
        directional_emoji = "📉"
    else:
        predicted_direction = "NEUTRAL (Symmetric Flow)"
        directional_emoji = "⚖️"

    directional_analysis = {
        'Predicted_Direction': predicted_direction,
        'Confidence_Pct': final_confidence,
        'Shadow_Localization': shadow_analysis['Shadow_Side'],
        'Asymmetry_Ratio': f"{shadow_analysis['Asymmetry_Ratio']:.2f}",
        'Temp_Upside_Vol': f"{shadow_analysis['Temp_Upside']:.4f}",
        'Temp_Downside_Vol': f"{shadow_analysis['Temp_Downside']:.4f}",
        'Price_Position': position_bias,
        'Volume_Flow': volume_flow,
        'Momentum': momentum_bias,
        'Agreement_Score': f"{agreement_score}/3",
        'Directional_Emoji': directional_emoji
    }

    return directional_analysis

def analyze_warp_dynamics(ticker, df):
    """
    Complete shadow-warp analysis for a single ticker
    """
    # Calculate all metrics
    df = calculate_hermite_modes(df, window=50)
    df = detect_shadow_events(df, threshold=1.5)
    df = calculate_nozzle_shocks(df, window=20)
    df = estimate_cooling_time(df, window=50)

    # Current state
    current_idx = -1
    current_price = df['Close'].iloc[current_idx]
    current_bending = df['Bending_Ratio'].iloc[current_idx]
    current_shadow = df['Shadow_Signal'].iloc[current_idx]
    current_accretion = df['Accretion_Alpha'].iloc[current_idx]
    current_cooling = df['Cooling_Time'].iloc[current_idx]

    # Historical warp events
    warp_events = df[df['Warp_Occurred']].copy()
    num_warps = len(warp_events)

    # Shadow events (ongoing)
    shadow_active = df['Shadow_Duration'].iloc[current_idx] > 0
    shadow_days = df['Shadow_Duration'].iloc[current_idx] if shadow_active else 0

    # Shock events
    recent_shocks = df['Shock_Event'].iloc[-20:].sum()

    # Directional Analysis (always calculate)
    directional_analysis = analyze_shadow_direction(ticker, df)

    # Warp timing prediction (NEW)
    warp_eta_days = None
    if shadow_active and current_bending > 1.5:
        # Estimate time to warp based on bending ratio acceleration
        bending_velocity = df['Bending_Ratio'].diff().iloc[-10:].mean()
        if bending_velocity > 0.1:
            # Accelerating toward critical threshold (3.0)
            days_to_critical = (3.0 - current_bending) / bending_velocity
            warp_eta_days = max(1, int(days_to_critical))
        else:
            warp_eta_days = shadow_days  # Use shadow duration as proxy
    
    # Trading interpretation
    if shadow_active and current_bending > 2.0:
        status = "⚠️ SHADOW ACTIVE - WARP IMMINENT"
        if warp_eta_days:
            status += f" (ETA: {warp_eta_days} days)"
        action = "AVOID selling calls - High risk of trend reversal"
        risk = "HIGH"
    elif current_accretion > 1.5:
        status = "💥 NOZZLE SHOCK DETECTED"
        action = "High gamma squeeze risk - Hedge delta exposure"
        risk = "HIGH"
    elif current_cooling > 30:
        status = "❄️ SLOW COOLING - STABLE DISK"
        action = "Safe for covered calls - Low warp risk"
        risk = "LOW"
    elif current_bending < 0.5:
        status = "✅ FLAT DISK - SYMMETRIC FLOW"
        action = "Ideal for theta strategies - No thermal forcing"
        risk = "LOW"
    else:
        status = "📊 NORMAL DYNAMICS"
        action = "Standard risk management"
        risk = "MEDIUM"

    result = {
        'Ticker': ticker,
        'Price': current_price,
        'Bending_Ratio': current_bending,
        'Shadow_Active': shadow_active,
        'Shadow_Duration_Days': shadow_days,
        'Warp_ETA_Days': warp_eta_days if warp_eta_days else 0,
        'Accretion_Alpha': current_accretion,
        'Cooling_Time_Days': current_cooling,
        'Historical_Warps': num_warps,
        'Recent_Shocks_20d': recent_shocks,
        'Status': status,
        'Action': action,
        'Risk': risk,
        'Directional_Analysis': directional_analysis
    }

    return result, df

def visualize_warp_analysis(ticker, df, result, run_dir=None):
    """
    Create comprehensive warp analysis visualization (2D)
    """
    fig = plt.figure(figsize=(16, 10), facecolor='black')
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

    # Plot 1: Price with Shadow Events
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_facecolor('black')
    ax1.plot(df.index, df['Close'], color='cyan', linewidth=2, label='Price', zorder=5)

    # Highlight shadow events
    shadow_zones = df[df['Shadow_Signal']]
    if len(shadow_zones) > 0:
        ax1.scatter(shadow_zones.index, shadow_zones['Close'], 
                   color='purple', s=50, alpha=0.6, label='Shadow Events', zorder=10)

    # Highlight warp events
    warp_zones = df[df['Warp_Occurred']]
    if len(warp_zones) > 0:
        ax1.scatter(warp_zones.index, warp_zones['Close'], 
                   color='red', s=100, marker='X', label='Warp Events', zorder=15)

    ax1.set_title(f'{ticker} - Shadow-Induced Warp Analysis\n{result["Status"]}',
                 fontsize=14, fontweight='bold', color='white')
    ax1.set_ylabel('Price ($)', fontsize=12, color='white')
    ax1.legend(loc='upper left', facecolor='black', edgecolor='white', labelcolor='white')
    ax1.grid(True, alpha=0.3, color='gray')
    ax1.tick_params(colors='white')

    # Plot 2: Modal Decomposition (The Key Innovation!)
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_facecolor('black')
    ax2.plot(df.index, df['Energy_n0'], color='blue', linewidth=2, label='n=0 (Breathing)', alpha=0.7)
    ax2.plot(df.index, df['Energy_n1'], color='orange', linewidth=2, label='n=1 (Bending)', alpha=0.7)
    ax2.plot(df.index, df['Energy_n2'], color='green', linewidth=2, label='n=2 (Twisting)', alpha=0.7)

    ax2.set_title('Hermite Modal Energy', fontsize=12, fontweight='bold', color='white')
    ax2.set_ylabel('Energy', fontsize=12, color='white')
    ax2.legend(facecolor='black', edgecolor='white', labelcolor='white')
    ax2.grid(True, alpha=0.3, color='gray')
    ax2.tick_params(colors='white')

    # Plot 3: Bending Ratio (Warp Indicator)
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_facecolor('black')
    ax3.plot(df.index, df['Bending_Ratio'], color='purple', linewidth=2)
    ax3.axhline(1.5, color='yellow', linestyle='--', alpha=0.7, label='Shadow Threshold')
    ax3.axhline(2.0, color='red', linestyle='--', alpha=0.7, label='Warp Threshold')

    ax3.set_title('Bending-to-Breathing Ratio', fontsize=12, fontweight='bold', color='white')
    ax3.set_ylabel('Ratio', fontsize=12, color='white')
    ax3.legend(facecolor='black', edgecolor='white', labelcolor='white')
    ax3.grid(True, alpha=0.3, color='gray')
    ax3.tick_params(colors='white')

    # Plot 4: Nozzle Shocks (Accretion Rate)
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.set_facecolor('black')
    ax4.plot(df.index, df['Accretion_Alpha'], color='red', linewidth=2)
    ax4.axhline(1.0, color='yellow', linestyle='--', alpha=0.7, label='α = 1 (Shock Threshold)')

    shock_zones = df[df['Shock_Event']]
    if len(shock_zones) > 0:
        ax4.scatter(shock_zones.index, shock_zones['Accretion_Alpha'], 
                   color='orange', s=50, alpha=0.8, label='Shock Events', zorder=10)

    ax4.set_title('Accretion Rate (α) - Nozzle Shocks', fontsize=12, fontweight='bold', color='white')
    ax4.set_ylabel('α', fontsize=12, color='white')
    ax4.legend(facecolor='black', edgecolor='white', labelcolor='white')
    ax4.grid(True, alpha=0.3, color='gray')
    ax4.tick_params(colors='white')

    # Plot 5: Cooling Time
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.set_facecolor('black')
    ax5.plot(df.index, df['Cooling_Time'], color='cyan', linewidth=2)
    ax5.axhline(30, color='green', linestyle='--', alpha=0.7, label='Slow Cooling (Safe)')
    ax5.axhline(10, color='red', linestyle='--', alpha=0.7, label='Fast Cooling (Risky)')

    ax5.set_title('Cooling Time (Mean Reversion Speed)', fontsize=12, fontweight='bold', color='white')
    ax5.set_ylabel('Days', fontsize=12, color='white')
    ax5.legend(facecolor='black', edgecolor='white', labelcolor='white')
    ax5.grid(True, alpha=0.3, color='gray')
    ax5.tick_params(colors='white')

    plt.tight_layout()
    run_dir = run_dir or create_run_dir("shadow_warp")
    filename = run_dir / f'russell_shadow_warp_{ticker}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='black')
    plt.close()
    print(f"✓ Saved: {filename}")

def visualize_warp_3d(ticker, df, result, run_dir=None):
    """
    Create 3D warp landscape visualization
    Shows the modal energy "warping" out of the price plane
    """
    from mpl_toolkits.mplot3d import Axes3D

    fig = plt.figure(figsize=(16, 12), facecolor='black')

    # Prepare data (use last 100 days for clarity)
    plot_df = df.iloc[-100:].copy()
    time_idx = np.arange(len(plot_df))

    close_series = plot_df['Close'].squeeze() if isinstance(plot_df['Close'], pd.DataFrame) else plot_df['Close']
    price_normalized = (close_series - close_series.min()) / (close_series.max() - close_series.min())

    # Main 3D Plot: Warp Landscape
    ax1 = fig.add_subplot(221, projection='3d', facecolor='black')

    # Plot price trajectory as base plane
    ax1.plot(time_idx, price_normalized, 0, color='cyan', linewidth=3, label='Price Path', zorder=5)

    # Plot modal energies as "warp surfaces"
    ax1.plot(time_idx, price_normalized, plot_df['Energy_n0'].values, 
             color='blue', linewidth=2, alpha=0.7, label='n=0 (Breathing)')
    ax1.plot(time_idx, price_normalized, plot_df['Energy_n1'].values, 
             color='orange', linewidth=2, alpha=0.7, label='n=1 (Bending)')
    ax1.plot(time_idx, price_normalized, plot_df['Energy_n2'].values, 
             color='green', linewidth=2, alpha=0.7, label='n=2 (Twisting)')

    # Highlight shadow events in 3D
    shadow_zones = plot_df[plot_df['Shadow_Signal']]
    if len(shadow_zones) > 0:
        shadow_idx = [i for i, idx in enumerate(plot_df.index) if idx in shadow_zones.index]
        shadow_prices = price_normalized.iloc[shadow_idx].values
        shadow_energies = plot_df['Energy_n1'].iloc[shadow_idx].values
        ax1.scatter(shadow_idx, shadow_prices, shadow_energies, 
                   color='purple', s=100, marker='o', label='Shadow Events', zorder=10)

    # Highlight warp events
    warp_zones = plot_df[plot_df['Warp_Occurred']]
    if len(warp_zones) > 0:
        warp_idx = [i for i, idx in enumerate(plot_df.index) if idx in warp_zones.index]
        warp_prices = price_normalized.iloc[warp_idx].values
        warp_energies = plot_df['Energy_n1'].iloc[warp_idx].values
        ax1.scatter(warp_idx, warp_prices, warp_energies, 
                   color='red', s=150, marker='X', label='Warp Events', zorder=15)

    ax1.set_xlabel('Time (Days)', fontsize=10, color='white')
    ax1.set_ylabel('Price (Normalized)', fontsize=10, color='white')
    ax1.set_zlabel('Modal Energy', fontsize=10, color='white')
    ax1.set_title(f'{ticker} - 3D Warp Landscape\n"Bending Mode" Rising = Warp Imminent', 
                  fontsize=12, fontweight='bold', color='white', pad=20)
    ax1.legend(loc='upper left', facecolor='black', edgecolor='white', labelcolor='white', fontsize=8)
    ax1.tick_params(colors='white')
    ax1.xaxis.pane.fill = False
    ax1.yaxis.pane.fill = False
    ax1.zaxis.pane.fill = False
    ax1.grid(True, alpha=0.3, color='gray')

    # Secondary 3D Plot: Bending Ratio Surface
    ax2 = fig.add_subplot(222, projection='3d', facecolor='black')

    # Create a surface showing how bending ratio evolves with price
    ax2.plot(time_idx, price_normalized, plot_df['Bending_Ratio'].values,
             color='purple', linewidth=3, label='Bending Ratio', zorder=5)

    # Add threshold planes
    threshold_y = np.linspace(price_normalized.min(), price_normalized.max(), 10)
    threshold_x = np.linspace(0, len(time_idx)-1, 10)
    X_thresh, Y_thresh = np.meshgrid(threshold_x, threshold_y)
    Z_shadow = np.ones_like(X_thresh) * 1.5
    Z_warp = np.ones_like(X_thresh) * 2.0

    ax2.plot_surface(X_thresh, Y_thresh, Z_shadow, alpha=0.2, color='yellow', label='Shadow Threshold')
    ax2.plot_surface(X_thresh, Y_thresh, Z_warp, alpha=0.2, color='red', label='Warp Threshold')

    ax2.set_xlabel('Time (Days)', fontsize=10, color='white')
    ax2.set_ylabel('Price (Normalized)', fontsize=10, color='white')
    ax2.set_zlabel('Bending Ratio', fontsize=10, color='white')
    ax2.set_title(f'Bending-to-Breathing Ratio Surface\nCrossing Threshold Planes = Warning', 
                  fontsize=12, fontweight='bold', color='white', pad=20)
    ax2.tick_params(colors='white')
    ax2.xaxis.pane.fill = False
    ax2.yaxis.pane.fill = False
    ax2.zaxis.pane.fill = False
    ax2.grid(True, alpha=0.3, color='gray')

    # 3D Accretion Flow (Nozzle Shocks)
    ax3 = fig.add_subplot(223, projection='3d', facecolor='black')

    ax3.plot(time_idx, price_normalized, plot_df['Accretion_Alpha'].values,
             color='red', linewidth=3, label='Accretion α', zorder=5)

    # Highlight shock events
    shock_zones = plot_df[plot_df['Shock_Event']]
    if len(shock_zones) > 0:
        shock_idx = [i for i, idx in enumerate(plot_df.index) if idx in shock_zones.index]
        shock_prices = price_normalized.iloc[shock_idx].values
        shock_alphas = plot_df['Accretion_Alpha'].iloc[shock_idx].values
        ax3.scatter(shock_idx, shock_prices, shock_alphas,
                   color='orange', s=100, marker='o', label='Shock Events', zorder=10)

    # Shock threshold plane
    Z_shock_thresh = np.ones_like(X_thresh) * 1.0
    ax3.plot_surface(X_thresh, Y_thresh, Z_shock_thresh, alpha=0.2, color='yellow')

    ax3.set_xlabel('Time (Days)', fontsize=10, color='white')
    ax3.set_ylabel('Price (Normalized)', fontsize=10, color='white')
    ax3.set_zlabel('Accretion α', fontsize=10, color='white')
    ax3.set_title(f'Accretion Flow (Nozzle Shocks)\nα > 1.0 = Gamma Squeeze Risk', 
                  fontsize=12, fontweight='bold', color='white', pad=20)
    ax3.legend(loc='upper left', facecolor='black', edgecolor='white', labelcolor='white', fontsize=8)
    ax3.tick_params(colors='white')
    ax3.xaxis.pane.fill = False
    ax3.yaxis.pane.fill = False
    ax3.zaxis.pane.fill = False
    ax3.grid(True, alpha=0.3, color='gray')

    # Temperature Asymmetry 3D (Shadow Localization)
    ax4 = fig.add_subplot(224, projection='3d', facecolor='black')

    # Calculate rolling temperature asymmetry
    window = 20
    temp_asymmetry = []
    for i in range(len(plot_df)):
        if i < window:
            temp_asymmetry.append(1.0)
        else:
            returns = plot_df['Returns'].iloc[i-window:i].dropna()
            upside = returns[returns > 0].std()
            downside = abs(returns[returns < 0].std())
            ratio = upside / (downside + 1e-9)
            temp_asymmetry.append(ratio)

    ax4.plot(time_idx, price_normalized, temp_asymmetry,
             color='cyan', linewidth=3, label='Temperature Asymmetry', zorder=5)

    # Bullish/Bearish threshold planes
    Z_bullish = np.ones_like(X_thresh) * 1.1
    Z_bearish = np.ones_like(X_thresh) * 0.9
    ax4.plot_surface(X_thresh, Y_thresh, Z_bullish, alpha=0.2, color='green', label='Bullish')
    ax4.plot_surface(X_thresh, Y_thresh, Z_bearish, alpha=0.2, color='red', label='Bearish')

    ax4.set_xlabel('Time (Days)', fontsize=10, color='white')
    ax4.set_ylabel('Price (Normalized)', fontsize=10, color='white')
    ax4.set_zlabel('Asymmetry Ratio', fontsize=10, color='white')
    ax4.set_title(f'Shadow Localization (Temperature Asymmetry)\n> 1.1 = Bullish, < 0.9 = Bearish', 
                  fontsize=12, fontweight='bold', color='white', pad=20)
    ax4.tick_params(colors='white')
    ax4.xaxis.pane.fill = False
    ax4.yaxis.pane.fill = False
    ax4.zaxis.pane.fill = False
    ax4.grid(True, alpha=0.3, color='gray')

    plt.suptitle(f'{ticker} - 3D SHADOW WARP ANALYSIS\n{result["Status"]}',
                 fontsize=16, fontweight='bold', color='white', y=0.98)

    plt.tight_layout()
    run_dir = run_dir or create_run_dir("shadow_warp")
    filename = run_dir / f'russell_shadow_warp_3D_{ticker}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='black')
    plt.close()
    print(f"✓ Saved 3D: {filename}")

def main():
    run_dir = create_run_dir("shadow_warp")

    print("\n" + "="*80)
    print("RUSSELL SHADOW WARP ANALYZER")
    print("Based on arXiv:2511.11358 - Shadow-Induced Warps in Protoplanetary Disks")
    print("Fourier-Hermite Modal Decomposition for Volatility Surface Analysis")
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

    print(f"Successfully fetched data for {len(market_data)} tickers\n")

    results = []

    # Analyze each ticker
    for ticker, df in market_data.items():
        print(f"\n{'='*60}")
        print(f"{ticker} - Shadow Warp Analysis")
        print('='*60)

        result, df_analyzed = analyze_warp_dynamics(ticker, df)
        results.append(result)

        # Print summary
        print(f"\nCurrent State:")
        print(f"  Price: ${result['Price']:.2f}")
        print(f"  Bending Ratio: {result['Bending_Ratio']:.2f}")
        print(f"  Shadow Active: {result['Shadow_Active']} (Duration: {result['Shadow_Duration_Days']:.0f} days)")
        print(f"  Accretion α: {result['Accretion_Alpha']:.2f}")
        print(f"  Cooling Time: {result['Cooling_Time_Days']:.1f} days")
        print(f"  Historical Warps: {result['Historical_Warps']}")
        print(f"  Recent Shocks (20d): {result['Recent_Shocks_20d']}")

        print(f"\n{result['Status']}")
        print(f"Action: {result['Action']}")
        print(f"Risk Level: {result['Risk']}")

        # Print directional analysis (always shown)
        print(f"\n{'-'*60}")
        print("DIRECTIONAL WARP ANALYSIS (Shadow Localization):")
        print('-'*60)
        da = result['Directional_Analysis']
        print(f"  {da['Directional_Emoji']} Predicted Direction: {da['Predicted_Direction']}")
        print(f"  Confidence: {da['Confidence_Pct']:.0f}%")
        print(f"\n  PRIMARY (Temperature Antisymmetry):")
        print(f"    • Shadow Location: {da['Shadow_Localization']}")
        print(f"    • Asymmetry Ratio: {da['Asymmetry_Ratio']}")
        print(f"    • Upside Volatility: {da['Temp_Upside_Vol']}")
        print(f"    • Downside Volatility: {da['Temp_Downside_Vol']}")
        print(f"\n  SECONDARY (Confirmation Factors):")
        print(f"    • Price Position: {da['Price_Position']}")
        print(f"    • Volume Flow: {da['Volume_Flow']}")
        print(f"    • Momentum: {da['Momentum']}")
        print(f"    • Agreement Score: {da['Agreement_Score']}")
        print('-'*60)

        # Generate visualizations (both 2D and 3D)
        visualize_warp_analysis(ticker, df_analyzed, result, run_dir=run_dir)
        visualize_warp_3d(ticker, df_analyzed, result, run_dir=run_dir)
        
        # Add vortex analysis
        vortex_result = analyze_vortex_dynamics(ticker, df_analyzed)
        visualize_vortex_field(ticker, df_analyzed, run_dir=run_dir)
        print(f"\n  Vortex Analysis:")
        print(f"    Winding Number: {vortex_result['Current_Winding']:.2f}")
        print(f"    Vortex Active: {vortex_result['Vortex_Active']}")
        print(f"    Interpretation: {vortex_result['Interpretation']}")

    # Create results DataFrame
    results_df = pd.DataFrame(results)
    results_file = run_dir / 'russell_shadow_warp_results.csv'
    results_df.to_csv(results_file, index=False)
    print(f"\n✓ Results saved to: {results_file}")
    print(f"✓ Generated {len(results)} tickers × 2 visualizations (2D + 3D) = {len(results)*2} total images\n")

    # Summary statistics
    print("\n" + "="*80)
    print("WARP DYNAMICS SUMMARY")
    print("="*80 + "\n")

    print(results_df[['Ticker', 'Bending_Ratio', 'Shadow_Active', 'Accretion_Alpha', 
                      'Cooling_Time_Days', 'Risk']].to_string(index=False))

    # Interpretation Guide
    print("\n" + "="*80)
    print("INTERPRETATION GUIDE:")
    print("="*80)

    print("\n🌀 MODAL DECOMPOSITION:")
    print("  • n=0 (Breathing): Overall volatility expansion/contraction")
    print("  • n=1 (Bending): Directional skew changes - KEY WARP INDICATOR")
    print("  • n=2 (Twisting): Higher-order nonlinear distortions")

    print("\n🌑 SHADOW LOCALIZATION (Directional Prediction):")
    print("  • Shadow = Suppressed Volatility (Temperature Antisymmetry)")
    print("  • Asymmetry Ratio > 1.1: Shadow on BIDS -> BULLISH 🚀")
    print("  • Asymmetry Ratio < 0.9: Shadow on ASKS -> BEARISH 📉")
    print("  • Disk aligns toward shadow (path of least resistance)")
    print("  • Based on Zhang et al. (2025) Alignment Rule")
    print("  • AVOID selling calls during active shadows")

    print("\n💥 NOZZLE SHOCKS:")
    print("  • High accretion rate (α > 1)")
    print("  • Gamma squeeze zones")
    print("  • Rapid price dislocations through thin liquidity")
    print("  • HEDGE delta exposure during shocks")

    print("\n❄️ COOLING TIME:")
    print("  • Fast Cooling (<10 days): Volatile, risky for theta")
    print("  • Slow Cooling (>30 days): Stable, safe for covered calls")
    print("  • Measures mean reversion speed")

    print("\n🎯 TRADING RULES:")
    print("  1. Only sell calls when Bending Ratio < 1.0 (flat disk)")
    print("  2. Exit positions during shadow events (warp imminent)")
    print("  3. Avoid fast-cooling assets (<10 days)")
    print("  4. Scale position size inversely with accretion α")

    print("\n" + "="*80 + "\n")

if __name__ == "__main__":
    main()