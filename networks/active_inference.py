import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
from config import Config
from data_utils import validate_dataframe, ensure_output_dirs

warnings.filterwarnings('ignore')

# Ensure output directories exist
ensure_output_dirs()

# ============================================================================
# KALMAN FILTER FOR BELIEF UPDATING
# ============================================================================

class StockBeliefTracker:
    """
    Tracks beliefs about stock momentum using Kalman-style filtering.
    Computes Shannon surprise, KL divergence, and Free Energy.
    """
    def __init__(self, process_var=None, obs_var=None):
        if process_var is None:
            process_var = Config.PROCESS_VAR
        if obs_var is None:
            obs_var = Config.OBS_VAR
        # Prior
        self.mu = 0.0  # belief about momentum
        self.sigma = 1.0  # uncertainty
        
        # Noise parameters
        self.Q = process_var  # process noise (how much momentum can change)
        self.R = obs_var  # observation noise (measurement uncertainty)
        
        # History
        self.history = {
            'mu': [],
            'sigma': [],
            'shannon_surprise': [],
            'kl_divergence': [],
            'free_energy': [],
            'meaningful_surprise': [],
        }
    
    def predict(self):
        """Predict step: uncertainty grows"""
        self.sigma = self.sigma + self.Q
    
    def update(self, observation):
        """Update step: incorporate new observation"""
        # Prior before update (for KL calculation)
        prior_mu = self.mu
        prior_sigma = self.sigma
        
        # Kalman gain
        K = self.sigma / (self.sigma + self.R)
        
        # Update belief
        innovation = observation - self.mu
        self.mu = self.mu + K * innovation
        self.sigma = (1 - K) * self.sigma
        
        # ====================================================================
        # INFORMATION THEORETIC METRICS
        # ====================================================================
        
        # 1. SHANNON SURPRISE: -log P(obs | prior)
        # How unexpected is this observation under our prior belief?
        nll = 0.5 * np.log(2 * np.pi * (prior_sigma + self.R)) + \
              0.5 * (observation - prior_mu)**2 / (prior_sigma + self.R)
        shannon_surprise = nll
        
        # 2. KL DIVERGENCE: KL(posterior || prior)
        # How much did we update our beliefs? (complexity cost)
        # For Gaussians with variance: KL(N(μ1,σ²1)||N(μ0,σ²0)) = 0.5*(log(σ²0/σ²1) + (σ²1 + (μ1-μ0)²)/σ²0 - 1)
        if prior_sigma > 1e-10 and self.sigma > 1e-10:
            kl = 0.5 * (np.log(prior_sigma / self.sigma) + 
                        (self.sigma + (self.mu - prior_mu)**2) / prior_sigma - 1)
            kl = max(0, kl)  # numerical stability
        else:
            kl = 0.0
        
        # 3. FREE ENERGY: NLL + KL
        # Total "cost" = accuracy cost + complexity cost
        free_energy = shannon_surprise + kl
        
        # 4. MEANINGFUL SURPRISE: C = 4(I - I²)
        # Normalize information content and find structured complexity
        # I = normalized surprise (0 to 1), using absolute value for interpretability
        I = min(1.0, abs(shannon_surprise) / Config.SURPRISE_NORMALIZATION)  # normalize to [0,1]
        complexity = 4 * (I - I**2)  # peaks at I=0.5
        
        # Store metrics
        self.history['mu'].append(self.mu)
        self.history['sigma'].append(self.sigma)
        self.history['shannon_surprise'].append(shannon_surprise)
        self.history['kl_divergence'].append(kl)
        self.history['free_energy'].append(free_energy)
        self.history['meaningful_surprise'].append(complexity)
        
        return {
            'shannon_surprise': shannon_surprise,
            'kl_divergence': kl,
            'free_energy': free_energy,
            'meaningful_surprise': complexity,
            'belief_mu': self.mu,
            'belief_sigma': self.sigma,
        }
    
    def process_observation(self, obs):
        """Full predict-update cycle"""
        self.predict()
        return self.update(obs)

# ============================================================================
# LOAD AND PROCESS DATA
# ============================================================================

print("Loading price data...")
df = pd.read_csv("prices_wide.csv", parse_dates=["date"]).set_index("date").sort_index()
df = df.dropna(axis=1, how='all')  # drop failed downloads

# Validate data
validate_dataframe(
    df,
    min_tickers=Config.MIN_TICKERS_REQUIRED,
    min_days=Config.MIN_DAYS_REQUIRED,
    context="Price data for active inference"
)

df = df.astype(float)

# Compute log returns
returns = np.log(df).diff().dropna()
returns = returns - returns.mean()  # center

print(f"Processing {len(returns.columns)} stocks over {len(returns)} days")

# ============================================================================
# RUN ACTIVE INFERENCE FOR ALL STOCKS
# ============================================================================

trackers = {ticker: StockBeliefTracker() for ticker in returns.columns}
metrics_over_time = []

for date, row in returns.iterrows():
    daily_metrics = {'date': date}
    for ticker in returns.columns:
        obs = row[ticker]
        if pd.notna(obs):
            metrics = trackers[ticker].process_observation(obs)
            for key, val in metrics.items():
                daily_metrics[f"{ticker}_{key}"] = val
    metrics_over_time.append(daily_metrics)

# Convert to DataFrame
metrics_df = pd.DataFrame(metrics_over_time)
metrics_df.to_csv(f"{Config.ACTIVE_DIR}/surprise_metrics.csv", index=False)
print(f"✓ Saved surprise_metrics.csv ({len(metrics_df)} rows)")

# ============================================================================
# REGIME CHANGE DETECTION
# ============================================================================

# Detect regime changes: when free energy spikes across multiple stocks
fe_cols = [c for c in metrics_df.columns if c.endswith('_free_energy')]
metrics_df['avg_free_energy'] = metrics_df[fe_cols].mean(axis=1)
metrics_df['fe_zscore'] = (metrics_df['avg_free_energy'] - metrics_df['avg_free_energy'].mean()) / metrics_df['avg_free_energy'].std()

# Regime change detection using configured threshold
regime_changes = metrics_df[metrics_df['fe_zscore'] > Config.REGIME_THRESHOLD].copy()
regime_changes = regime_changes[['date', 'avg_free_energy', 'fe_zscore']]
regime_changes.to_csv(f"{Config.ACTIVE_DIR}/regime_changes.csv", index=False)
print(f"✓ Detected {len(regime_changes)} regime change events")

# ============================================================================
# ENHANCED INFLUENCE SCORES
# ============================================================================

# Load lead-lag influence scores if available
try:
    influence = pd.read_csv(f"{Config.LEADLAG_DIR}/influence_scores.csv")
    
    # Calculate average meaningful surprise for each stock
    ms_cols = [c for c in metrics_df.columns if c.endswith('_meaningful_surprise')]
    ticker_ms = {}
    for col in ms_cols:
        ticker = col.replace('_meaningful_surprise', '')
        ticker_ms[ticker] = metrics_df[col].mean()
    
    # Merge with influence scores
    influence['avg_meaningful_surprise'] = influence['ticker'].map(ticker_ms)
    influence['information_quality'] = influence['avg_meaningful_surprise'] / influence['avg_meaningful_surprise'].max()
    influence['enhanced_influence'] = influence['influence_score'] * (1 + influence['information_quality'])
    
    influence = influence.sort_values('enhanced_influence', ascending=False)
    influence.to_csv(f"{Config.ACTIVE_DIR}/enhanced_influence_scores.csv", index=False)
    print(f"✓ Enhanced influence scores with information quality")
    
except FileNotFoundError:
    print("⚠ influence_scores.csv not found - skipping enhancement")

# ============================================================================
# VISUALIZATION: FREE ENERGY OVER TIME
# ============================================================================

fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

# Plot 1: Average Free Energy with regime changes
ax = axes[0]
ax.plot(metrics_df['date'], metrics_df['avg_free_energy'], 'b-', linewidth=1.5, label='Avg Free Energy')
ax.axhline(metrics_df['avg_free_energy'].mean() + 2*metrics_df['avg_free_energy'].std(), 
           color='r', linestyle='--', alpha=0.5, label='Regime Threshold')
if len(regime_changes) > 0:
    ax.scatter(regime_changes['date'], regime_changes['avg_free_energy'], 
               color='red', s=100, zorder=5, label='Regime Change', marker='x')
ax.set_ylabel('Free Energy', fontsize=11, fontweight='bold')
ax.set_title('Active Inference: Market Free Energy & Regime Changes', fontsize=13, fontweight='bold')
ax.legend(loc='upper left')
ax.grid(alpha=0.3)

# Plot 2: Shannon Surprise
ax = axes[1]
ss_cols = [c for c in metrics_df.columns if c.endswith('_shannon_surprise')]
metrics_df['avg_shannon_surprise'] = metrics_df[ss_cols].mean(axis=1)
ax.plot(metrics_df['date'], metrics_df['avg_shannon_surprise'], 'purple', linewidth=1.5)
ax.set_ylabel('Shannon Surprise', fontsize=11, fontweight='bold')
ax.grid(alpha=0.3)

# Plot 3: Meaningful Surprise
ax = axes[2]
metrics_df['avg_meaningful_surprise'] = metrics_df[ms_cols].mean(axis=1)
ax.plot(metrics_df['date'], metrics_df['avg_meaningful_surprise'], 'green', linewidth=1.5)
ax.axhline(0.4, color='orange', linestyle='--', alpha=0.7, label='Optimal Signal Range')
ax.set_ylabel('Meaningful Surprise', fontsize=11, fontweight='bold')
ax.set_xlabel('Date', fontsize=11, fontweight='bold')
ax.legend(loc='upper left')
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{Config.CHARTS_DIR}/free_energy_analysis.png", dpi=150, bbox_inches='tight')
print(f"✓ Saved charts/free_energy_analysis.png")

# ============================================================================
# CONSOLE SUMMARY
# ============================================================================

print("\n" + "="*70)
print("⚡ ACTIVE INFERENCE ANALYSIS")
print("="*70)
print(f"\nAnalyzed {len(returns.columns)} stocks over {len(returns)} trading days")
print(f"Date range: {returns.index[0].date()} to {returns.index[-1].date()}")
print("\n" + "="*70)
print("📊 INFORMATION METRICS")
print("="*70)

print(f"\nAverage Free Energy: {metrics_df['avg_free_energy'].mean():.3f}")
print(f"Average Shannon Surprise: {metrics_df['avg_shannon_surprise'].mean():.3f}")
print(f"Average Meaningful Surprise: {metrics_df['avg_meaningful_surprise'].mean():.3f}")

print("\n" + "="*70)
print("🌡️ REGIME CHANGES DETECTED")
print("="*70)

if len(regime_changes) > 0:
    print(f"\nFound {len(regime_changes)} significant regime changes:\n")
    for i, row in regime_changes.head(10).iterrows():
        print(f"  {row['date'].date()}: Free Energy = {row['avg_free_energy']:.3f} (Z-score: {row['fe_zscore']:.2f})")
else:
    print("\n⚠ No major regime changes detected (market relatively stable)")

print("\n" + "="*70)
print("👑 TOP STOCKS BY INFORMATION QUALITY")
print("="*70)

# Rank by meaningful surprise
ms_rankings = []
for col in ms_cols:
    ticker = col.replace('_meaningful_surprise', '')
    avg_ms = metrics_df[col].mean()
    ms_rankings.append({'ticker': ticker, 'meaningful_surprise': avg_ms})

ms_rankings = sorted(ms_rankings, key=lambda x: x['meaningful_surprise'], reverse=True)
print("\nStocks providing most meaningful information (structured signals):\n")
for i, stock in enumerate(ms_rankings[:10], 1):
    print(f"  {i:2}. {stock['ticker']:6} - Meaningful Surprise: {stock['meaningful_surprise']:.3f}")

print("\n" + "="*70)
print("💡 TRADING INSIGHTS")
print("="*70)

# Current market state
recent_fe = metrics_df['avg_free_energy'].tail(5).mean()
baseline_fe = metrics_df['avg_free_energy'].mean()

if recent_fe > baseline_fe * 1.5:
    state = "🔴 HIGH UNCERTAINTY"
    advice = "Reduce position sizes, model fit is poor"
elif recent_fe < baseline_fe * 0.7:
    state = "🟢 HIGH CONFIDENCE"
    advice = "Normal position sizing, model fits well"
else:
    state = "🟡 NORMAL"
    advice = "Standard risk management"

print(f"\n  Current Market State: {state}")
print(f"  Recent Free Energy: {recent_fe:.3f} vs Baseline: {baseline_fe:.3f}")
print(f"  Recommendation: {advice}")

# Save text summary for synthesis agent
with open(f"{Config.SYNTHESIS_DIR}/active_inference_summary.txt", "w") as f:
    f.write("ACTIVE INFERENCE ANALYSIS SUMMARY\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Analyzed {len(returns.columns)} stocks over {len(returns)} trading days\n")
    f.write(f"Date range: {returns.index[0].date()} to {returns.index[-1].date()}\n\n")
    
    # Information metrics
    f.write("INFORMATION METRICS:\n")
    f.write(f"  Average Free Energy: {metrics_df['avg_free_energy'].mean():.3f}\n")
    f.write(f"  Average Shannon Surprise: {metrics_df['avg_shannon_surprise'].mean():.3f}\n")
    f.write(f"  Average Meaningful Surprise: {metrics_df['avg_meaningful_surprise'].mean():.3f}\n\n")
    
    # Regime changes
    f.write(f"REGIME CHANGES: {len(regime_changes)} detected\n")
    if len(regime_changes) > 0:
        for idx, row in regime_changes.head(3).iterrows():
            f.write(f"  {row['date'].date()}: Free Energy={row['avg_free_energy']:.3f} (Z={row['fe_zscore']:.2f})\n")
    f.write("\n")
    
    # Top information quality stocks
    f.write("TOP 5 STOCKS BY INFORMATION QUALITY:\n")
    for i, stock in enumerate(ms_rankings[:5], 1):
        f.write(f"  {stock['ticker']}: Meaningful Surprise={stock['meaningful_surprise']:.3f}\n")
    f.write("\n")
    
    # Enhanced influence scores
    try:
        enhanced = pd.read_csv("enhanced_influence_scores.csv")
        f.write("TOP 5 ENHANCED INFLUENCE (Causality + Quality):\n")
        for idx, row in enhanced.head(5).iterrows():
            f.write(f"  {row['ticker']}: Score={row['enhanced_influence']:.2f} ")
            f.write(f"(Influence={row['influence_score']:.2f}, Quality={row['information_quality']:.2f})\n")
        f.write("\n")
    except:
        pass
    
    # Market state
    f.write(f"CURRENT MARKET STATE: {state}\n")
    f.write(f"  Recent Free Energy: {recent_fe:.3f} vs Baseline: {baseline_fe:.3f}\n")
    f.write(f"  Recommendation: {advice}\n")

print("✓ Wrote: active_inference_summary.txt")

print("\n" + "="*70)
print("✅ Analysis complete!")
print("="*70)
print("\n📁 Output files saved:")
print("   - surprise_metrics.csv (full time series)")
print("   - regime_changes.csv (detected shifts)")
print("   - enhanced_influence_scores.csv (quality-weighted leaders)")
print("   - charts/free_energy_analysis.png (visualization)")
print("   - active_inference_summary.txt (text summary)")
print("="*70 + "\n")
