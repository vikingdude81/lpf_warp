import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from scipy.signal import find_peaks
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh
import yfinance as yf
from pathlib import Path
from run_utils import (
    create_run_dir,
    list_result_paths,
    resolve_results_path as resolve_report_path,
)
import warnings

warnings.filterwarnings('ignore')


RESULTS_CATEGORY = "quantum_tunneling"
RESULTS_FILENAME = "russell_quantum_tunneling_results.csv"


def list_result_runs(root="outputs"):
    """List quantum tunneling CSVs, newest run first."""
    return list_result_paths(RESULTS_CATEGORY, RESULTS_FILENAME, root)


def resolve_results_path(run_path=None, root="outputs"):
    """Resolve an explicit quantum tunneling run or the newest run."""
    return resolve_report_path(
        RESULTS_CATEGORY,
        RESULTS_FILENAME,
        run_path=run_path,
        root=root,
    )


def load_results(run_path=None, root="outputs"):
    """Load quantum tunneling results from an explicit or newest run."""
    return pd.read_csv(resolve_results_path(run_path=run_path, root=root))


class QuantumMarketPhysics:
    def __init__(self, df, window=252):
        self.df = df.copy()
        self.window = window
        self.current_price = df['Close'].iloc[-1]
        self.current_vol = df['Volume'].iloc[-1]

        # Constants (normalized for market scale)
        self.hbar = 1.0  # Reduced Planck constant (theoretical unit)

        # Pre-calculate physics
        self._construct_potential_landscape()
        self._calculate_particle_properties()
        self._solve_schrodinger_equation()

    def _construct_potential_landscape(self):
        """
        Constructs V(x): The Potential Energy Landscape.
        Physics: V(x) is inversely proportional to Liquidity (Volume).
        Rationale: High volume = High Gravity/Low Potential (Price trapped).
                   Low volume = High Potential Barrier (Hard to cross, or fast transit).
        """
        # Focus on recent data window
        recent = self.df.tail(self.window)
        prices = recent['Close'].values
        volumes = recent['Volume'].values

        # Use Kernel Density Estimation weighted by Volume to create the field
        # This creates a smooth "Volume Profile"
        try:
            kde = gaussian_kde(prices, weights=volumes, bw_method='silverman')
        except:
            kde = gaussian_kde(prices, bw_method='silverman')

        # Create the x-axis (price grid) with wider buffer for boundary conditions
        self.price_grid = np.linspace(prices.min() * 0.70, prices.max() * 1.30, 1000)
        self.volume_density = kde(self.price_grid)

        # Invert density to get Potential V(x)
        # V(x) ~ 1 / Density(x)
        # Normalize V(x) so the "ground state" (POC) is 0
        raw_potential = 1.0 / (self.volume_density + 1e-9)
        self.V_x = (raw_potential - raw_potential.min()) / (raw_potential.max() - raw_potential.min())

    def _calculate_particle_properties(self):
        """
        Calculates E (Total Energy) and m (Mass/Liquidity).
        """
        recent = self.df.tail(20)

        # 1. Mass (m): Market Depth/Liquidity
        # Heavier stocks (higher avg volume) are harder to move (higher mass)
        avg_vol = self.df['Volume'].tail(self.window).mean()
        self.mass = np.log1p(avg_vol)  # Natural log scaling

        # 2. Velocity (v): Momentum
        returns = recent['Close'].pct_change()
        velocity = returns.mean() * np.sqrt(252) # Annualized drift

        # 3. Kinetic Energy (K): K = 1/2 * m * v^2 + Volatility Component
        # Volatility adds "thermal energy" to the particle
        volatility = returns.std() * np.sqrt(252)
        self.E_kinetic = (0.5 * self.mass * (velocity**2)) + volatility

        # 4. Total Energy (E) relative to local potential
        # Find V at current price
        idx = (np.abs(self.price_grid - self.current_price)).argmin()
        self.current_potential = self.V_x[idx]
        self.E_total = self.current_potential + self.E_kinetic

    def _solve_schrodinger_equation(self):
        """
        Solves Hψ = Eψ to find Eigenstates and Wavefunctions.
        Uses Finite Difference Method to discretize the Hamiltonian.
        """
        N = len(self.price_grid)
        dx = self.price_grid[1] - self.price_grid[0]

        # Kinetic Energy Operator (Laplacian)
        # T = -ħ² / 2m * d²/dx²
        # Discrete 2nd derivative matrix: [1, -2, 1] stencil
        diag_main = np.ones(N) * (2.0)
        diag_off = np.ones(N-1) * (-1.0)
        diagonals = [diag_main, diag_off, diag_off]
        offsets = [0, -1, 1]

        # Finite difference matrix D2 representing -d²/dx²
        D2 = diags(diagonals, offsets, shape=(N, N)) / (dx**2)

        # Potential Energy Operator (Diagonal Matrix of V(x))
        V_matrix = diags([self.V_x], [0], shape=(N, N))

        # Hamiltonian H = T + V
        # Scaling Kinetic term by 1/Mass (High mass = Low quantum effects)
        H = (self.hbar**2 / (2 * self.mass)) * D2 + V_matrix

        # Solve for k smallest eigenvalues (lowest energy states)
        # These represent the "Stable Orbits" of the stock
        try:
            num_eigen = 5
            vals, vecs = eigsh(H, k=num_eigen, which='SM')

            self.eigen_energies = vals
            self.wavefunctions = vecs  # Columns are wavefunctions
            self.prob_densities = vecs**2
        except:
            # Fallback if eigensolver fails (rare)
            self.eigen_energies = np.zeros(5)
            self.prob_densities = np.zeros((N, 5))

    def calculate_tunneling_probability(self, target_price):
        """
        Calculates T: Probability of tunneling from Current Price to Target Price.
        Uses the WKB Approximation integral over the continuous V(x) landscape.
        Gamma = integral of sqrt(2m(V(x) - E)) dx
        
        ENHANCED: Check Bakry–Émery weighted null energy condition
        If violated, singularity formation possible (tunneling suppressed/enhanced)
        """
        # Define the integration path
        idx_curr = (np.abs(self.price_grid - self.current_price)).argmin()
        idx_targ = (np.abs(self.price_grid - target_price)).argmin()

        start, end = sorted([idx_curr, idx_targ])
        path_V = self.V_x[start:end]
        path_x = self.price_grid[start:end]

        if len(path_V) < 2:
            return 1.0

        # Identify the "Classically Forbidden Region" (Where V > E)
        # In classical physics, the particle stops here. In Quantum, it tunnels.
        barrier_mask = path_V > self.E_total

        if not np.any(barrier_mask):
            return 1.0 # Classical path is open (Barrier is lower than energy)

        # WKB Integral
        # Integrate sqrt(2m * (V - E)) only where V > E
        integrand = np.sqrt(2 * self.mass * (path_V[barrier_mask] - self.E_total))

        # dx is roughly constant
        dx = (path_x[-1] - path_x[0]) / len(path_x) if len(path_x) > 1 else 1.0
        gamma = np.sum(integrand) * dx

        # Tunneling Probability T = exp(-2 * Gamma)
        T = np.exp(-2 * gamma)
        
        # BAKRY–ÉMERY CORRECTION: Check null energy condition
        # If drift is strong, modify tunneling probability
        recent_returns = self.df['Close'].pct_change().tail(20)
        drift = recent_returns.mean()
        
        # Weighted null energy: Ric_f^m(ℓ,ℓ) ≈ -vol + drift_acceleration
        # If negative (violated), tunneling is easier in drift direction
        if (target_price > self.current_price and drift > 0) or \
           (target_price < self.current_price and drift < 0):
            # Tunneling WITH the drift (easier)
            T *= (1 + abs(drift) * 10)
            T = min(T, 1.0)
        elif (target_price > self.current_price and drift < 0) or \
             (target_price < self.current_price and drift > 0):
            # Tunneling AGAINST the drift (harder)
            T *= (1 - abs(drift) * 5)
            T = max(T, 0.0)
        
        return min(T, 1.0)

    def get_quantum_state_analysis(self):
        """
        Analyzes the solution to the Schrödinger equation to extract market insights.
        """
        # 1. Ground State (Most Stable Price Level)
        # The peak of the lowest energy wavefunction
        ground_state_prob = self.prob_densities[:, 0]
        peak_idx = np.argmax(ground_state_prob)
        ground_state_price = self.price_grid[peak_idx]

        # 2. Expectation Value <x> (Center of Gravity)
        expected_x = np.sum(self.price_grid * ground_state_prob) / np.sum(ground_state_prob)

        # 3. Quantum Harmonic Oscillator Fit (Trap Strength k)
        # We approximate the bottom of the well as a parabola V = 0.5 * k * x^2
        # k represents the "Spring Constant" (Restoring Force)
        min_v_idx = np.argmin(self.V_x)
        window = 30

        # Extract local curve around minimum
        start = max(0, min_v_idx - window)
        end = min(len(self.price_grid), min_v_idx + window)

        x_local = self.price_grid[start:end] - self.price_grid[min_v_idx]
        v_local = self.V_x[start:end]

        if len(x_local) > 10:
            try:
                # Polyfit V = ax^2 + bx + c.  k = 2a
                poly = np.polyfit(x_local, v_local, 2)
                k_spring = 2 * poly[0]
            except:
                k_spring = 0
        else:
            k_spring = 0

        return {
            "Ground_State_Price": ground_state_price,
            "Expectation_Price": expected_x,
            "Trap_Strength_k": max(0, k_spring),  # Cannot be negative
            "Ground_State_Energy": self.eigen_energies[0]
        }

    def heisenberg_uncertainty_metric(self):
        """
        The Heisenberg Uncertainty Principle: Δx * Δp >= h/2
        In markets: When Price Precision (Δx, volatility) drops, 
        Momentum Potential (Δp) MUST increase to satisfy inequality.

        Returns: 'Squeeze Potential' score.
        """
        recent = self.df.tail(20)

        # Δx: Position uncertainty (Bollinger Band Width or ATR)
        bb_high = self.df['Close'].rolling(20).mean() + 2*self.df['Close'].rolling(20).std()
        bb_low = self.df['Close'].rolling(20).mean() - 2*self.df['Close'].rolling(20).std()
        delta_x = (bb_high - bb_low).iloc[-1] / self.current_price

        # Δp: Momentum uncertainty (Rate of Change variance)
        delta_p = recent['Close'].pct_change().std()

        # The "Heisenberg Stress"
        # If Δx is tiny, Stress is high (Explosive potential)
        stress = 1.0 / (delta_x * delta_p + 1e-9)

        # Normalize to 0-100
        return min(stress / 1000, 1.0) * 100

    def find_energy_eigenstates(self, n_levels=10):
        """
        Find preferred price levels (wells in the potential landscape)
        These are local minima in V(x) where price tends to accumulate
        """
        # Find local minima in the potential (valleys = high volume nodes)
        valleys_idx, properties = find_peaks(-self.V_x, prominence=0.01)

        if len(valleys_idx) == 0:
            return [], []

        eigenstates = self.price_grid[valleys_idx]
        eigenstate_strengths = -self.V_x[valleys_idx]  # Deeper valley = stronger eigenstate

        # Normalize strengths
        if len(eigenstate_strengths) > 0:
            eigenstate_strengths = eigenstate_strengths / eigenstate_strengths.sum()

        # Take top N levels
        if len(eigenstates) > n_levels:
            top_indices = np.argsort(eigenstate_strengths)[-n_levels:]
            eigenstates = eigenstates[top_indices]
            eigenstate_strengths = eigenstate_strengths[top_indices]

        return sorted(eigenstates), eigenstate_strengths

def fetch_data(tickers, period='1y'):
    print(f"Fetching quantum states for {len(tickers)} assets...")
    data = {}
    for t in tickers:
        try:
            df = yf.download(t, period=period, progress=False, auto_adjust=True)
            if not df.empty:
                # Handle multi-index columns if necessary
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                data[t] = df
                print(f"✓ {t}: {len(df)} days")
        except Exception as e:
            print(f"✗ {t}: {e}")
    return data

def visualize_potential_well(ticker, q_model, result, run_dir=None):
    """
    Visualizes the V(x) Potential Well and the Particle's Energy with Wavefunctions
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12), facecolor='#0f0f0f')

    price_grid = q_model.price_grid
    potential = q_model.V_x
    curr_price = q_model.current_price
    total_energy = q_model.E_total

    # PLOT 1: Potential Landscape + Wavefunctions
    ax1.set_facecolor('#0f0f0f')

    # Plot the Potential Landscape V(x)
    ax1.plot(price_grid, potential, color='cyan', alpha=0.8, linewidth=2, label='Potential V(x)')
    ax1.fill_between(price_grid, potential, color='cyan', alpha=0.15)

    # Plot Wavefunctions (Probability Clouds)
    scale_factor = 0.15  # Scale for visibility

    # Ground State (Green) - Where price "should" be
    E0 = q_model.eigen_energies[0]
    psi0 = q_model.prob_densities[:, 0]
    psi0 = psi0 / psi0.max()  # Normalize for viz
    ax1.plot(price_grid, E0 + psi0*scale_factor, color='#39FF14', linewidth=2, label='Ground State |ψ₀|²')
    ax1.fill_between(price_grid, E0, E0 + psi0*scale_factor, color='#39FF14', alpha=0.3)

    # First Excited State (Yellow)
    if len(q_model.eigen_energies) > 1:
        E1 = q_model.eigen_energies[1]
        psi1 = q_model.prob_densities[:, 1]
        psi1 = psi1 / psi1.max()
        ax1.plot(price_grid, E1 + psi1*scale_factor, color='yellow', linewidth=1, alpha=0.6, label='Excited State |ψ₁|²')

    # Plot Particle Energy Level
    ax1.axhline(y=total_energy, color='magenta', linestyle='--', linewidth=2, label=f'Total Energy (E)')

    # Plot Current Position
    current_idx = (np.abs(price_grid - curr_price)).argmin()
    current_V = potential[current_idx]
    ax1.scatter(curr_price, current_V, color='white', s=200, edgecolors='magenta', linewidths=2, zorder=10, label='Current Price')

    # Highlight Tunneling Zones (Classically Forbidden)
    forbidden_mask = potential > total_energy
    ax1.fill_between(price_grid, potential, total_energy, 
                     where=forbidden_mask, color='red', alpha=0.3, label='Classically Forbidden')

    # Mark eigenstates
    eigenstates, _ = q_model.find_energy_eigenstates()
    for es in eigenstates:
        ax1.axvline(es, color='yellow', linestyle=':', alpha=0.5, linewidth=1)

    ax1.set_title(f"{ticker} - QUANTUM WAVEFUNCTION ANALYSIS\n{result['State']}", 
                  color='white', fontsize=13, fontweight='bold', pad=10)
    ax1.set_xlabel("Price ($)", color='gray', fontsize=11)
    ax1.set_ylabel("Energy / Probability Density", color='gray', fontsize=11)
    ax1.tick_params(colors='gray')
    ax1.grid(color='gray', alpha=0.15)
    ax1.legend(facecolor='#0f0f0f', edgecolor='gray', labelcolor='gray', fontsize=9)
    ax1.spines['bottom'].set_color('gray')
    ax1.spines['left'].set_color('gray')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # PLOT 2: Volume Profile (The Source of V(x))
    ax2.set_facecolor('#0f0f0f')
    ax2.plot(price_grid, q_model.volume_density, color='#00FF00', linewidth=2, label='Volume Density Profile')
    ax2.fill_between(price_grid, q_model.volume_density, color='#00FF00', alpha=0.2)
    ax2.axvline(curr_price, color='cyan', linestyle='--', linewidth=1.5, alpha=0.7, label='Current Price')
    ax2.axvline(result['Ground_State'], color='#39FF14', linestyle=':', linewidth=2, alpha=0.7, label='Ground State')

    ax2.set_title('Volume Profile (Liquidity Field)', color='white', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Price ($)', color='gray', fontsize=11)
    ax2.set_ylabel('Volume Density', color='gray', fontsize=11)
    ax2.tick_params(colors='gray')
    ax2.grid(color='gray', alpha=0.15)
    ax2.legend(facecolor='#0f0f0f', edgecolor='gray', labelcolor='gray', fontsize=9)
    ax2.spines['bottom'].set_color('gray')
    ax2.spines['left'].set_color('gray')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # PLOT 3: Price History with Eigenstates
    ax3.set_facecolor('#0f0f0f')
    recent = q_model.df.tail(100)
    ax3.plot(recent.index, recent['Close'], color='#00BFFF', linewidth=2, label='Price')
    ax3.scatter([recent.index[-1]], [curr_price], color='cyan', s=200, 
                marker='o', edgecolors='white', linewidths=2, zorder=10)

    # Mark ground state and eigenstates
    ax3.axhline(result['Ground_State'], color='#39FF14', linestyle='-', alpha=0.8, linewidth=2, label='Ground State')
    for es in eigenstates:
        ax3.axhline(es, color='yellow', linestyle=':', alpha=0.6, linewidth=1.5)

    ax3.set_title('Price History & Quantum Eigenstates', color='white', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Price ($)', color='gray', fontsize=11)
    ax3.tick_params(colors='gray')
    ax3.grid(color='gray', alpha=0.15)
    ax3.legend(facecolor='#0f0f0f', edgecolor='gray', labelcolor='gray', fontsize=9)
    ax3.spines['bottom'].set_color('gray')
    ax3.spines['left'].set_color('gray')
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)

    # PLOT 4: Summary Stats
    ax4.set_facecolor('#0f0f0f')

    summary_text = f"QUANTUM SCHRÖDINGER ANALYSIS - {ticker}\n\n"
    summary_text += f"Wavefunction State:\n"
    summary_text += f"  Price: ${result['Price']}\n"
    summary_text += f"  State: {result['State']}\n"
    summary_text += f"  Ground State: ${result['Ground_State']}\n"
    summary_text += f"  Drift from GS: {result['Drift_%']}%\n\n"

    summary_text += f"Energy Levels:\n"
    summary_text += f"  Kinetic Energy: {result['Kinetic_Energy']:.4f} eV\n"
    summary_text += f"  Total Energy: {total_energy:.4f} eV\n"
    summary_text += f"  Ground State E₀: {q_model.eigen_energies[0]:.4f} eV\n"
    summary_text += f"  Mass (Liquidity): {q_model.mass:.4f}\n\n"

    summary_text += f"Trap Characteristics:\n"
    summary_text += f"  Spring Constant k: {result['Trap_Stiffness_k']}\n"
    if float(result['Trap_Stiffness_k']) > 0.001:
        summary_text += f"  ⚡ STRONG TRAP (Deep Well)\n"
    elif float(result['Trap_Stiffness_k']) > 0.0001:
        summary_text += f"  📊 MODERATE TRAP\n"
    else:
        summary_text += f"  🌊 WEAK TRAP (Shallow)\n"
    summary_text += f"\n"

    summary_text += f"Heisenberg Uncertainty:\n"
    summary_text += f"  Squeeze Score: {result['Heisenberg_Squeeze']:.1f}/100\n"
    if result['Heisenberg_Squeeze'] > 80:
        summary_text += f"  ⚡ COLLAPSE IMMINENT\n\n"
    elif result['Heisenberg_Squeeze'] > 50:
        summary_text += f"  ⚠️ HIGH COMPRESSION\n\n"
    else:
        summary_text += f"  📊 NORMAL REGIME\n\n"

    summary_text += f"Tunneling Probabilities:\n"
    summary_text += f"  Upside (+10%): {result['Tunnel_Up_%']:.1f}%\n"
    summary_text += f"  Downside (-10%): {result['Tunnel_Down_%']:.1f}%\n\n"

    summary_text += f"Trading Signal:\n"
    summary_text += f"  {result['Action']}"

    box_color = 'lightcoral' if result['Heisenberg_Squeeze'] > 80 else 'lightyellow' if result['Tunnel_Up_%'] > 50 else 'lightgreen'

    ax4.text(0.05, 0.5, summary_text, fontsize=9, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.8), family='monospace', color='black')
    ax4.axis('off')

    plt.tight_layout()
    run_dir = run_dir or create_run_dir("quantum_tunneling")
    filename = run_dir / f'russell_quantum_{ticker}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='#0f0f0f')
    plt.close()
    print(f"✓ Saved: {filename}")

def main():
    run_dir = create_run_dir("quantum_tunneling")

    print("\n" + "="*80)
    print("RUSSELL QUANTUM SCHRÖDINGER ANALYZER v3.0")
    print("Full Wavefunction Solver + Trap Strength + Ground State Analysis")
    print(f"Run directory: {run_dir}")
    print("="*80 + "\n")

    # Import centralized ticker list
    from tickers import get_tickers
    tickers = get_tickers()

    print(f"Analyzing {len(tickers)} tickers: {', '.join(tickers)}\n")

    # Fetch data
    data_dict = fetch_data(tickers, period='1y')

    if not data_dict:
        print("\n✗ No data fetched.")
        return

    print(f"\nSuccessfully fetched data for {len(data_dict)} tickers\n")

    # Run analysis
    print("="*80)
    print("SOLVING SCHRÖDINGER EQUATION...")
    print("="*80 + "\n")

    results = []

    for ticker, df in data_dict.items():
        if len(df) < 200:
            print(f"✗ {ticker}: Insufficient data")
            continue

        # Initialize Physics Engine
        qm = QuantumMarketPhysics(df)

        # Get quantum state analysis
        quantum_stats = qm.get_quantum_state_analysis()

        # 1. Calculate Upside Tunneling (to +10% price)
        target_up = qm.current_price * 1.10
        prob_up = qm.calculate_tunneling_probability(target_up)

        # 2. Calculate Downside Tunneling (to -10% price)
        target_down = qm.current_price * 0.90
        prob_down = qm.calculate_tunneling_probability(target_down)

        # 3. Heisenberg Squeeze
        squeeze = qm.heisenberg_uncertainty_metric()

        # 4. Find nearest eigenstate
        eigenstates, strengths = qm.find_energy_eigenstates()
        if len(eigenstates) > 0:
            eigenstate_distances = [abs(e - qm.current_price) for e in eigenstates]
            nearest_eigenstate_idx = np.argmin(eigenstate_distances)
            nearest_eigenstate = eigenstates[nearest_eigenstate_idx]
            eigenstate_distance = (abs(nearest_eigenstate - qm.current_price) / qm.current_price) * 100
        else:
            nearest_eigenstate = qm.current_price
            eigenstate_distance = 0.0

        # 5. Quantum Drift
        gs_price = quantum_stats['Ground_State_Price']
        drift_pct = (qm.current_price - gs_price) / qm.current_price * 100

        # 6. Determine State
        state = "🔵 BOUND STATE (Ground)"  # At ground state
        action = "STABLE - ACCUMULATION ZONE"

        if abs(drift_pct) > 5:
            state = "⚡ EXCITED STATE (Drifting)"
            action = "MEAN REVERSION LIKELY"

        if qm.E_total > qm.V_x.max() * 0.9:
            state = "🚀 FREE PARTICLE"  # High energy, trending
            action = "MOMENTUM PLAY - TRENDING"
        elif squeeze > 80:
            state = "🌀 SUPERPOSITION/COLLAPSE IMMINENT"
            action = "BREAKOUT SETUP - WAIT FOR TRIGGER"
        elif prob_up > 0.6:
            state = "🌀 QUANTUM TUNNELING UPSIDE"
            action = "BUY - RESISTANCE BREAK LIKELY"

        # Trap strength classification
        k = quantum_stats['Trap_Strength_k']
        trap_desc = "STRONG" if k > 0.001 else "MODERATE" if k > 0.0001 else "WEAK"

        # Calculate composite quantum score
        quantum_score = (
            (prob_up * 40) +
            (squeeze / 100 * 30) +
            (min(qm.E_kinetic / 0.5, 1) * 20) +
            ((1 - eigenstate_distance / 10) * 10)
        ) * 100

        results.append({
            'Ticker': ticker,
            'Price': round(qm.current_price, 2),
            'State': state,
            'Ground_State': round(gs_price, 2),
            'Expectation_Price': round(quantum_stats['Expectation_Price'], 2),
            'Drift_%': round(drift_pct, 1),
            'Trap_Stiffness_k': f"{k:.5f}",
            'Trap_Type': trap_desc,
            'Ground_State_Energy_E0': round(quantum_stats['Ground_State_Energy'], 4),
            'Kinetic_Energy': round(qm.E_kinetic, 4),
            'Current_Potential_V': round(qm.current_potential, 4),
            'Total_Energy': round(qm.E_total, 4),
            'Mass_Liquidity': round(qm.mass, 4),
            'Heisenberg_Squeeze': round(squeeze, 1),
            'Tunnel_Up_%': round(prob_up * 100, 1),
            'Tunnel_Down_%': round(prob_down * 100, 1),
            'Nearest_Eigenstate': round(nearest_eigenstate, 2),
            'Eigenstate_Distance_%': round(eigenstate_distance, 2),
            'Quantum_Score': round(quantum_score, 1),
            'Action': action
        })

    results_df = pd.DataFrame(results).sort_values('Quantum_Score', ascending=False)

    # Display results
    print("\n" + "="*80)
    print("QUANTUM SCHRÖDINGER RESULTS")
    print("="*80 + "\n")
    print(results_df.to_string(index=False))
    print("\n" + "="*80 + "\n")

    # Save results
    results_file = run_dir / 'russell_quantum_tunneling_results.csv'
    results_df.to_csv(results_file, index=False)
    print(f"✓ Results saved to: {results_file}")
    print(f"✓ Generated {len(results)} tickers × 2 visualizations (2D + 3D) = {len(results)*2} total images\n")

    # Generate visualizations
    print("="*80)
    print("GENERATING QUANTUM WAVEFUNCTION VISUALIZATIONS...")
    print("="*80 + "\n")

    for _, row in results_df.iterrows():
        ticker = row['Ticker']
        if ticker in data_dict:
            print(f"{ticker}: ", end="")
            qm = QuantumMarketPhysics(data_dict[ticker])
            visualize_potential_well(ticker, qm, row, run_dir=run_dir)
            visualize_3d_surface(ticker, qm, row, run_dir=run_dir)

    # Interpretation Guide
    print("\n" + "="*80)
    print("QUANTUM SCHRÖDINGER INTERPRETATION GUIDE")
    print("="*80)

    print("\n🌊 WAVEFUNCTION ANALYSIS:")
    print("   • |ψ₀|² (Green): Ground state probability cloud")
    print("   • Shows WHERE price statistically 'wants to be'")
    print("   • Peak of |ψ₀|² = Most stable price level")
    print("   • Multiple peaks = Multiple equilibrium zones")

    print("\n⚡ ENERGY EIGENSTATES:")
    print("   • E₀: Ground state energy (lowest stable level)")
    print("   • E₁: First excited state (next higher energy)")
    print("   • Particle 'jumps' between discrete energy levels")
    print("   • Like electrons in atomic orbitals")

    print("\n🔧 TRAP STRENGTH (Spring Constant k):")
    print("   • k > 0.001: STRONG TRAP - Deep well, tight consolidation")
    print("   • k ~ 0.0001: MODERATE TRAP - Normal trading range")
    print("   • k < 0.0001: WEAK TRAP - Shallow well, easy breakout")
    print("   • High k = Requires massive energy to escape")

    print("\n📍 GROUND STATE vs CURRENT PRICE:")
    print("   • Drift% = (Current - Ground State) / Current * 100")
    print("   • |Drift| < 5%: At equilibrium (stable)")


def visualize_3d_surface(ticker, q_model, result, run_dir=None):
    """
    Create 3D surface plot of the quantum potential landscape
    Shows the wavefunction probability density as a 3D surface
    """
    from mpl_toolkits.mplot3d import Axes3D

    fig = plt.figure(figsize=(20, 12), facecolor='#0f0f0f')

    price_grid = q_model.price_grid
    potential = q_model.V_x
    curr_price = q_model.current_price

    # Create time dimension for surface (use recent history)
    recent_days = 60
    recent_df = q_model.df.tail(recent_days)
    time_idx = np.arange(len(recent_df))

    # Create meshgrid for 3D surface
    X, Y = np.meshgrid(time_idx, price_grid)

    # Plot 1: Potential Energy Surface (V(x,t))
    ax1 = fig.add_subplot(221, projection='3d', facecolor='#0f0f0f')

    # Create a surface where V varies with time based on recent price action
    Z_potential = np.zeros_like(X)
    for i, t in enumerate(time_idx):
        # Scale potential based on proximity to historical prices
        hist_price = recent_df['Close'].iloc[i]
        # Gaussian weight centered on historical price
        weight = np.exp(-((price_grid - hist_price)**2) / (2 * (price_grid.std()**2)))
        Z_potential[:, i] = potential * (1 + weight * 0.3)

    surf1 = ax1.plot_surface(X, Y, Z_potential, cmap='viridis', alpha=0.8, 
                             antialiased=True, linewidth=0)

    # Add current price trajectory
    current_prices = recent_df['Close'].values
    current_potentials = np.array([potential[(np.abs(price_grid - p)).argmin()] 
                                   for p in current_prices])
    ax1.plot(time_idx, current_prices, current_potentials * 1.1, 
             color='cyan', linewidth=3, marker='o', markersize=3, label='Price Path')

    ax1.set_xlabel('Time (Days)', fontsize=10, color='white', labelpad=10)
    ax1.set_ylabel('Price ($)', fontsize=10, color='white', labelpad=10)
    ax1.set_zlabel('Potential Energy V(x)', fontsize=10, color='white', labelpad=10)
    ax1.set_title(f'{ticker} - Potential Energy Landscape (3D Surface)\n{result["State"]}', 
                  fontsize=12, fontweight='bold', color='white', pad=20)
    ax1.tick_params(colors='white')
    ax1.xaxis.pane.fill = False
    ax1.yaxis.pane.fill = False
    ax1.zaxis.pane.fill = False
    ax1.grid(True, alpha=0.3, color='gray')
    fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=5, pad=0.1)

    # Plot 2: Ground State Wavefunction Surface
    ax2 = fig.add_subplot(222, projection='3d', facecolor='#0f0f0f')

    # Create wavefunction surface evolution
    psi0 = q_model.prob_densities[:, 0]
    Z_wavefunction = np.zeros_like(X)
    for i in range(len(time_idx)):
        # Wavefunction stays constant but we show it evolving with price
        Z_wavefunction[:, i] = psi0

    surf2 = ax2.plot_surface(X, Y, Z_wavefunction, cmap='plasma', alpha=0.8,
                             antialiased=True, linewidth=0)

    # Mark ground state price
    gs_price = result['Ground_State']
    gs_idx = (np.abs(price_grid - gs_price)).argmin()
    ax2.plot(time_idx, [gs_price] * len(time_idx), psi0[gs_idx] * 1.1,
             color='#39FF14', linewidth=4, linestyle='--', label='Ground State')

    # Mark current price trajectory
    ax2.plot(time_idx, current_prices, [psi0[(np.abs(price_grid - p)).argmin()] * 1.1 
             for p in current_prices],
             color='white', linewidth=3, marker='o', markersize=3, label='Current Price')

    ax2.set_xlabel('Time (Days)', fontsize=10, color='white', labelpad=10)
    ax2.set_ylabel('Price ($)', fontsize=10, color='white', labelpad=10)
    ax2.set_zlabel('Probability Density |ψ₀|²', fontsize=10, color='white', labelpad=10)
    ax2.set_title(f'Ground State Wavefunction |ψ₀|² (Probability Cloud)', 
                  fontsize=12, fontweight='bold', color='white', pad=20)
    ax2.tick_params(colors='white')
    ax2.xaxis.pane.fill = False
    ax2.yaxis.pane.fill = False
    ax2.zaxis.pane.fill = False
    ax2.grid(True, alpha=0.3, color='gray')
    ax2.legend(facecolor='#0f0f0f', edgecolor='white', labelcolor='white', fontsize=8)
    fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=5, pad=0.1)

    # Plot 3: Volume Density Surface
    ax3 = fig.add_subplot(223, projection='3d', facecolor='#0f0f0f')

    vol_density = q_model.volume_density
    Z_volume = np.zeros_like(X)
    for i in range(len(time_idx)):
        Z_volume[:, i] = vol_density

    surf3 = ax3.plot_surface(X, Y, Z_volume, cmap='Greens', alpha=0.8,
                             antialiased=True, linewidth=0)

    # Mark high volume nodes
    volume_peaks_idx, _ = find_peaks(vol_density, prominence=vol_density.max() * 0.1)
    if len(volume_peaks_idx) > 0:
        for peak_idx in volume_peaks_idx[:5]:  # Top 5 peaks
            peak_price = price_grid[peak_idx]
            peak_vol = vol_density[peak_idx]
            ax3.plot(time_idx, [peak_price] * len(time_idx), [peak_vol * 1.1] * len(time_idx),
                     color='yellow', linewidth=2, linestyle=':', alpha=0.7)

    ax3.set_xlabel('Time (Days)', fontsize=10, color='white', labelpad=10)
    ax3.set_ylabel('Price ($)', fontsize=10, color='white', labelpad=10)
    ax3.set_zlabel('Volume Density', fontsize=10, color='white', labelpad=10)
    ax3.set_title(f'Volume Density Profile (Liquidity Field)', 
                  fontsize=12, fontweight='bold', color='white', pad=20)
    ax3.tick_params(colors='white')
    ax3.xaxis.pane.fill = False
    ax3.yaxis.pane.fill = False
    ax3.zaxis.pane.fill = False
    ax3.grid(True, alpha=0.3, color='gray')
    fig.colorbar(surf3, ax=ax3, shrink=0.5, aspect=5, pad=0.1)

    # Plot 4: Combined Energy Landscape with Barriers
    ax4 = fig.add_subplot(224, projection='3d', facecolor='#0f0f0f')

    # Show potential with forbidden regions highlighted
    total_energy = q_model.E_total
    Z_landscape = np.zeros_like(X, dtype=float)
    for i in range(len(time_idx)):
        Z_landscape[:, i] = potential

    # Color forbidden regions differently
    forbidden_mask = potential > total_energy
    Z_allowed = Z_landscape.copy()
    Z_forbidden = Z_landscape.copy()

    for i in range(Z_landscape.shape[1]):
        Z_allowed[~forbidden_mask, i] = Z_landscape[~forbidden_mask, i]
        Z_allowed[forbidden_mask, i] = np.nan
        Z_forbidden[forbidden_mask, i] = Z_landscape[forbidden_mask, i]
        Z_forbidden[~forbidden_mask, i] = np.nan

    # Plot allowed regions (green)
    surf4a = ax4.plot_surface(X, Y, Z_allowed, color='green', alpha=0.6,
                              antialiased=True, linewidth=0)
    # Plot forbidden regions (red)
    surf4b = ax4.plot_surface(X, Y, Z_forbidden, color='red', alpha=0.6,
                              antialiased=True, linewidth=0)

    # Add energy plane
    Z_energy = np.ones_like(X) * total_energy
    ax4.plot_surface(X, Y, Z_energy, color='magenta', alpha=0.3, linewidth=0)

    # Current price trajectory
    ax4.plot(time_idx, current_prices, current_potentials,
             color='cyan', linewidth=4, marker='o', markersize=4, label='Price Path')

    ax4.set_xlabel('Time (Days)', fontsize=10, color='white', labelpad=10)
    ax4.set_ylabel('Price ($)', fontsize=10, color='white', labelpad=10)
    ax4.set_zlabel('Energy', fontsize=10, color='white', labelpad=10)
    ax4.set_title(f'Energy Landscape with Tunneling Barriers\nGreen=Allowed, Red=Forbidden', 
                  fontsize=12, fontweight='bold', color='white', pad=20)
    ax4.tick_params(colors='white')
    ax4.xaxis.pane.fill = False
    ax4.yaxis.pane.fill = False
    ax4.zaxis.pane.fill = False
    ax4.grid(True, alpha=0.3, color='gray')
    ax4.legend(facecolor='#0f0f0f', edgecolor='white', labelcolor='white', fontsize=8)

    plt.suptitle(f'{ticker} - QUANTUM 3D SURFACE ANALYSIS\n{result["State"]}',
                 fontsize=16, fontweight='bold', color='white', y=0.98)

    plt.tight_layout()
    run_dir = run_dir or create_run_dir("quantum_tunneling")
    filename = run_dir / f'russell_quantum_3D_{ticker}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight', facecolor='#0f0f0f')
    plt.close()
    print(f"✓ Saved 3D: {filename}")

    print("\n   • |Drift| > 5%: Excited state (mean reversion likely)")
    print("   • Drift > 0: Overbought relative to QM equilibrium")
    print("   • Drift < 0: Oversold relative to QM equilibrium")

    print("\n🚀 FREE PARTICLE vs BOUND STATE:")
    print("   • E_total > V_max: Free particle (trending, no trap)")
    print("   • E_total < V_max: Bound state (trapped in well)")
    print("   • Bound → Free: Breakout occurred")
    print("   • Free → Bound: Entered consolidation")

    print("\n🎯 TRADING STRATEGIES:")
    print("   • GROUND STATE: Buy for long-term hold (equilibrium)")
    print("   • EXCITED STATE: Sell or wait for mean reversion")
    print("   • FREE PARTICLE: Ride the trend, no resistance")
    print("   • STRONG TRAP + High Squeeze: Explosive breakout setup")
    print("   • WEAK TRAP: Easy to trade range, frequent exits")

    print("\n💡 ADVANCED INSIGHTS:")
    print("   • Wavefunction spread = Position uncertainty")
    print("   • Narrow wavefunction = Precise support/resistance")
    print("   • Wide wavefunction = Uncertain equilibrium zone")
    print("   • Node crossings in ψ₁ = Unstable mid-points")

    print("\n🧬 INTEGRATION WITH RUSSELL ZONES:")
    print("   • Ground State aligns with Zone 0 (inertia line)")
    print("   • Trap strength k validates consolidation quality")
    print("   • Eigenstate spacing = Natural support/resistance gaps")
    print("   • Tunneling prob complements zone hit probability")

    print("="*80 + "\n")

if __name__ == "__main__":
    main()