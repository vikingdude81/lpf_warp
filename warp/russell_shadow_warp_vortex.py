
"""
RUSSELL SHADOW WARP - VORTEX CORE DETECTOR
Based on arXiv:2511.19392 - Spontaneous symmetry breaking and vortices in BEC

Applies phase winding analysis to detect vortex cores (accumulation nodes)
in the market volatility field.
"""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter

def calculate_phase_winding(df, window=50):
    """
    Calculate phase winding number to detect vortex cores
    
    In BEC: Phase circulates around vortex core (winding number = ±1)
    In Markets: Returns "circulate" around volume nodes
    
    Phase = arctan(momentum / volatility)
    Winding = circulation of phase around a closed loop
    """
    df = df.copy()
    
    # Calculate momentum and volatility (analogous to velocity components)
    df['Momentum'] = df['Close'].pct_change(5)
    df['Volatility'] = df['Close'].rolling(window).std()
    
    # Phase of the "market wavefunction"
    # arctan2 gives proper quadrant
    df['Phase'] = np.arctan2(df['Momentum'], df['Volatility'] + 1e-10)
    
    # Calculate phase gradient (circulation)
    df['Phase_Gradient'] = df['Phase'].diff()
    
    # Detect phase jumps (unwrap phase to handle 2π discontinuities)
    df['Phase_Unwrapped'] = np.unwrap(df['Phase'].fillna(0))
    
    # Winding number: cumulative circulation over window
    df['Winding_Number'] = df['Phase_Gradient'].rolling(window).sum() / (2 * np.pi)
    
    # Vortex cores: where |winding| ≈ 1
    df['Vortex_Core'] = abs(df['Winding_Number']) > 0.8
    
    return df

def detect_vortex_lattice(df, window=20):
    """
    Detect vortex lattice patterns (multiple vortices in a grid)
    
    In BEC: Vortices arrange in triangular/square lattices under rotation
    In Markets: Multiple accumulation zones form grid patterns
    """
    df = calculate_phase_winding(df, window)
    
    # Find vortex cores
    vortex_indices = df[df['Vortex_Core']].index
    
    if len(vortex_indices) < 2:
        return []
    
    # Calculate distances between vortex cores
    vortex_positions = [df.index.get_loc(idx) for idx in vortex_indices]
    vortex_prices = [df.loc[idx, 'Close'] for idx in vortex_indices]
    
    lattice_patterns = []
    
    for i in range(len(vortex_positions) - 1):
        spacing_time = vortex_positions[i+1] - vortex_positions[i]
        spacing_price = abs(vortex_prices[i+1] - vortex_prices[i])
        
        lattice_patterns.append({
            'Start_Index': vortex_indices[i],
            'End_Index': vortex_indices[i+1],
            'Time_Spacing': spacing_time,
            'Price_Spacing': spacing_price,
            'Lattice_Type': 'REGULAR' if 15 < spacing_time < 30 else 'IRREGULAR'
        })
    
    return lattice_patterns

def calculate_vortex_velocity(df, window=20):
    """
    Calculate vortex propagation velocity
    
    In BEC: Vortices drift due to interactions
    In Markets: Accumulation zones migrate (support/resistance levels shift)
    """
    df = calculate_phase_winding(df, window)
    
    vortex_zones = df[df['Vortex_Core']].copy()
    
    if len(vortex_zones) < 2:
        return 0.0
    
    # Calculate drift rate of vortex cores
    vortex_prices = vortex_zones['Close'].values
    vortex_times = range(len(vortex_prices))
    
    if len(vortex_prices) > 1:
        # Linear regression to get drift velocity
        velocity = np.polyfit(vortex_times, vortex_prices, 1)[0]
    else:
        velocity = 0.0
    
    return velocity

def visualize_vortex_field(ticker, df, run_dir=None):
    """
    Visualize the vortex field (phase circulation map)
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12), facecolor='#0f0f0f')
    
    df_viz = df.tail(200).copy()
    df_viz = calculate_phase_winding(df_viz, window=20)
    
    # Plot 1: Price with Vortex Cores
    ax1.set_facecolor('#0f0f0f')
    ax1.plot(df_viz.index, df_viz['Close'], color='cyan', linewidth=2, label='Price')
    
    vortex_cores = df_viz[df_viz['Vortex_Core']]
    if len(vortex_cores) > 0:
        ax1.scatter(vortex_cores.index, vortex_cores['Close'], 
                   color='magenta', s=200, marker='o', edgecolors='white', 
                   linewidths=2, label='Vortex Cores', zorder=10)
    
    ax1.set_title(f'{ticker} - Vortex Core Detection (BEC Theory)', 
                 fontsize=12, fontweight='bold', color='white')
    ax1.set_ylabel('Price ($)', color='white')
    ax1.legend(facecolor='#0f0f0f', edgecolor='white', labelcolor='white')
    ax1.grid(True, alpha=0.3, color='gray')
    ax1.tick_params(colors='white')
    
    # Plot 2: Phase Winding
    ax2.set_facecolor('#0f0f0f')
    ax2.plot(df_viz.index, df_viz['Winding_Number'], color='orange', linewidth=2)
    ax2.axhline(1.0, color='green', linestyle='--', alpha=0.7, label='Vortex (+1)')
    ax2.axhline(-1.0, color='red', linestyle='--', alpha=0.7, label='Anti-Vortex (-1)')
    ax2.axhline(0.0, color='gray', linestyle=':', alpha=0.5)
    
    ax2.set_title('Phase Winding Number', fontsize=12, fontweight='bold', color='white')
    ax2.set_ylabel('Winding #', color='white')
    ax2.legend(facecolor='#0f0f0f', edgecolor='white', labelcolor='white')
    ax2.grid(True, alpha=0.3, color='gray')
    ax2.tick_params(colors='white')
    
    # Plot 3: Phase Field
    ax3.set_facecolor('#0f0f0f')
    ax3.plot(df_viz.index, df_viz['Phase_Unwrapped'], color='purple', linewidth=2)
    ax3.set_title('Market Phase Field (Unwrapped)', fontsize=12, fontweight='bold', color='white')
    ax3.set_ylabel('Phase (rad)', color='white')
    ax3.grid(True, alpha=0.3, color='gray')
    ax3.tick_params(colors='white')
    
    # Plot 4: Momentum-Volatility Phase Space
    ax4.set_facecolor('#0f0f0f')
    ax4.scatter(df_viz['Volatility'], df_viz['Momentum'], 
               c=range(len(df_viz)), cmap='viridis', s=20, alpha=0.6)
    
    # Mark vortex cores in phase space
    if len(vortex_cores) > 0:
        ax4.scatter(vortex_cores['Volatility'], vortex_cores['Momentum'],
                   color='magenta', s=200, marker='X', edgecolors='white', linewidths=2)
    
    ax4.set_xlabel('Volatility', color='white')
    ax4.set_ylabel('Momentum', color='white')
    ax4.set_title('Phase Space (Vortex Cores = Attractors)', 
                 fontsize=12, fontweight='bold', color='white')
    ax4.grid(True, alpha=0.3, color='gray')
    ax4.tick_params(colors='white')
    
    plt.tight_layout()
    from run_utils import create_run_dir
    run_dir = run_dir or create_run_dir("shadow_warp")
    filename = run_dir / f'russell_vortex_{ticker}.png'
    plt.savefig(
                filename,
                dpi=150, bbox_inches='tight', facecolor='#0f0f0f')
    plt.close()
    print(f"✓ Saved vortex analysis: {filename}")

# Integration function
def analyze_vortex_dynamics(ticker, df):
    """
    Complete vortex analysis
    """
    df = calculate_phase_winding(df, window=50)
    
    lattice = detect_vortex_lattice(df, window=20)
    velocity = calculate_vortex_velocity(df, window=20)
    
    current_winding = df['Winding_Number'].iloc[-1]
    vortex_active = df['Vortex_Core'].iloc[-1]
    
    return {
        'Ticker': ticker,
        'Current_Winding': current_winding,
        'Vortex_Active': vortex_active,
        'Lattice_Patterns': len(lattice),
        'Vortex_Velocity': velocity,
        'Interpretation': 'VORTEX CORE (Accumulation)' if vortex_active else 'FREE FLOW'
    }

