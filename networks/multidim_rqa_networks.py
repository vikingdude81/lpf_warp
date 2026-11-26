
"""
Multidimensional Recurrence Quantification Analysis (RQA) Networks

Based on: https://complexity-methods.github.io/book/networks-based-on-multidimensional-rqa.html

Extends recurrence networks to analyze coupled dynamical systems by:
1. Joint recurrence plots (cross-recurrence between multiple variables)
2. Multidimensional recurrence networks
3. Synchronization detection across multivariate time series
4. Coupled attractor analysis
"""

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform, cdist
from typing import Tuple, Dict, List, Optional
import os

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAVE_PLOTLY = True
except ImportError:
    HAVE_PLOTLY = False


# ==================== JOINT RECURRENCE PLOTS ====================

def compute_joint_recurrence_plot(embedded_x: np.ndarray, 
                                  embedded_y: np.ndarray,
                                  epsilon: float = None,
                                  method: str = 'min') -> np.ndarray:
    """
    Compute Joint Recurrence Plot (JRP) between two embedded time series.
    
    JRP(i,j) = 1 if both x_i ≈ x_j AND y_i ≈ y_j
    
    Methods:
    - 'min': min(R_x, R_y) - strictest
    - 'mult': R_x * R_y - product
    - 'and': logical AND
    
    Args:
        embedded_x: Phase space embedding of first series
        embedded_y: Phase space embedding of second series
        epsilon: Recurrence threshold (if None, auto-compute)
        method: Combination method for recurrence matrices
        
    Returns:
        Joint recurrence matrix
    """
    N = len(embedded_x)
    
    # Compute individual recurrence matrices
    dist_x = squareform(pdist(embedded_x))
    dist_y = squareform(pdist(embedded_y))
    
    if epsilon is None:
        # Use 10% of max distance as threshold
        epsilon = 0.1 * max(np.max(dist_x), np.max(dist_y))
    
    R_x = (dist_x < epsilon).astype(float)
    R_y = (dist_y < epsilon).astype(float)
    
    # Combine recurrence matrices
    if method == 'min':
        JRP = np.minimum(R_x, R_y)
    elif method == 'mult':
        JRP = R_x * R_y
    elif method == 'and':
        JRP = (R_x * R_y > 0).astype(float)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return JRP


def compute_cross_recurrence_plot(embedded_x: np.ndarray,
                                  embedded_y: np.ndarray,
                                  epsilon: float = None) -> np.ndarray:
    """
    Compute Cross Recurrence Plot (CRP) between two embedded time series.
    
    CRP measures when state x_i is close to state y_j (asymmetric).
    
    Args:
        embedded_x: Phase space embedding of first series
        embedded_y: Phase space embedding of second series
        epsilon: Recurrence threshold
        
    Returns:
        Cross recurrence matrix
    """
    # Handle different embedding dimensions by using common dimension
    dim_x = embedded_x.shape[1]
    dim_y = embedded_y.shape[1]
    
    if dim_x != dim_y:
        # Use the minimum dimension for comparison
        min_dim = min(dim_x, dim_y)
        embedded_x = embedded_x[:, :min_dim]
        embedded_y = embedded_y[:, :min_dim]
    
    # Cross-distance matrix
    dist_cross = cdist(embedded_x, embedded_y)
    
    if epsilon is None:
        epsilon = 0.1 * np.max(dist_cross)
    
    CRP = (dist_cross < epsilon).astype(float)
    
    return CRP


# ==================== MULTIDIMENSIONAL RQA METRICS ====================

def calculate_joint_rqa_metrics(JRP: np.ndarray) -> Dict[str, float]:
    """
    Calculate RQA metrics from Joint Recurrence Plot.
    
    Metrics:
    - Joint Recurrence Rate (JRR): Fraction of joint recurrences
    - Joint Determinism (JDET): Diagonal line structures
    - Joint Laminarity (JLAM): Vertical line structures
    - Synchronization Index: Strength of coupling
    
    Args:
        JRP: Joint recurrence plot
        
    Returns:
        Dictionary of joint RQA metrics
    """
    N = JRP.shape[0]
    
    # Joint Recurrence Rate
    JRR = np.sum(JRP) / (N * N)
    
    # Diagonal line analysis
    diagonal_lines = []
    for offset in range(-N+1, N):
        diag = np.diagonal(JRP, offset=offset)
        current_length = 0
        for val in diag:
            if val == 1:
                current_length += 1
            else:
                if current_length >= 2:
                    diagonal_lines.append(current_length)
                current_length = 0
        if current_length >= 2:
            diagonal_lines.append(current_length)
    
    # Vertical line analysis
    vertical_lines = []
    for col in range(N):
        current_length = 0
        for val in JRP[:, col]:
            if val == 1:
                current_length += 1
            else:
                if current_length >= 2:
                    vertical_lines.append(current_length)
                current_length = 0
        if current_length >= 2:
            vertical_lines.append(current_length)
    
    # Calculate metrics
    total_rec = np.sum(JRP)
    
    if diagonal_lines:
        JDET = sum(diagonal_lines) / total_rec if total_rec > 0 else 0.0
        J_L_max = max(diagonal_lines)
    else:
        JDET = 0.0
        J_L_max = 0
    
    if vertical_lines:
        JLAM = sum(vertical_lines) / total_rec if total_rec > 0 else 0.0
    else:
        JLAM = 0.0
    
    # Synchronization index (from diagonal dominance)
    sync_index = JDET if diagonal_lines else 0.0
    
    return {
        'joint_recurrence_rate': JRR,
        'joint_determinism': JDET,
        'joint_laminarity': JLAM,
        'joint_max_line': J_L_max,
        'synchronization_index': sync_index
    }


def calculate_cross_rqa_metrics(CRP: np.ndarray) -> Dict[str, float]:
    """
    Calculate Cross-RQA metrics from Cross Recurrence Plot.
    
    Measures directional coupling strength.
    
    Args:
        CRP: Cross recurrence plot
        
    Returns:
        Dictionary of cross-RQA metrics
    """
    N, M = CRP.shape
    
    # Cross Recurrence Rate
    CRR = np.sum(CRP) / (N * M)
    
    # Diagonal line analysis (same as RQA)
    diagonal_lines = []
    max_offset = min(N, M) - 1
    for offset in range(-max_offset, max_offset + 1):
        if offset >= 0:
            diag = np.diagonal(CRP, offset=offset)
        else:
            diag = np.diagonal(CRP.T, offset=-offset)
        
        current_length = 0
        for val in diag:
            if val == 1:
                current_length += 1
            else:
                if current_length >= 2:
                    diagonal_lines.append(current_length)
                current_length = 0
        if current_length >= 2:
            diagonal_lines.append(current_length)
    
    total_rec = np.sum(CRP)
    
    if diagonal_lines:
        CDET = sum(diagonal_lines) / total_rec if total_rec > 0 else 0.0
    else:
        CDET = 0.0
    
    return {
        'cross_recurrence_rate': CRR,
        'cross_determinism': CDET,
        'coupling_strength': CDET  # Proxy for directional coupling
    }


# ==================== MULTIDIMENSIONAL RECURRENCE NETWORKS ====================

def build_multidim_recurrence_network(embedded_series: List[np.ndarray],
                                     epsilon: float = None,
                                     method: str = 'joint') -> nx.Graph:
    """
    Build multidimensional recurrence network from multiple time series.
    
    Each node represents a time point, edges connect jointly recurrent states.
    
    Args:
        embedded_series: List of phase space embeddings for each variable
        epsilon: Recurrence threshold
        method: 'joint' (all must recur) or 'union' (any can recur)
        
    Returns:
        Multidimensional recurrence network
    """
    n_series = len(embedded_series)
    N = len(embedded_series[0])
    
    # Compute recurrence matrices for each series
    recurrence_matrices = []
    for embedded in embedded_series:
        distances = squareform(pdist(embedded))
        if epsilon is None:
            eps = 0.1 * np.max(distances)
        else:
            eps = epsilon
        R = (distances < eps).astype(float)
        recurrence_matrices.append(R)
    
    # Combine recurrence matrices
    if method == 'joint':
        # Joint recurrence: all series must recur
        combined = recurrence_matrices[0].copy()
        for R in recurrence_matrices[1:]:
            combined = np.minimum(combined, R)
    elif method == 'union':
        # Union: any series recurs
        combined = recurrence_matrices[0].copy()
        for R in recurrence_matrices[1:]:
            combined = np.maximum(combined, R)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Build network
    G = nx.Graph()
    G.add_nodes_from(range(N))
    
    for i in range(N):
        for j in range(i + 1, N):
            if combined[i, j] > 0:
                G.add_edge(i, j, weight=float(combined[i, j]))
    
    return G


def calculate_multidim_network_metrics(G: nx.Graph,
                                       embedded_series: List[np.ndarray]) -> Dict[str, any]:
    """
    Calculate metrics for multidimensional recurrence network.
    
    Extends standard network metrics with multivariate synchronization measures.
    
    Args:
        G: Multidimensional recurrence network
        embedded_series: List of embeddings
        
    Returns:
        Dictionary of network metrics
    """
    from recurrence_networks import calculate_recurrence_network_metrics
    
    # Standard network metrics
    metrics = calculate_recurrence_network_metrics(G)
    
    # Add multidimensional-specific metrics
    n_series = len(embedded_series)
    metrics['n_variables'] = n_series
    
    # Collective synchronization (from transitivity)
    metrics['collective_sync'] = metrics['transitivity']
    
    # Network entropy (uncertainty in state transitions)
    degrees = dict(G.degree(weight='weight'))
    if degrees:
        degree_vals = np.array(list(degrees.values()))
        degree_probs = degree_vals / np.sum(degree_vals)
        degree_probs = degree_probs[degree_probs > 0]
        metrics['network_entropy'] = -np.sum(degree_probs * np.log(degree_probs))
    else:
        metrics['network_entropy'] = 0.0
    
    return metrics


# ==================== COUPLING ANALYSIS ====================

def analyze_pairwise_coupling(series_dict: Dict[str, pd.Series],
                              tau_dict: Dict[str, int],
                              m_dict: Dict[str, int],
                              epsilon: float = None) -> pd.DataFrame:
    """
    Analyze pairwise coupling between all series using joint RQA.
    
    Args:
        series_dict: Dictionary of {name: time_series}
        tau_dict: Dictionary of {name: time_delay}
        m_dict: Dictionary of {name: embedding_dimension}
        epsilon: Recurrence threshold
        
    Returns:
        DataFrame with pairwise coupling metrics
    """
    from psr_analysis import phase_space_reconstruction
    
    results = []
    tickers = list(series_dict.keys())
    
    for i, ticker_i in enumerate(tickers):
        for j, ticker_j in enumerate(tickers):
            if i >= j:  # Skip diagonal and duplicates
                continue
            
            # Reconstruct phase spaces
            embedded_i = phase_space_reconstruction(
                series_dict[ticker_i].values,
                tau_dict[ticker_i],
                m_dict[ticker_i]
            )
            
            embedded_j = phase_space_reconstruction(
                series_dict[ticker_j].values,
                tau_dict[ticker_j],
                m_dict[ticker_j]
            )
            
            # Align lengths
            min_len = min(len(embedded_i), len(embedded_j))
            embedded_i = embedded_i[:min_len]
            embedded_j = embedded_j[:min_len]
            
            # Compute joint recurrence plot
            JRP = compute_joint_recurrence_plot(embedded_i, embedded_j, epsilon)
            
            # Calculate joint RQA metrics
            joint_metrics = calculate_joint_rqa_metrics(JRP)
            
            # Compute cross recurrence (directional)
            CRP_ij = compute_cross_recurrence_plot(embedded_i, embedded_j, epsilon)
            CRP_ji = compute_cross_recurrence_plot(embedded_j, embedded_i, epsilon)
            
            cross_metrics_ij = calculate_cross_rqa_metrics(CRP_ij)
            cross_metrics_ji = calculate_cross_rqa_metrics(CRP_ji)
            
            result = {
                'ticker_i': ticker_i,
                'ticker_j': ticker_j,
                'joint_recurrence_rate': joint_metrics['joint_recurrence_rate'],
                'joint_determinism': joint_metrics['joint_determinism'],
                'synchronization_index': joint_metrics['synchronization_index'],
                'coupling_i_to_j': cross_metrics_ij['coupling_strength'],
                'coupling_j_to_i': cross_metrics_ji['coupling_strength'],
                'coupling_asymmetry': abs(cross_metrics_ij['coupling_strength'] - 
                                        cross_metrics_ji['coupling_strength'])
            }
            
            results.append(result)
    
    return pd.DataFrame(results)


# ==================== ROLLING WINDOW ANALYSIS ====================

def analyze_multidim_rqa_rolling(series_dict: Dict[str, pd.Series],
                                 tau_dict: Dict[str, int],
                                 m_dict: Dict[str, int],
                                 window: int = 250,
                                 step: int = 20,
                                 epsilon: float = None) -> pd.DataFrame:
    """
    Perform rolling window multidimensional RQA network analysis.
    
    Args:
        series_dict: Dictionary of time series
        tau_dict: Dictionary of time delays
        m_dict: Dictionary of embedding dimensions
        window: Window size
        step: Step size
        epsilon: Recurrence threshold
        
    Returns:
        DataFrame with time-varying multidimensional metrics
    """
    from psr_analysis import phase_space_reconstruction
    
    results = []
    
    # Align all series to common dates
    common_dates = None
    for series in series_dict.values():
        if common_dates is None:
            common_dates = series.index
        else:
            common_dates = common_dates.intersection(series.index)
    
    for i in range(0, len(common_dates) - window + 1, step):
        window_dates = common_dates[i : i + window]
        
        # Reconstruct phase spaces for all series in this window
        embedded_list = []
        for ticker, series in series_dict.items():
            window_data = series.loc[window_dates].values
            
            if len(window_data) < 100:
                continue
            
            embedded = phase_space_reconstruction(
                window_data,
                tau_dict[ticker],
                m_dict[ticker]
            )
            embedded_list.append(embedded)
        
        if len(embedded_list) < 2:
            continue
        
        # Align lengths
        min_len = min(len(e) for e in embedded_list)
        embedded_list = [e[:min_len] for e in embedded_list]
        
        # Build multidimensional network
        G = build_multidim_recurrence_network(embedded_list, epsilon, method='joint')
        
        # Calculate metrics
        metrics = calculate_multidim_network_metrics(G, embedded_list)
        
        result = {
            'date': window_dates[-1],
            'n_nodes': metrics['n_nodes'],
            'n_edges': metrics['n_edges'],
            'density': metrics['density'],
            'collective_sync': metrics['collective_sync'],
            'modularity': metrics['modularity'],
            'network_entropy': metrics['network_entropy'],
            'n_variables': metrics['n_variables']
        }
        
        results.append(result)
    
    return pd.DataFrame(results)


# ==================== VISUALIZATION ====================

def plot_joint_recurrence_plot(JRP: np.ndarray,
                               ticker_i: str,
                               ticker_j: str,
                               title: str = None,
                               save_path: str = None):
    """Plot Joint Recurrence Plot."""
    if title is None:
        title = f"Joint Recurrence Plot: {ticker_i} & {ticker_j}"
    
    plt.figure(figsize=(10, 10))
    plt.imshow(JRP, cmap='binary', origin='lower')
    plt.xlabel(f'Time Index ({ticker_i} & {ticker_j})')
    plt.ylabel(f'Time Index ({ticker_i} & {ticker_j})')
    plt.title(title)
    plt.colorbar(label='Joint Recurrence')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_coupling_network(coupling_df: pd.DataFrame,
                         title: str = "Pairwise Coupling Network",
                         save_path: str = None):
    """
    Visualize pairwise coupling as a network graph.
    
    Edge width = synchronization index
    Edge color = coupling asymmetry
    """
    G = nx.Graph()
    
    # Add edges with weights
    for _, row in coupling_df.iterrows():
        G.add_edge(
            row['ticker_i'],
            row['ticker_j'],
            weight=row['synchronization_index'],
            asymmetry=row['coupling_asymmetry']
        )
    
    plt.figure(figsize=(14, 12))
    pos = nx.spring_layout(G, k=2, iterations=50)
    
    # Draw edges with width = sync strength, color = asymmetry
    edges = G.edges()
    weights = [G[u][v]['weight'] * 10 for u, v in edges]
    asymmetries = [G[u][v]['asymmetry'] for u, v in edges]
    
    nx.draw_networkx_edges(G, pos, width=weights, edge_color=asymmetries,
                          edge_cmap=plt.cm.RdYlBu_r, alpha=0.7)
    
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_size=1000, node_color='lightblue',
                          edgecolors='black', linewidths=2)
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_multidim_evolution(results_df: pd.DataFrame,
                            save_path: str = None):
    """Plot evolution of multidimensional RQA network metrics."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Multidimensional RQA Network Evolution', 
                 fontsize=14, fontweight='bold')
    
    metrics = [
        ('collective_sync', 'Collective Synchronization', 'blue'),
        ('modularity', 'Modularity', 'red'),
        ('network_entropy', 'Network Entropy', 'green'),
        ('density', 'Network Density', 'purple')
    ]
    
    for idx, (metric, label, color) in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        if metric in results_df.columns:
            ax.plot(results_df['date'], results_df[metric], 
                   color=color, linewidth=2)
            ax.set_xlabel('Date')
            ax.set_ylabel(label)
            ax.set_title(label)
            ax.grid(True, alpha=0.3)
            ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


if __name__ == "__main__":
    print("Multidimensional RQA Networks Module")
    print("Based on: https://complexity-methods.github.io/book/networks-based-on-multidimensional-rqa.html")
    print("\nKey Functions:")
    print("  • compute_joint_recurrence_plot() - Joint recurrence between series")
    print("  • compute_cross_recurrence_plot() - Directional cross-recurrence")
    print("  • build_multidim_recurrence_network() - Network from multiple series")
    print("  • analyze_pairwise_coupling() - Coupling strength analysis")
    print("  • analyze_multidim_rqa_rolling() - Time-varying analysis")
