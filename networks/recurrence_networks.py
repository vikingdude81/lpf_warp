
"""
Recurrence Networks Analysis

Implements the framework from:
https://complexity-methods.github.io/book/recurrence-networks.html

Converts recurrence plots into networks to analyze:
- Network topology of dynamical systems
- Community structure in phase space
- Transition patterns between states
- Synchronization and coupling analysis
"""

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from typing import Tuple, Dict, List
import os

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAVE_PLOTLY = True
except ImportError:
    HAVE_PLOTLY = False


# ==================== RECURRENCE NETWORK CONSTRUCTION ====================

def build_recurrence_network(embedded: np.ndarray, 
                             epsilon: float = None,
                             k_nearest: int = None,
                             method: str = 'epsilon') -> nx.Graph:
    """
    Build recurrence network from phase space reconstruction.
    
    Methods:
    - 'epsilon': ε-recurrence (fixed threshold)
    - 'knn': k-nearest neighbors (adaptive)
    - 'mutual_knn': Mutual k-nearest neighbors (symmetric)
    
    Args:
        embedded: Phase space embedded vectors
        epsilon: Distance threshold for ε-recurrence
        k_nearest: Number of nearest neighbors
        method: Network construction method
        
    Returns:
        NetworkX graph representing recurrence network
    """
    N = len(embedded)
    distances = squareform(pdist(embedded))
    
    G = nx.Graph()
    G.add_nodes_from(range(N))
    
    if method == 'epsilon':
        # ε-recurrence network
        if epsilon is None:
            epsilon = 0.1 * np.max(distances)
        
        for i in range(N):
            for j in range(i + 1, N):
                if distances[i, j] < epsilon:
                    G.add_edge(i, j, weight=1.0 / (1.0 + distances[i, j]))
    
    elif method == 'knn':
        # k-nearest neighbors network
        if k_nearest is None:
            k_nearest = int(np.sqrt(N))
        
        for i in range(N):
            # Find k nearest neighbors
            neighbor_dists = distances[i, :]
            neighbor_dists[i] = np.inf  # Exclude self
            nearest_idx = np.argsort(neighbor_dists)[:k_nearest]
            
            for j in nearest_idx:
                G.add_edge(i, j, weight=1.0 / (1.0 + distances[i, j]))
    
    elif method == 'mutual_knn':
        # Mutual k-nearest neighbors (symmetric)
        if k_nearest is None:
            k_nearest = int(np.sqrt(N))
        
        # Build adjacency matrix for k-NN
        knn_matrix = np.zeros((N, N), dtype=bool)
        for i in range(N):
            neighbor_dists = distances[i, :]
            neighbor_dists[i] = np.inf
            nearest_idx = np.argsort(neighbor_dists)[:k_nearest]
            knn_matrix[i, nearest_idx] = True
        
        # Keep only mutual connections
        mutual_matrix = knn_matrix & knn_matrix.T
        
        for i in range(N):
            for j in range(i + 1, N):
                if mutual_matrix[i, j]:
                    G.add_edge(i, j, weight=1.0 / (1.0 + distances[i, j]))
    
    return G


# ==================== NETWORK MEASURES ====================

def calculate_recurrence_network_metrics(G: nx.Graph) -> Dict[str, float]:
    """
    Calculate global network metrics for recurrence network.
    
    Metrics:
    - Transitivity: Clustering coefficient (local structure)
    - Assortativity: Degree correlation (hub connectivity)
    - Average path length: Global efficiency
    - Network diameter: Maximum separation
    - Modularity: Community structure strength
    
    Returns:
        Dictionary of network metrics
    """
    metrics = {}
    
    # Basic properties
    metrics['n_nodes'] = G.number_of_nodes()
    metrics['n_edges'] = G.number_of_edges()
    metrics['density'] = nx.density(G)
    
    # Clustering and transitivity
    metrics['transitivity'] = nx.transitivity(G)
    metrics['avg_clustering'] = nx.average_clustering(G, weight='weight')
    
    # Degree statistics
    degrees = dict(G.degree(weight='weight'))
    metrics['avg_degree'] = np.mean(list(degrees.values()))
    metrics['degree_std'] = np.std(list(degrees.values()))
    
    # Assortativity (degree correlation)
    try:
        metrics['assortativity'] = nx.degree_assortativity_coefficient(G, weight='weight')
    except:
        metrics['assortativity'] = 0.0
    
    # Path-based metrics (on largest component)
    if nx.is_connected(G):
        metrics['avg_path_length'] = nx.average_shortest_path_length(G, weight=None)
        metrics['diameter'] = nx.diameter(G)
        metrics['efficiency'] = nx.global_efficiency(G)
    else:
        # Use largest connected component
        largest_cc = max(nx.connected_components(G), key=len)
        G_cc = G.subgraph(largest_cc).copy()
        
        metrics['avg_path_length'] = nx.average_shortest_path_length(G_cc, weight=None)
        metrics['diameter'] = nx.diameter(G_cc)
        metrics['efficiency'] = nx.global_efficiency(G_cc)
        metrics['n_components'] = nx.number_connected_components(G)
        metrics['largest_component_size'] = len(largest_cc) / G.number_of_nodes()
    
    # Community detection
    try:
        communities = nx.community.greedy_modularity_communities(G, weight='weight')
        metrics['n_communities'] = len(communities)
        metrics['modularity'] = nx.community.modularity(G, communities, weight='weight')
    except:
        metrics['n_communities'] = 0
        metrics['modularity'] = 0.0
    
    return metrics


def calculate_node_recurrence_metrics(G: nx.Graph) -> pd.DataFrame:
    """
    Calculate node-level metrics for recurrence network.
    
    Node metrics reveal:
    - Central states in phase space (high degree)
    - Bridge states (high betweenness)
    - Influential states (high eigenvector centrality)
    
    Returns:
        DataFrame with node-level metrics
    """
    metrics = []
    
    # Centrality measures
    degree_cent = dict(G.degree(weight='weight'))
    betweenness_cent = nx.betweenness_centrality(G, weight='weight')
    closeness_cent = nx.closeness_centrality(G, distance='weight')
    eigenvector_cent = nx.eigenvector_centrality_numpy(G, weight='weight')
    
    # Clustering coefficient
    clustering = nx.clustering(G, weight='weight')
    
    for node in G.nodes():
        metrics.append({
            'node': node,
            'degree': degree_cent[node],
            'betweenness': betweenness_cent[node],
            'closeness': closeness_cent[node],
            'eigenvector': eigenvector_cent[node],
            'clustering': clustering[node]
        })
    
    return pd.DataFrame(metrics)


# ==================== TRANSITION ANALYSIS ====================

def analyze_state_transitions(G: nx.Graph, 
                              time_series: np.ndarray = None) -> Dict[str, any]:
    """
    Analyze transition patterns in recurrence network.
    
    If time_series provided, computes directional transition statistics.
    
    Returns:
        Dictionary with transition metrics
    """
    results = {}
    
    # Degree distribution (state visitation frequency)
    degrees = [d for n, d in G.degree(weight='weight')]
    results['degree_distribution'] = {
        'mean': np.mean(degrees),
        'std': np.std(degrees),
        'entropy': -np.sum(np.histogram(degrees, bins=20, density=True)[0] * 
                          np.log(np.histogram(degrees, bins=20, density=True)[0] + 1e-10))
    }
    
    # Community persistence (how long states stay in same community)
    try:
        communities = nx.community.greedy_modularity_communities(G, weight='weight')
        community_map = {node: i for i, comm in enumerate(communities) for node in comm}
        
        if time_series is not None:
            # Track community transitions over time
            transitions = []
            for i in range(len(time_series) - 1):
                if i in community_map and i+1 in community_map:
                    if community_map[i] != community_map[i+1]:
                        transitions.append(1)
                    else:
                        transitions.append(0)
            
            results['community_transition_rate'] = np.mean(transitions) if transitions else 0.0
        
        results['n_communities'] = len(communities)
    except:
        results['n_communities'] = 0
        results['community_transition_rate'] = 0.0
    
    return results


# ==================== SYNCHRONIZATION ANALYSIS ====================

def detect_synchronized_states(G: nx.Graph, 
                               threshold_percentile: float = 90) -> List[int]:
    """
    Detect highly synchronized states (high-degree nodes in recurrence network).
    
    These represent regions of phase space where the system frequently returns.
    
    Args:
        G: Recurrence network
        threshold_percentile: Percentile for high-degree threshold
        
    Returns:
        List of node indices representing synchronized states
    """
    degrees = dict(G.degree(weight='weight'))
    threshold = np.percentile(list(degrees.values()), threshold_percentile)
    
    synchronized_states = [node for node, deg in degrees.items() if deg >= threshold]
    
    return synchronized_states


def calculate_phase_coherence(G: nx.Graph, embedded: np.ndarray) -> float:
    """
    Calculate phase coherence using network structure.
    
    High coherence = system spends time in well-defined regions (attractors).
    Low coherence = system explores phase space uniformly.
    
    Returns:
        Coherence measure [0, 1]
    """
    # Use clustering coefficient as proxy for phase coherence
    avg_clustering = nx.average_clustering(G, weight='weight')
    
    # Normalize by theoretical maximum (complete graph)
    N = G.number_of_nodes()
    max_clustering = 1.0
    
    coherence = avg_clustering / max_clustering
    
    return coherence


# ==================== ROLLING WINDOW ANALYSIS ====================

def analyze_recurrence_networks_rolling(series: pd.Series, 
                                       tau: int, 
                                       m: int,
                                       window: int = 250,
                                       step: int = 20,
                                       method: str = 'epsilon') -> pd.DataFrame:
    """
    Build recurrence networks in rolling windows to track evolving dynamics.
    
    Args:
        series: Time series
        tau: Time delay
        m: Embedding dimension
        window: Window size
        step: Step size
        method: Network construction method
        
    Returns:
        DataFrame with network metrics over time
    """
    from psr_analysis import phase_space_reconstruction
    
    results = []
    dates = series.index
    values = series.values
    
    for i in range(0, len(dates) - window + 1, step):
        window_dates = dates[i : i + window]
        window_data = values[i : i + window]
        
        if len(window_data) < 100:
            continue
        
        # Reconstruct phase space
        embedded = phase_space_reconstruction(window_data, tau, m)
        
        if len(embedded) < 50:
            continue
        
        # Build recurrence network
        G = build_recurrence_network(embedded, method=method)
        
        # Calculate metrics
        metrics = calculate_recurrence_network_metrics(G)
        transition_metrics = analyze_state_transitions(G)
        
        # Phase coherence
        coherence = calculate_phase_coherence(G, embedded)
        
        result = {
            'date': window_dates[-1],
            'n_nodes': metrics['n_nodes'],
            'n_edges': metrics['n_edges'],
            'density': metrics['density'],
            'transitivity': metrics['transitivity'],
            'avg_clustering': metrics['avg_clustering'],
            'assortativity': metrics['assortativity'],
            'n_communities': metrics['n_communities'],
            'modularity': metrics['modularity'],
            'phase_coherence': coherence,
            'degree_entropy': transition_metrics['degree_distribution']['entropy']
        }
        
        if 'avg_path_length' in metrics:
            result['avg_path_length'] = metrics['avg_path_length']
            result['diameter'] = metrics['diameter']
        
        results.append(result)
    
    return pd.DataFrame(results)


# ==================== VISUALIZATION ====================

def plot_recurrence_network(G: nx.Graph, 
                           pos: dict = None,
                           title: str = "Recurrence Network",
                           save_path: str = None):
    """Plot recurrence network with node sizes by degree."""
    if pos is None:
        pos = nx.spring_layout(G, k=2, iterations=50)
    
    degrees = dict(G.degree(weight='weight'))
    node_sizes = [degrees[node] * 20 + 50 for node in G.nodes()]
    degree_values = list(degrees.values())
    
    fig, ax = plt.subplots(figsize=(14, 11))
    
    # Draw network
    nodes = nx.draw_networkx_nodes(G, pos, node_size=node_sizes, 
                          node_color=degree_values,
                          cmap='viridis', alpha=0.7, ax=ax)
    nx.draw_networkx_edges(G, pos, alpha=0.2, width=0.5, ax=ax)
    
    # Add colorbar with explanation
    cbar = plt.colorbar(nodes, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Node Degree (# of recurrences)', rotation=270, labelpad=20, fontsize=11)
    
    # Add title with explanation
    ax.set_title(title + '\n' + 
                 'Each dot = a state in phase space (time point)\n' +
                 'Color/Size = How often the system returns to that state\n' +
                 'Bright/Large = Attractors (frequently visited states)',
                 fontsize=12, fontweight='bold', pad=20)
    
    # Add legend text
    legend_text = (
        'INTERPRETATION:\n'
        '• Clusters of bright nodes = Attractor regions\n'
        '• Dense connections = Synchronized dynamics\n'
        '• Isolated nodes = Rare/transient states\n'
        '• Bridge nodes = Transition states between regimes'
    )
    ax.text(0.02, 0.98, legend_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax.axis('off')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_network_metrics_evolution(results_df: pd.DataFrame,
                                   save_path: str = None):
    """Plot evolution of recurrence network metrics."""
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle('Recurrence Network Evolution', fontsize=14, fontweight='bold')
    
    metrics = [
        ('transitivity', 'Transitivity', 'blue'),
        ('modularity', 'Modularity', 'red'),
        ('phase_coherence', 'Phase Coherence', 'green'),
        ('degree_entropy', 'Degree Entropy', 'purple'),
        ('n_communities', 'Number of Communities', 'orange'),
        ('assortativity', 'Assortativity', 'brown')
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


def plot_interactive_recurrence_network(G: nx.Graph,
                                       embedded: np.ndarray = None,
                                       title: str = "Interactive Recurrence Network",
                                       save_path: str = None):
    """Create interactive 3D recurrence network visualization."""
    if not HAVE_PLOTLY:
        print("Plotly not available")
        return
    
    # Layout
    pos = nx.spring_layout(G, dim=3, k=2, iterations=50)
    
    # Extract coordinates
    edge_x = []
    edge_y = []
    edge_z = []
    
    for edge in G.edges():
        x0, y0, z0 = pos[edge[0]]
        x1, y1, z1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        edge_z.extend([z0, z1, None])
    
    edge_trace = go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z,
        mode='lines',
        line=dict(color='gray', width=1),
        hoverinfo='none',
        showlegend=False
    )
    
    # Node trace
    node_x = []
    node_y = []
    node_z = []
    node_text = []
    node_size = []
    
    degrees = dict(G.degree(weight='weight'))
    
    for node in G.nodes():
        x, y, z = pos[node]
        node_x.append(x)
        node_y.append(y)
        node_z.append(z)
        node_size.append(degrees[node] * 2 + 5)
        
        # Classify node type
        deg = degrees[node]
        if deg > np.percentile(list(degrees.values()), 90):
            node_type = "Attractor (High recurrence)"
        elif deg > np.percentile(list(degrees.values()), 50):
            node_type = "Moderate recurrence"
        else:
            node_type = "Rare/Transient state"
        
        node_text.append(f"State {node}<br>Degree: {degrees[node]:.2f}<br>Type: {node_type}")
    
    node_trace = go.Scatter3d(
        x=node_x, y=node_y, z=node_z,
        mode='markers',
        marker=dict(
            size=node_size,
            color=list(degrees.values()),
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Degree"),
            line=dict(width=0.5, color='white')
        ),
        text=node_text,
        hovertemplate='%{text}<extra></extra>',
        showlegend=False
    )
    
    fig = go.Figure(data=[edge_trace, node_trace])
    
    fig.update_layout(
        title=title,
        showlegend=False,
        scene=dict(
            xaxis=dict(showticklabels=False, showgrid=False),
            yaxis=dict(showticklabels=False, showgrid=False),
            zaxis=dict(showticklabels=False, showgrid=False),
            bgcolor='white'
        ),
        width=900,
        height=700
    )
    
    if save_path:
        fig.write_html(save_path)
        print(f"Saved: {save_path}")
    else:
        fig.show()


if __name__ == "__main__":
    print("Recurrence Networks Analysis Module")
    print("Based on: https://complexity-methods.github.io/book/recurrence-networks.html")
    print("\nKey Functions:")
    print("  • build_recurrence_network() - Convert recurrence to network")
    print("  • calculate_recurrence_network_metrics() - Global network measures")
    print("  • analyze_state_transitions() - Transition pattern analysis")
    print("  • detect_synchronized_states() - Find attractor regions")
    print("  • analyze_recurrence_networks_rolling() - Time-varying analysis")
