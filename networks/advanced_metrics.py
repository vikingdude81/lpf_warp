
"""
Advanced Network Metrics for Stock Market Analysis

This module implements sophisticated graph-based features:
- #3: Advanced Network Metrics (clustering, assortativity, entropy)
- #8: Graph-Specific Enhancements (community persistence, centrality momentum, edge stability)
"""

import pandas as pd
import numpy as np
import networkx as nx
from scipy.stats import entropy
from typing import Dict, List, Tuple


# ==================== #3: ADVANCED NETWORK METRICS ====================

def calculate_clustering_coefficient(G: nx.Graph) -> Dict[str, float]:
    """
    Calculate clustering coefficient for each node.
    Measures how much neighbors of a node tend to cluster together.
    """
    return nx.clustering(G, weight='weight')


def calculate_network_assortativity(G: nx.Graph, node_attributes: Dict[str, float]) -> float:
    """
    Calculate assortativity: do similar nodes connect to each other?
    For stocks, we'll measure if high-volatility stocks cluster together.
    """
    # Set node attributes
    nx.set_node_attributes(G, node_attributes, 'attribute')
    
    try:
        assortativity = nx.attribute_assortativity_coefficient(G, 'attribute')
        return assortativity
    except:
        return 0.0


def calculate_information_entropy(edge_weights: List[float]) -> float:
    """
    Calculate Shannon entropy of edge weight distribution.
    High entropy = more uncertainty in network structure.
    """
    if len(edge_weights) == 0:
        return 0.0
    
    # Normalize weights to probability distribution
    weights = np.array(edge_weights)
    weights = weights / weights.sum()
    
    return entropy(weights)


def calculate_percolation_threshold(G: nx.Graph, steps: int = 10) -> Dict[str, float]:
    """
    Measure how robust the network is to node removal.
    Simulates progressive removal of high-centrality nodes.
    """
    if G.number_of_nodes() == 0:
        return {'threshold': 0.0, 'largest_component_size': 0}
    
    # Get eigenvector centrality
    try:
        centrality = nx.eigenvector_centrality_numpy(G, weight='weight')
    except:
        return {'threshold': 0.0, 'largest_component_size': G.number_of_nodes()}
    
    # Sort nodes by centrality (descending)
    sorted_nodes = sorted(centrality.items(), key=lambda x: x[1], reverse=True)
    
    original_size = G.number_of_nodes()
    G_copy = G.copy()
    
    # Remove nodes progressively
    for i, (node, _) in enumerate(sorted_nodes):
        G_copy.remove_node(node)
        
        # Check if network fragments
        if nx.number_connected_components(G_copy) > 1:
            threshold = (i + 1) / original_size
            largest_cc = max(nx.connected_components(G_copy), key=len)
            return {
                'threshold': threshold,
                'largest_component_size': len(largest_cc)
            }
    
    return {
        'threshold': 1.0,
        'largest_component_size': 0
    }


# ==================== #8: GRAPH-SPECIFIC ENHANCEMENTS ====================

def track_community_persistence(node_metrics_df: pd.DataFrame) -> pd.DataFrame:
    """
    Track how long stocks stay in the same community.
    Returns persistence scores for each stock.
    """
    persistence_records = []
    
    for ticker in node_metrics_df['ticker'].unique():
        ticker_data = node_metrics_df[node_metrics_df['ticker'] == ticker].sort_values('date')
        
        if len(ticker_data) < 2:
            continue
        
        # Calculate community transition frequency
        communities = ticker_data['community'].values
        transitions = sum(1 for i in range(1, len(communities)) if communities[i] != communities[i-1])
        
        persistence_score = 1 - (transitions / (len(communities) - 1)) if len(communities) > 1 else 1.0
        
        persistence_records.append({
            'ticker': ticker,
            'community_transitions': transitions,
            'persistence_score': persistence_score,
            'avg_community_size': ticker_data.groupby('community').size().mean()
        })
    
    return pd.DataFrame(persistence_records).sort_values('persistence_score', ascending=False)


def calculate_centrality_momentum(node_metrics_df: pd.DataFrame, lookback: int = 3) -> pd.DataFrame:
    """
    Calculate rate of change in eigenvector centrality.
    Identifies stocks gaining or losing influence.
    """
    momentum_records = []
    
    for ticker in node_metrics_df['ticker'].unique():
        ticker_data = node_metrics_df[node_metrics_df['ticker'] == ticker].sort_values('date')
        
        if len(ticker_data) < lookback + 1:
            continue
        
        # Calculate rolling momentum
        ticker_data = ticker_data.copy()
        ticker_data['eig_momentum'] = ticker_data['eigenvector'].diff(lookback)
        ticker_data['eig_acceleration'] = ticker_data['eig_momentum'].diff()
        
        latest = ticker_data.iloc[-1]
        
        momentum_records.append({
            'ticker': ticker,
            'date': latest['date'],
            'current_centrality': latest['eigenvector'],
            'centrality_momentum': latest['eig_momentum'],
            'centrality_acceleration': latest['eig_acceleration'],
            'momentum_rank': 0  # Will be filled later
        })
    
    df = pd.DataFrame(momentum_records)
    if not df.empty:
        df['momentum_rank'] = df['centrality_momentum'].rank(pct=True)
    
    return df.sort_values('centrality_momentum', ascending=False)


def calculate_edge_stability(mst_edges_df: pd.DataFrame) -> pd.DataFrame:
    """
    Measure how stable MST edges are over time.
    Stable edges indicate persistent structural relationships.
    """
    # Count edge frequency across all time periods
    edge_counts = mst_edges_df.groupby(['u', 'v']).size().reset_index(name='frequency')
    
    # Calculate average distance when edge appears
    edge_stats = mst_edges_df.groupby(['u', 'v']).agg({
        'distance': ['mean', 'std', 'min', 'max']
    }).reset_index()
    
    edge_stats.columns = ['u', 'v', 'avg_distance', 'std_distance', 'min_distance', 'max_distance']
    
    # Merge with frequency
    stability_df = edge_counts.merge(edge_stats, on=['u', 'v'])
    
    # Calculate stability score (high frequency + low std = stable)
    total_periods = mst_edges_df['date'].nunique()
    stability_df['stability_score'] = (
        (stability_df['frequency'] / total_periods) * 
        (1 / (1 + stability_df['std_distance'].fillna(0)))
    )
    
    return stability_df.sort_values('stability_score', ascending=False)


def calculate_spectral_properties(corr_matrix: pd.DataFrame) -> Dict[str, float]:
    """
    Analyze eigenvalue distribution of correlation matrix.
    Reveals market regime and dimensionality.
    """
    # Calculate eigenvalues
    eigenvalues = np.linalg.eigvalsh(corr_matrix.values)
    eigenvalues = np.sort(eigenvalues)[::-1]  # Descending order
    
    # Key spectral properties
    return {
        'largest_eigenvalue': float(eigenvalues[0]),
        'eigenvalue_ratio': float(eigenvalues[0] / eigenvalues[1]) if len(eigenvalues) > 1 else 0.0,
        'participation_ratio': float(np.sum(eigenvalues)**2 / np.sum(eigenvalues**2)),
        'spectral_entropy': entropy(eigenvalues / eigenvalues.sum())
    }


# ==================== INTEGRATION FUNCTIONS ====================

def compute_all_advanced_metrics(
    G: nx.Graph, 
    node_metrics_df: pd.DataFrame,
    mst_edges_df: pd.DataFrame,
    volatility_dict: Dict[str, float] = None
) -> Dict[str, pd.DataFrame]:
    """
    Compute all advanced metrics and return as dictionary of DataFrames.
    """
    results = {}
    
    # #3: Advanced Network Metrics
    clustering = calculate_clustering_coefficient(G)
    results['clustering'] = pd.DataFrame([
        {'ticker': node, 'clustering_coef': coef} 
        for node, coef in clustering.items()
    ])
    
    if volatility_dict:
        assortativity = calculate_network_assortativity(G, volatility_dict)
        results['assortativity'] = pd.DataFrame([{'assortativity': assortativity}])
    
    edge_weights = [d['weight'] for _, _, d in G.edges(data=True)]
    info_entropy = calculate_information_entropy(edge_weights)
    results['information_entropy'] = pd.DataFrame([{'entropy': info_entropy}])
    
    percolation = calculate_percolation_threshold(G)
    results['percolation'] = pd.DataFrame([percolation])
    
    # #8: Graph-Specific Enhancements
    results['community_persistence'] = track_community_persistence(node_metrics_df)
    results['centrality_momentum'] = calculate_centrality_momentum(node_metrics_df)
    results['edge_stability'] = calculate_edge_stability(mst_edges_df)
    
    return results


def print_advanced_metrics_summary(results: Dict[str, pd.DataFrame]):
    """Print comprehensive summary of advanced metrics."""
    print("\n" + "=" * 70)
    print("🔬 ADVANCED NETWORK METRICS")
    print("=" * 70)
    
    # Clustering Analysis
    if 'clustering' in results and not results['clustering'].empty:
        clustering_df = results['clustering']
        top_clustered = clustering_df.nlargest(5, 'clustering_coef')
        print("\n📊 Top 5 Stocks by Local Clustering (stocks with tightly-knit neighbors):")
        for i, row in enumerate(top_clustered.itertuples(), 1):
            print(f"  {i}. {row.ticker:6s} - Clustering: {row.clustering_coef:.3f}")
    
    # Assortativity
    if 'assortativity' in results and not results['assortativity'].empty:
        assortativity = results['assortativity'].iloc[0]['assortativity']
        print(f"\n🔗 Network Assortativity: {assortativity:.3f}")
        if assortativity > 0.1:
            print("     → High-volatility stocks cluster together (risk contagion)")
        elif assortativity < -0.1:
            print("     → High-volatility stocks connect to low-volatility (diversification)")
        else:
            print("     → No strong pattern in volatility connections")
    
    # Information Entropy
    if 'information_entropy' in results:
        entropy_val = results['information_entropy'].iloc[0]['entropy']
        print(f"\n🎲 Network Information Entropy: {entropy_val:.3f}")
        print(f"     → {'High uncertainty' if entropy_val > 3.5 else 'Low uncertainty'} in edge weight distribution")
    
    # Percolation
    if 'percolation' in results:
        perc = results['percolation'].iloc[0]
        print(f"\n⚠️  Percolation Threshold: {perc['threshold']:.1%} of nodes")
        print(f"     → Network fragments when top {perc['threshold']:.0%} of central nodes removed")
    
    print("\n" + "=" * 70)
    print("📈 GRAPH-SPECIFIC ENHANCEMENTS")
    print("=" * 70)
    
    # Community Persistence
    if 'community_persistence' in results and not results['community_persistence'].empty:
        persistence_df = results['community_persistence']
        print("\n🏠 Community Persistence (stocks that stay in same cluster):")
        print("\nMost Stable Stocks:")
        for i, row in enumerate(persistence_df.head(5).itertuples(), 1):
            print(f"  {i}. {row.ticker:6s} - Persistence: {row.persistence_score:.1%} ({row.community_transitions} transitions)")
        
        print("\nMost Volatile Stocks (frequent community changes):")
        for i, row in enumerate(persistence_df.tail(3).itertuples(), 1):
            print(f"  {i}. {row.ticker:6s} - Persistence: {row.persistence_score:.1%} ({row.community_transitions} transitions)")
    
    # Centrality Momentum
    if 'centrality_momentum' in results and not results['centrality_momentum'].empty:
        momentum_df = results['centrality_momentum'].dropna()
        if not momentum_df.empty:
            print("\n🚀 Centrality Momentum (stocks gaining/losing influence):")
            print("\nRising Stars (gaining influence):")
            for i, row in enumerate(momentum_df.head(5).itertuples(), 1):
                arrow = "📈" if row.centrality_momentum > 0 else "📉"
                print(f"  {i}. {row.ticker:6s} {arrow} Momentum: {row.centrality_momentum:+.4f}")
            
            print("\nFalling Stars (losing influence):")
            for i, row in enumerate(momentum_df.tail(3).itertuples(), 1):
                arrow = "📈" if row.centrality_momentum > 0 else "📉"
                print(f"  {i}. {row.ticker:6s} {arrow} Momentum: {row.centrality_momentum:+.4f}")
    
    # Edge Stability
    if 'edge_stability' in results and not results['edge_stability'].empty:
        stability_df = results['edge_stability']
        print("\n🔗 Most Stable Edges (persistent structural relationships):")
        for i, row in enumerate(stability_df.head(8).itertuples(), 1):
            print(f"  {i}. {row.u:6s} ↔ {row.v:6s} - Stability: {row.stability_score:.3f} ({row.frequency} appearances)")


if __name__ == "__main__":
    print("Advanced Metrics Module - use compute_all_advanced_metrics() to analyze your network")
