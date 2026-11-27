
"""
Phase Space Reconstruction (PSR) Analysis for Stock Market Dynamics

Implements Takens' embedding theorem to reconstruct attractors from time series,
calculates chaotic invariants (RQA metrics, Lyapunov exponents), and provides
visualization tools for understanding nonlinear market dynamics.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.distance import pdist, squareform
from scipy.stats import entropy
from typing import Tuple, Dict, List
import os

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAVE_PLOTLY = True
except ImportError:
    HAVE_PLOTLY = False

try:
    import gudhi as gd
    HAVE_GUDHI = True
except ImportError:
    HAVE_GUDHI = False


# ==================== PSR CORE FUNCTIONS ====================

def estimate_time_delay_ami(series: np.ndarray, max_lag: int = 50) -> int:
    """
    Estimate optimal time delay using Average Mutual Information (AMI).
    Returns the lag at the first local minimum.
    
    Implementation follows Complexity Methods tutorial:
    https://complexity-methods.github.io/book/psr.html
    
    Args:
        series: 1D time series array
        max_lag: Maximum lag to test
        
    Returns:
        Optimal time delay tau
    """
    def mutual_information(x, y, bins=None):
        """
        Calculate mutual information between two variables.
        Uses adaptive binning based on data size.
        """
        if bins is None:
            # Adaptive binning: Sturges' rule
            bins = int(np.ceil(np.log2(len(x)) + 1))
            bins = max(10, min(bins, 50))  # Clamp between 10-50
        
        # Create 2D histogram
        c_xy = np.histogram2d(x, y, bins)[0]
        
        # Normalize to get probabilities
        p_xy = c_xy / np.sum(c_xy)
        
        # Marginal distributions
        p_x = np.sum(p_xy, axis=1)
        p_y = np.sum(p_xy, axis=0)
        
        # Calculate MI: sum over p(x,y) * log(p(x,y) / (p(x)*p(y)))
        mi = 0.0
        for i in range(len(p_x)):
            for j in range(len(p_y)):
                if p_xy[i, j] > 0:
                    mi += p_xy[i, j] * np.log(p_xy[i, j] / (p_x[i] * p_y[j] + 1e-10))
        
        return mi
    
    ami_values = []
    for lag in range(1, max_lag + 1):
        if lag >= len(series):
            break
        mi = mutual_information(series[:-lag], series[lag:])
        ami_values.append(mi)
    
    # Find first local minimum (as per tutorial)
    ami_arr = np.array(ami_values)
    for i in range(1, len(ami_arr) - 1):
        if ami_arr[i] < ami_arr[i-1] and ami_arr[i] < ami_arr[i+1]:
            return i + 1
    
    # If no minimum found, return lag at minimum value
    return int(np.argmin(ami_arr)) + 1


def estimate_time_delay_autocorr(series: np.ndarray, threshold: float = 1/np.e) -> int:
    """
    Estimate time delay using autocorrelation decay (MATLAB-style).
    Returns lag where autocorrelation first drops below threshold.
    
    Args:
        series: 1D time series array
        threshold: Correlation threshold (default 1/e ≈ 0.368)
        
    Returns:
        Optimal time delay tau
    """
    # Normalize series
    series_norm = (series - np.mean(series)) / np.std(series)
    
    # Calculate autocorrelation
    max_lag = min(len(series) // 4, 100)
    autocorr = np.correlate(series_norm, series_norm, mode='full')
    autocorr = autocorr[len(autocorr)//2:]
    autocorr = autocorr / autocorr[0]  # Normalize
    
    # Find first crossing of threshold
    for lag in range(1, min(len(autocorr), max_lag)):
        if autocorr[lag] < threshold:
            return lag
    
    return max_lag // 4  # Default fallback


def estimate_time_delay_multi_method(series: np.ndarray, methods: List[str] = ['ami', 'autocorr']) -> Dict[str, int]:
    """
    Estimate time delay using multiple methods and return all results.
    Similar to MATLAB's phaseSpaceReconstruction validation approach.
    
    Args:
        series: 1D time series array
        methods: List of methods to use ('ami', 'autocorr')
        
    Returns:
        Dictionary with results from each method
    """
    results = {}
    
    if 'ami' in methods:
        results['ami'] = estimate_time_delay_ami(series)
    
    if 'autocorr' in methods:
        results['autocorr'] = estimate_time_delay_autocorr(series)
    
    # Add consensus estimate (median)
    if len(results) > 1:
        results['consensus'] = int(np.median(list(results.values())))
    
    return results


def estimate_embedding_dimension_fnn(series: np.ndarray, tau: int, max_dim: int = 10, 
                                     rtol: float = 15.0, atol: float = 2.0) -> int:
    """
    Estimate optimal embedding dimension using False Nearest Neighbors (FNN).
    
    Args:
        series: 1D time series array
        tau: Time delay
        max_dim: Maximum embedding dimension to test
        rtol: Relative distance threshold
        atol: Absolute distance threshold
        
    Returns:
        Optimal embedding dimension m
    """
    N = len(series)
    
    for m in range(1, max_dim + 1):
        # Create embedded vectors for dimension m and m+1
        n_points = N - m * tau
        if n_points < 10:
            return m - 1
        
        embedded_m = np.array([series[i:i + m*tau:tau] for i in range(n_points)])
        embedded_m1 = np.array([series[i:i + (m+1)*tau:tau] for i in range(n_points)])
        
        # Calculate distances
        false_neighbors = 0
        
        for i in range(len(embedded_m) - 1):
            # Find nearest neighbor in m dimensions
            distances_m = np.linalg.norm(embedded_m - embedded_m[i], axis=1)
            distances_m[i] = np.inf  # Exclude self
            nn_idx = np.argmin(distances_m)
            nn_dist_m = distances_m[nn_idx]
            
            if nn_dist_m == 0:
                continue
            
            # Check if it's a false neighbor in m+1 dimensions
            dist_m1 = np.linalg.norm(embedded_m1[i] - embedded_m1[nn_idx])
            increase = abs(dist_m1 - nn_dist_m) / nn_dist_m
            
            if increase > rtol or dist_m1 > atol:
                false_neighbors += 1
        
        fnn_ratio = false_neighbors / len(embedded_m)
        
        # If less than 1% false neighbors, we've found the right dimension
        if fnn_ratio < 0.01:
            return m
    
    return max_dim


def phase_space_reconstruction(series: np.ndarray, tau: int, m: int) -> np.ndarray:
    """
    Perform phase space reconstruction using time-delay embedding.
    
    Args:
        series: 1D time series array (returns or log prices)
        tau: Time delay
        m: Embedding dimension
        
    Returns:
        Embedded vectors of shape (n_points, m)
    """
    N = len(series)
    n_points = N - (m - 1) * tau
    
    embedded = np.zeros((n_points, m))
    for i in range(m):
        embedded[:, i] = series[i*tau : i*tau + n_points]
    
    return embedded


# ==================== RQA METRICS ====================

def compute_recurrence_matrix(embedded: np.ndarray, epsilon: float = None) -> np.ndarray:
    """
    Compute recurrence matrix for RQA analysis.
    
    Args:
        embedded: Phase space embedded vectors
        epsilon: Recurrence threshold (if None, use 10% of max distance)
        
    Returns:
        Binary recurrence matrix
    """
    distances = squareform(pdist(embedded))
    
    if epsilon is None:
        epsilon = 0.1 * np.max(distances)
    
    recurrence_matrix = (distances < epsilon).astype(int)
    return recurrence_matrix


def calculate_rqa_metrics(recurrence_matrix: np.ndarray) -> Dict[str, float]:
    """
    Calculate Recurrence Quantification Analysis metrics.
    
    Metrics:
    - DET: Determinism (ratio of diagonal line structures)
    - ENT: Shannon entropy of diagonal line lengths
    - L_max: Maximum diagonal line length
    - LAM: Laminarity (ratio of vertical line structures)
    
    Returns:
        Dictionary of RQA metrics
    """
    N = recurrence_matrix.shape[0]
    
    # Diagonal line analysis (Determinism)
    diagonal_lines = []
    for offset in range(-N+1, N):
        diag = np.diagonal(recurrence_matrix, offset=offset)
        current_length = 0
        for val in diag:
            if val == 1:
                current_length += 1
            else:
                if current_length >= 2:  # Minimum line length
                    diagonal_lines.append(current_length)
                current_length = 0
        if current_length >= 2:
            diagonal_lines.append(current_length)
    
    # Vertical line analysis (Laminarity)
    vertical_lines = []
    for col in range(N):
        current_length = 0
        for val in recurrence_matrix[:, col]:
            if val == 1:
                current_length += 1
            else:
                if current_length >= 2:
                    vertical_lines.append(current_length)
                current_length = 0
        if current_length >= 2:
            vertical_lines.append(current_length)
    
    # Calculate metrics
    total_recurrence_points = np.sum(recurrence_matrix)
    
    # Determinism (DET)
    if diagonal_lines:
        det = sum(diagonal_lines) / total_recurrence_points if total_recurrence_points > 0 else 0.0
        l_max = max(diagonal_lines)
        
        # Shannon Entropy (ENT)
        line_hist = np.bincount(diagonal_lines)
        line_probs = line_hist / sum(diagonal_lines)
        ent = entropy(line_probs[line_probs > 0])
    else:
        det = 0.0
        l_max = 0
        ent = 0.0
    
    # Laminarity (LAM)
    if vertical_lines:
        lam = sum(vertical_lines) / total_recurrence_points if total_recurrence_points > 0 else 0.0
    else:
        lam = 0.0
    
    return {
        'determinism': det,
        'entropy': ent,
        'max_line_length': l_max,
        'laminarity': lam,
        'recurrence_rate': total_recurrence_points / (N * N)
    }


def validate_embedding_quality(embedded: np.ndarray, series: np.ndarray, 
                                tau: int, m: int) -> Dict[str, float]:
    """
    Validate the quality of phase space reconstruction (MATLAB-style).
    
    Metrics:
    - Fill factor: How much of phase space is covered
    - Predictability: How well the embedding preserves temporal structure
    - Redundancy: Correlation between embedding dimensions
    
    Args:
        embedded: Reconstructed phase space vectors
        series: Original time series
        tau: Time delay used
        m: Embedding dimension used
        
    Returns:
        Dictionary of quality metrics
    """
    # Fill factor: volume ratio of convex hull to bounding box
    from scipy.spatial import ConvexHull
    try:
        hull = ConvexHull(embedded)
        hull_volume = hull.volume
        
        # Bounding box volume
        ranges = np.ptp(embedded, axis=0)
        box_volume = np.prod(ranges)
        
        fill_factor = hull_volume / (box_volume + 1e-10)
    except:
        fill_factor = 0.0
    
    # Predictability: autocorrelation of reconstructed trajectory
    if len(embedded) > 1:
        traj_norm = np.linalg.norm(np.diff(embedded, axis=0), axis=1)
        predictability = 1.0 - np.std(traj_norm) / (np.mean(traj_norm) + 1e-10)
    else:
        predictability = 0.0
    
    # Redundancy: average correlation between dimensions
    if m > 1:
        corr_matrix = np.corrcoef(embedded.T)
        # Exclude diagonal
        mask = ~np.eye(m, dtype=bool)
        redundancy = np.abs(corr_matrix[mask]).mean()
    else:
        redundancy = 0.0
    
    # Embedding sufficiency: ratio of actual vs theoretical dimensions
    # Using SVD to estimate effective dimensionality
    _, s, _ = np.linalg.svd(embedded - embedded.mean(axis=0), full_matrices=False)
    explained_var = np.cumsum(s**2) / np.sum(s**2)
    effective_dim = np.searchsorted(explained_var, 0.95) + 1
    sufficiency = min(effective_dim / m, 1.0)
    
    return {
        'fill_factor': float(fill_factor),
        'predictability': float(np.clip(predictability, 0, 1)),
        'redundancy': float(redundancy),
        'sufficiency': float(sufficiency),
        'effective_dimension': int(effective_dim),
        'quality_score': float(fill_factor * predictability * (1 - 0.5*redundancy) * sufficiency)
    }


def reconstruct_matlab_style(series: np.ndarray, 
                             lag: int = None, 
                             dimension: int = None,
                             auto_select: bool = True) -> Tuple[np.ndarray, Dict[str, any]]:
    """
    MATLAB-style phase space reconstruction with automatic parameter selection.
    
    Similar to MATLAB's phaseSpaceReconstruction() function.
    
    Args:
        series: Input time series
        lag: Time delay (auto-estimated if None)
        dimension: Embedding dimension (auto-estimated if None)
        auto_select: Automatically select optimal parameters
        
    Returns:
        Tuple of (embedded_vectors, parameters_dict)
    """
    params = {}
    
    # Auto-select lag if not provided
    if lag is None or auto_select:
        lag_estimates = estimate_time_delay_multi_method(series)
        lag = lag_estimates.get('consensus', lag_estimates.get('ami', 10))
        params['lag_estimates'] = lag_estimates
        params['lag_selected'] = lag
    else:
        params['lag_selected'] = lag
    
    # Auto-select dimension if not provided
    if dimension is None or auto_select:
        dimension = estimate_embedding_dimension_fnn(series, lag, max_dim=10)
        params['dimension_selected'] = dimension
    else:
        params['dimension_selected'] = dimension
    
    # Reconstruct phase space
    embedded = phase_space_reconstruction(series, lag, dimension)
    params['num_points'] = len(embedded)
    
    # Validate quality
    quality = validate_embedding_quality(embedded, series, lag, dimension)
    params['quality'] = quality
    
    return embedded, params


def estimate_lyapunov_exponent(embedded: np.ndarray, tau: int, 
                               max_iter: int = 100) -> float:
    """
    Estimate the largest Lyapunov exponent (simplified Rosenstein method).
    
    Positive values indicate chaos, negative values indicate stability.
    
    Args:
        embedded: Phase space embedded vectors
        tau: Time delay used in embedding
        max_iter: Number of iterations for divergence tracking
        
    Returns:
        Largest Lyapunov exponent estimate
    """
    N = len(embedded)
    divergence = []
    
    for i in range(N - max_iter):
        # Find nearest neighbor
        distances = np.linalg.norm(embedded - embedded[i], axis=1)
        distances[i] = np.inf
        nn_idx = np.argmin(distances)
        
        # Track divergence
        for k in range(1, min(max_iter, N - max(i, nn_idx))):
            d_k = np.linalg.norm(embedded[i + k] - embedded[nn_idx + k])
            if d_k > 0:
                divergence.append(np.log(d_k))
    
    if not divergence:
        return 0.0
    
    # Fit linear trend to log divergence
    x = np.arange(len(divergence))
    lyapunov = np.polyfit(x, divergence, 1)[0] / tau
    
    return lyapunov


def calculate_correlation_dimension(embedded: np.ndarray, 
                                    min_r: float = None, 
                                    max_r: float = None,
                                    n_points: int = 50,
                                    window_size: int = 10) -> Tuple[float, np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Calculate the Correlation Dimension (D2) using the Grassberger-Procaccia algorithm.
    
    The correlation dimension measures the fractal dimension of the attractor.
    It quantifies how the number of points within radius r scales with r.
    D2 must be ≤ embedding dimension m.
    
    Args:
        embedded: Phase space embedded vectors
        min_r: Minimum radius (if None, use 1% of max distance)
        max_r: Maximum radius (if None, use 50% of max distance)
        n_points: Number of radius values to test
        window_size: Window size for detecting linear scaling region
        
    Returns:
        Tuple of (correlation_dimension, radii, correlation_sums, diagnostics_dict)
    """
    N = len(embedded)
    m = embedded.shape[1]  # Embedding dimension
    distances = squareform(pdist(embedded))
    
    # Set radius range
    if min_r is None:
        min_r = 0.01 * np.max(distances)
    if max_r is None:
        max_r = 0.5 * np.max(distances)
    
    radii = np.logspace(np.log10(min_r), np.log10(max_r), n_points)
    correlation_sums = []
    
    # Calculate correlation sum for each radius
    for r in radii:
        count = np.sum(distances < r) - N  # Exclude self-distances
        C_r = count / (N * (N - 1))
        correlation_sums.append(C_r if C_r > 0 else 1e-10)
    
    correlation_sums = np.array(correlation_sums)
    
    # Estimate D2 from the slope of log(C(r)) vs log(r)
    log_r = np.log(radii)
    log_C = np.log(correlation_sums)
    
    # Find linear scaling region using sliding window regression
    best_r2 = -np.inf
    best_slope = 0.0
    best_range = (0, 0)
    
    for i in range(len(log_r) - window_size):
        end_idx = i + window_size
        if end_idx > len(log_r):
            break
        
        # Fit linear regression in this window
        x_window = log_r[i:end_idx]
        y_window = log_C[i:end_idx]
        
        if len(x_window) < 3:
            continue
        
        # Calculate R² to assess linearity
        try:
            slope, intercept = np.polyfit(x_window, y_window, 1)
            y_pred = slope * x_window + intercept
            ss_res = np.sum((y_window - y_pred) ** 2)
            ss_tot = np.sum((y_window - np.mean(y_window)) ** 2)
            r2 = 1 - (ss_res / (ss_tot + 1e-10))
            
            # Keep best linear region
            if r2 > best_r2 and 0 < slope < m + 0.5:  # Slope should be between 0 and m
                best_r2 = r2
                best_slope = slope
                best_range = (i, end_idx)
        except:
            continue
    
    # Cap D2 at embedding dimension (theoretical maximum)
    d2 = min(best_slope, m) if best_slope > 0 else 0.0
    
    # Compute confidence diagnostics
    diagnostics = {
        'r_squared': float(best_r2),
        'embedding_dim': int(m),
        'scaling_region_start': int(best_range[0]),
        'scaling_region_end': int(best_range[1]),
        'reliable': bool(best_r2 > 0.9 and d2 <= m)
    }
    
    return d2, radii, correlation_sums, diagnostics


def calculate_persistent_homology(embedded: np.ndarray, 
                                  max_dimension: int = 2,
                                  max_edge_length: float = None) -> Dict[str, any]:
    """
    Calculate Persistent Homology using GUDHI to detect topological features.
    
    Persistent homology reveals the birth and death of topological features
    (connected components, loops, voids) as you vary the scale parameter.
    
    Args:
        embedded: Phase space embedded vectors
        max_dimension: Maximum homological dimension to compute
        max_edge_length: Maximum edge length for Rips complex (auto-scaled if None)
        
    Returns:
        Dictionary containing persistence pairs, Betti numbers, and diagnostics
    """
    if not HAVE_GUDHI:
        return {
            'persistence': [],
            'betti_numbers': [0] * (max_dimension + 1),
            'persistence_entropy': 0.0,
            'available': False,
            'error': 'GUDHI library not available'
        }
    
    try:
        # Auto-scale max_edge_length based on data
        if max_edge_length is None:
            distances = pdist(embedded)
            max_edge_length = float(np.percentile(distances, 75))  # Use 75th percentile
        
        # Build Rips complex from point cloud
        rips_complex = gd.RipsComplex(points=embedded, max_edge_length=max_edge_length)
        simplex_tree = rips_complex.create_simplex_tree(max_dimension=max_dimension)
        
        # Compute persistence
        persistence = simplex_tree.persistence()
        
        # Calculate Betti numbers (number of features in each dimension)
        betti_numbers = simplex_tree.betti_numbers()
        
        # Ensure we have Betti numbers for all requested dimensions
        while len(betti_numbers) < max_dimension + 1:
            betti_numbers.append(0)
        
        # Calculate persistence entropy from finite features only
        persistence_pairs = []
        for dim, (birth, death) in persistence:
            if death != float('inf'):
                persistence_pairs.append((dim, birth, death))
        
        if persistence_pairs:
            lifetimes = np.array([death - birth for _, birth, death in persistence_pairs])
            lifetimes = lifetimes[lifetimes > 0]
            
            if len(lifetimes) > 0:
                total_lifetime = np.sum(lifetimes)
                probs = lifetimes / total_lifetime
                persistence_entropy = -np.sum(probs * np.log(probs + 1e-10))
            else:
                persistence_entropy = 0.0
        else:
            persistence_entropy = 0.0
        
        # Check if higher-dimensional features were actually computed
        has_dim_1 = any(dim == 1 for dim, _, _ in persistence_pairs)
        
        return {
            'persistence': persistence_pairs,
            'betti_numbers': betti_numbers,
            'persistence_entropy': persistence_entropy,
            'max_edge_length': float(max_edge_length),
            'has_loops': has_dim_1,
            'available': True
        }
    
    except Exception as e:
        return {
            'persistence': [],
            'betti_numbers': [0] * (max_dimension + 1),
            'persistence_entropy': 0.0,
            'available': False,
            'error': str(e)
        }


# ==================== ROLLING WINDOW ANALYSIS ====================

def analyze_psr_rolling(series: pd.Series, window: int = 250, step: int = 5,
                        tau: int = None, m: int = None,
                        include_advanced: bool = True,
                        include_multi_scroll: bool = True) -> pd.DataFrame:
    """
    Perform rolling window PSR analysis to track evolving dynamics.
    
    Args:
        series: Time series (returns)
        window: Rolling window size
        step: Step size for rolling
        tau: Fixed time delay (if None, estimate per window)
        m: Fixed embedding dimension (if None, estimate per window)
        include_advanced: Include correlation dimension and persistent homology
        
    Returns:
        DataFrame with RQA metrics, Lyapunov exponent, and advanced metrics over time
    """
    results = []
    dates = series.index
    values = series.values
    
    for i in range(0, len(dates) - window + 1, step):
        window_dates = dates[i : i + window]
        window_data = values[i : i + window]
        
        # Skip if insufficient data
        if len(window_data) < 100:
            continue
        
        # Estimate parameters if not provided
        if tau is None:
            tau_est = estimate_time_delay_ami(window_data, max_lag=min(30, len(window_data)//10))
        else:
            tau_est = tau
        
        if m is None:
            m_est = estimate_embedding_dimension_fnn(window_data, tau_est, max_dim=8)
        else:
            m_est = m
        
        # Phase space reconstruction
        embedded = phase_space_reconstruction(window_data, tau_est, m_est)
        
        if len(embedded) < 50:  # Need sufficient points
            continue
        
        # Calculate basic RQA metrics
        rec_matrix = compute_recurrence_matrix(embedded)
        rqa_metrics = calculate_rqa_metrics(rec_matrix)
        
        # Calculate Lyapunov exponent
        try:
            lyapunov = estimate_lyapunov_exponent(embedded, tau_est)
        except:
            lyapunov = 0.0
        
        result = {
            'date': window_dates[-1],
            'tau': tau_est,
            'm': m_est,
            'determinism': rqa_metrics['determinism'],
            'entropy': rqa_metrics['entropy'],
            'max_line_length': rqa_metrics['max_line_length'],
            'laminarity': rqa_metrics['laminarity'],
            'recurrence_rate': rqa_metrics['recurrence_rate'],
            'lyapunov_exponent': lyapunov
        }
        
        # Add advanced metrics if requested
        if include_advanced:
            # Correlation Dimension
            try:
                d2, _, _, d2_diag = calculate_correlation_dimension(embedded)
                result['correlation_dimension'] = d2
                result['d2_reliable'] = d2_diag.get('reliable', False)
                result['d2_r_squared'] = d2_diag.get('r_squared', 0.0)
            except Exception as e:
                result['correlation_dimension'] = 0.0
                result['d2_reliable'] = False
                result['d2_r_squared'] = 0.0
                print(f"  ⚠️  Correlation dimension calculation failed: {str(e)}")
            
            # Persistent Homology
            try:
                ph_result = calculate_persistent_homology(embedded, max_dimension=2)
                result['persistence_entropy'] = ph_result.get('persistence_entropy', 0.0)
                result['betti_0'] = ph_result['betti_numbers'][0] if len(ph_result['betti_numbers']) > 0 else 0
                result['betti_1'] = ph_result['betti_numbers'][1] if len(ph_result['betti_numbers']) > 1 else 0
                result['ph_available'] = ph_result.get('available', False)
                result['has_loops'] = ph_result.get('has_loops', False)
                
                if not ph_result.get('available', False):
                    error_msg = ph_result.get('error', 'Unknown error')
                    print(f"  ⚠️  Persistent homology unavailable: {error_msg}")
            except Exception as e:
                result['persistence_entropy'] = 0.0
                result['betti_0'] = 0
                result['betti_1'] = 0
                result['ph_available'] = False
                result['has_loops'] = False
                print(f"  ⚠️  Persistent homology calculation failed: {str(e)}")
            
            # Multi-Scroll Analysis
            if include_multi_scroll:
                try:
                    from multi_scroll_analysis import (
                        detect_equilibrium_points,
                        count_scrolls,
                        classify_scroll_geometry,
                        analyze_nambu_surfaces
                    )
                    
                    equilibria, labels = detect_equilibrium_points(embedded)
                    n_scrolls = count_scrolls(embedded, equilibria)
                    geometry = classify_scroll_geometry(embedded, equilibria)
                    nambu_props = analyze_nambu_surfaces(embedded)
                    
                    result['n_scrolls'] = n_scrolls
                    result['n_equilibria'] = len(equilibria)
                    result['scroll_geometry'] = geometry
                    result['energy_drift'] = nambu_props['energy_drift']
                    result['dissipation_rate'] = nambu_props['dissipation_rate']
                    result['conservative_fraction'] = nambu_props['conservative_fraction']
                except Exception as e:
                    result['n_scrolls'] = 0
                    result['n_equilibria'] = 0
                    result['scroll_geometry'] = 'error'
                    result['energy_drift'] = 0.0
                    result['dissipation_rate'] = 0.0
                    result['conservative_fraction'] = 0.0
                    print(f"  ⚠️  Multi-scroll analysis failed: {str(e)}")
        
        results.append(result)
    
    return pd.DataFrame(results)


# ==================== VISUALIZATION ====================

def plot_phase_space_2d(embedded: np.ndarray, title: str = "Phase Space (2D)", 
                        save_path: str = None):
    """Plot 2D phase space reconstruction."""
    plt.figure(figsize=(10, 8))
    plt.plot(embedded[:, 0], embedded[:, 1], 'b-', alpha=0.5, linewidth=0.5)
    plt.scatter(embedded[0, 0], embedded[0, 1], c='green', s=100, label='Start', zorder=5)
    plt.scatter(embedded[-1, 0], embedded[-1, 1], c='red', s=100, label='End', zorder=5)
    plt.xlabel('x(t)')
    plt.ylabel(f'x(t+τ)')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_embedding_diagnostics(series: np.ndarray, embedded: np.ndarray, 
                                params: Dict[str, any],
                                save_path: str = None):
    """
    Create comprehensive diagnostic plots for PSR validation (MATLAB-style).
    
    Similar to MATLAB's plot(psr) functionality.
    
    Args:
        series: Original time series
        embedded: Reconstructed phase space
        params: Parameters dictionary from reconstruct_matlab_style()
        save_path: Path to save figure
    """
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Original time series
    ax1 = plt.subplot(3, 3, 1)
    ax1.plot(series, 'b-', linewidth=1, alpha=0.7)
    ax1.set_title('Original Time Series')
    ax1.set_xlabel('Time Index')
    ax1.set_ylabel('Value')
    ax1.grid(True, alpha=0.3)
    
    # 2. Delay selection (if available)
    if 'lag_estimates' in params:
        ax2 = plt.subplot(3, 3, 2)
        methods = list(params['lag_estimates'].keys())
        values = [params['lag_estimates'][m] for m in methods if m != 'consensus']
        colors = ['blue', 'orange', 'green'][:len(values)]
        ax2.bar(range(len(values)), values, color=colors, alpha=0.6)
        ax2.set_xticks(range(len(values)))
        ax2.set_xticklabels([m.upper() for m in methods if m != 'consensus'])
        ax2.axhline(params['lag_selected'], color='red', linestyle='--', 
                   label=f"Selected: {params['lag_selected']}")
        ax2.set_title('Time Delay Estimation')
        ax2.set_ylabel('Lag (τ)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    # 3. Embedding quality metrics
    if 'quality' in params:
        ax3 = plt.subplot(3, 3, 3)
        quality = params['quality']
        metrics = ['Fill\nFactor', 'Predict\nability', 'Sufficiency', 'Quality\nScore']
        values = [quality['fill_factor'], quality['predictability'], 
                 quality['sufficiency'], quality['quality_score']]
        colors_quality = ['green' if v > 0.7 else 'orange' if v > 0.4 else 'red' for v in values]
        bars = ax3.barh(metrics, values, color=colors_quality, alpha=0.6)
        ax3.set_xlim(0, 1)
        ax3.set_title('Embedding Quality')
        ax3.grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, values)):
            ax3.text(val + 0.02, i, f'{val:.3f}', va='center')
    
    # 4. 2D Phase space
    ax4 = plt.subplot(3, 3, 4)
    ax4.plot(embedded[:, 0], embedded[:, 1], 'b-', alpha=0.5, linewidth=0.5)
    ax4.scatter(embedded[0, 0], embedded[0, 1], c='green', s=100, zorder=5, label='Start')
    ax4.scatter(embedded[-1, 0], embedded[-1, 1], c='red', s=100, zorder=5, label='End')
    ax4.set_xlabel('x(t)')
    ax4.set_ylabel('x(t+τ)')
    ax4.set_title('2D Phase Space')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. 3D Phase space (if m >= 3)
    if embedded.shape[1] >= 3:
        ax5 = fig.add_subplot(3, 3, 5, projection='3d')
        ax5.plot(embedded[:, 0], embedded[:, 1], embedded[:, 2], 
                'b-', alpha=0.4, linewidth=0.5)
        ax5.scatter(embedded[0, 0], embedded[0, 1], embedded[0, 2], 
                   c='green', s=100, label='Start')
        ax5.scatter(embedded[-1, 0], embedded[-1, 1], embedded[-1, 2], 
                   c='red', s=100, label='End')
        ax5.set_xlabel('x(t)')
        ax5.set_ylabel('x(t+τ)')
        ax5.set_zlabel('x(t+2τ)')
        ax5.set_title('3D Phase Space')
        ax5.legend()
    
    # 6. Dimension correlation matrix
    if embedded.shape[1] > 1:
        ax6 = plt.subplot(3, 3, 6)
        corr_matrix = np.corrcoef(embedded.T)
        im = ax6.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
        ax6.set_title('Dimension Correlations\n(Redundancy Check)')
        ax6.set_xlabel('Dimension')
        ax6.set_ylabel('Dimension')
        plt.colorbar(im, ax=ax6, label='Correlation')
        
        # Annotate values
        for i in range(corr_matrix.shape[0]):
            for j in range(corr_matrix.shape[1]):
                text = ax6.text(j, i, f'{corr_matrix[i, j]:.2f}',
                              ha="center", va="center", color="black", fontsize=8)
    
    # 7. Trajectory distances (nearest neighbor evolution)
    ax7 = plt.subplot(3, 3, 7)
    if len(embedded) > 10:
        # Sample points for efficiency
        sample_idx = np.linspace(0, len(embedded)-1, min(200, len(embedded)), dtype=int)
        distances = []
        for i in sample_idx:
            dists = np.linalg.norm(embedded - embedded[i], axis=1)
            dists[i] = np.inf
            distances.append(np.min(dists))
        
        ax7.plot(sample_idx, distances, 'b-', alpha=0.6)
        ax7.set_xlabel('Point Index')
        ax7.set_ylabel('Nearest Neighbor Distance')
        ax7.set_title('Trajectory Separation')
        ax7.grid(True, alpha=0.3)
    
    # 8. Recurrence plot preview
    ax8 = plt.subplot(3, 3, 8)
    rec_sample = min(200, len(embedded))
    embedded_sample = embedded[:rec_sample]
    distances_sample = squareform(pdist(embedded_sample))
    epsilon = 0.1 * np.max(distances_sample)
    rec_matrix = (distances_sample < epsilon).astype(int)
    ax8.imshow(rec_matrix, cmap='binary', origin='lower')
    ax8.set_title('Recurrence Plot (Preview)')
    ax8.set_xlabel('Time Index')
    ax8.set_ylabel('Time Index')
    
    # 9. Summary text
    ax9 = plt.subplot(3, 3, 9)
    ax9.axis('off')
    summary_text = f"""
PHASE SPACE RECONSTRUCTION SUMMARY

Parameters:
  • Time Delay (τ): {params.get('lag_selected', 'N/A')}
  • Embedding Dim (m): {params.get('dimension_selected', 'N/A')}
  • Embedded Points: {params.get('num_points', 'N/A')}
  • Original Length: {len(series)}

Quality Metrics:
"""
    if 'quality' in params:
        q = params['quality']
        summary_text += f"""  • Fill Factor: {q['fill_factor']:.3f}
  • Predictability: {q['predictability']:.3f}
  • Redundancy: {q['redundancy']:.3f}
  • Effective Dim: {q['effective_dimension']}
  • Overall Score: {q['quality_score']:.3f}
"""
    
    summary_text += f"\nStatus: "
    if 'quality' in params and params['quality']['quality_score'] > 0.6:
        summary_text += "✓ GOOD EMBEDDING"
    elif 'quality' in params and params['quality']['quality_score'] > 0.3:
        summary_text += "⚠ ACCEPTABLE"
    else:
        summary_text += "✗ POOR - Consider adjusting parameters"
    
    ax9.text(0.1, 0.9, summary_text, transform=ax9.transAxes,
            fontsize=10, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved embedding diagnostics to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_phase_space_3d(embedded: np.ndarray, title: str = "Phase Space (3D)", 
                        save_path: str = None):
    """Plot 3D phase space reconstruction."""
    if embedded.shape[1] < 3:
        print("Need at least 3 dimensions for 3D plot")
        return
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    ax.plot(embedded[:, 0], embedded[:, 1], embedded[:, 2], 'b-', alpha=0.4, linewidth=0.5)
    ax.scatter(embedded[0, 0], embedded[0, 1], embedded[0, 2], c='green', s=100, label='Start')
    ax.scatter(embedded[-1, 0], embedded[-1, 1], embedded[-1, 2], c='red', s=100, label='End')
    
    ax.set_xlabel('x(t)')
    ax.set_ylabel(f'x(t+τ)')
    ax.set_zlabel(f'x(t+2τ)')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


def plot_recurrence_plot(recurrence_matrix: np.ndarray, title: str = "Recurrence Plot",
                         save_path: str = None):
    """Visualize recurrence plot."""
    plt.figure(figsize=(10, 10))
    plt.imshow(recurrence_matrix, cmap='binary', origin='lower')
    plt.xlabel('Time Index')
    plt.ylabel('Time Index')
    plt.title(title)
    plt.colorbar(label='Recurrence')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


def plot_rqa_evolution(psr_results: pd.DataFrame, save_path: str = None):
    """Plot evolution of RQA metrics over time."""
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle('Evolution of PSR/RQA Metrics', fontsize=14, fontweight='bold')
    
    metrics = [
        ('determinism', 'Determinism (DET)', 'blue'),
        ('entropy', 'Shannon Entropy (ENT)', 'orange'),
        ('laminarity', 'Laminarity (LAM)', 'green'),
        ('lyapunov_exponent', 'Lyapunov Exponent (λ₁)', 'red'),
        ('recurrence_rate', 'Recurrence Rate', 'purple'),
        ('max_line_length', 'Max Line Length (L_max)', 'brown')
    ]
    
    for idx, (metric, label, color) in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        ax.plot(psr_results['date'], psr_results[metric], color=color, linewidth=2)
        ax.set_xlabel('Date')
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


def plot_interactive_phase_space_3d(embedded: np.ndarray, title: str = "Interactive 3D Phase Space",
                                   save_path: str = None):
    """
    Create an interactive 3D phase space plot using Plotly.
    Allows rotation, zoom, and exploration of the attractor geometry.
    
    Args:
        embedded: Phase space embedded vectors (must be at least 3D)
        title: Plot title
        save_path: Path to save HTML file (if None, display in browser)
    """
    if not HAVE_PLOTLY:
        print("Plotly not available. Install with: pip install plotly")
        return
    
    if embedded.shape[1] < 3:
        print("Need at least 3 dimensions for 3D plot")
        return
    
    # Create trajectory
    fig = go.Figure()
    
    # Add trajectory line
    fig.add_trace(go.Scatter3d(
        x=embedded[:, 0],
        y=embedded[:, 1],
        z=embedded[:, 2],
        mode='lines',
        line=dict(color='blue', width=2),
        name='Trajectory',
        opacity=0.6
    ))
    
    # Add start and end points
    fig.add_trace(go.Scatter3d(
        x=[embedded[0, 0]],
        y=[embedded[0, 1]],
        z=[embedded[0, 2]],
        mode='markers',
        marker=dict(size=10, color='green'),
        name='Start'
    ))
    
    fig.add_trace(go.Scatter3d(
        x=[embedded[-1, 0]],
        y=[embedded[-1, 1]],
        z=[embedded[-1, 2]],
        mode='markers',
        marker=dict(size=10, color='red'),
        name='End'
    ))
    
    # Update layout
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title='x(t)',
            yaxis_title='x(t+τ)',
            zaxis_title='x(t+2τ)',
            bgcolor='white'
        ),
        showlegend=True,
        width=900,
        height=700
    )
    
    if save_path:
        fig.write_html(save_path)
        print(f"Saved interactive plot to {save_path}")
    else:
        fig.show()


def plot_correlation_dimension(radii: np.ndarray, correlation_sums: np.ndarray, 
                               d2: float, diagnostics: Dict[str, any],
                               title: str = "Correlation Dimension",
                               save_path: str = None):
    """
    Plot log-log correlation sum to visualize correlation dimension.
    
    Args:
        radii: Array of radius values
        correlation_sums: Correlation sum for each radius
        d2: Estimated correlation dimension
        diagnostics: Diagnostics dict with scaling region and R²
        title: Plot title
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    log_r = np.log(radii)
    log_C = np.log(correlation_sums)
    
    ax.plot(log_r, log_C, 'b.', markersize=8, label='Data', alpha=0.6)
    
    # Plot fitted line in the detected scaling region
    start_idx = diagnostics.get('scaling_region_start', 0)
    end_idx = diagnostics.get('scaling_region_end', len(log_r))
    r_squared = diagnostics.get('r_squared', 0.0)
    reliable = diagnostics.get('reliable', False)
    
    if end_idx > start_idx + 2:
        x_fit = log_r[start_idx:end_idx]
        y_fit = d2 * x_fit + (log_C[start_idx] - d2 * log_r[start_idx])
        
        color = 'green' if reliable else 'orange'
        label = f'D₂ = {d2:.3f} (R² = {r_squared:.3f})'
        if not reliable:
            label += ' ⚠️'
        
        ax.plot(x_fit, y_fit, color=color, linewidth=2, label=label)
        ax.axvspan(log_r[start_idx], log_r[end_idx-1], alpha=0.1, color=color, 
                  label='Scaling region')
    
    ax.set_xlabel('log(r)', fontsize=12)
    ax.set_ylabel('log(C(r))', fontsize=12)
    
    subtitle = f'D₂ = {d2:.3f}, m = {diagnostics.get("embedding_dim", "?")}'
    if not reliable:
        subtitle += ' (Low confidence - use with caution!)'
    ax.set_title(f'{title}\n{subtitle}', fontsize=14, fontweight='bold')
    
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


def plot_persistence_diagram(persistence_pairs: List[Tuple], 
                             title: str = "Persistence Diagram",
                             save_path: str = None):
    """
    Plot persistence diagram showing birth and death of topological features.
    
    Args:
        persistence_pairs: List of (dimension, birth, death) tuples
        title: Plot title
        save_path: Path to save figure
    """
    if not persistence_pairs:
        print("No persistence data to plot")
        return
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Group by dimension
    dims = {}
    for dim, birth, death in persistence_pairs:
        if dim not in dims:
            dims[dim] = {'birth': [], 'death': []}
        dims[dim]['birth'].append(birth)
        dims[dim]['death'].append(death)
    
    colors = ['blue', 'red', 'green', 'purple']
    
    for dim, data in dims.items():
        color = colors[dim % len(colors)]
        ax.scatter(data['birth'], data['death'], 
                  c=color, s=50, alpha=0.6, 
                  label=f'H_{dim}')
    
    # Plot diagonal (birth = death line)
    max_val = max([death for _, _, death in persistence_pairs])
    ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.5, label='Birth = Death')
    
    ax.set_xlabel('Birth', fontsize=12)
    ax.set_ylabel('Death', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


if __name__ == "__main__":
    print("PSR Analysis Module - Core Functions:")
    print("  • estimate_time_delay_ami() - Find optimal τ using AMI")
    print("  • estimate_embedding_dimension_fnn() - Find optimal m using FNN")
    print("  • phase_space_reconstruction() - Apply Takens' embedding")
    print("  • calculate_rqa_metrics() - Compute determinism, entropy, laminarity")
    print("  • estimate_lyapunov_exponent() - Measure chaos/stability")
    print("  • analyze_psr_rolling() - Rolling window analysis")
    print("  • Visualization functions for 2D/3D phase space and recurrence plots")
