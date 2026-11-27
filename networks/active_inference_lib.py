import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# Ensure output directories exist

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
            process_var = 0.01   # GRAPH_CHAOS Config.PROCESS_VAR
        if obs_var is None:
            obs_var = 0.1        # GRAPH_CHAOS Config.OBS_VAR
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
        I = min(1.0, abs(shannon_surprise) / 3.0)  # GRAPH_CHAOS SURPRISE_NORMALIZATION=3.0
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
