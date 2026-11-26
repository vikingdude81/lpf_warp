
# Kaluza-Klein Theory in Fourier Neuroevolution

## 📚 Theoretical Background

### What is Kaluza-Klein Theory?

Kaluza-Klein (KK) theory is a unification framework in physics that adds extra spatial dimensions to explain fundamental forces. The key insight: **what looks like a force in our 4D spacetime might be geometry in a higher-dimensional space**.

**Core Concepts:**

1. **Compactification**: Extra dimensions are "rolled up" into tiny circles
   - Radius R determines the size of the compact dimension
   - Small R → tightly wound, high energy modes suppressed
   - Large R → loose winding, all modes accessible

2. **Mode Decomposition**: Fields on the compact dimension decompose into a "tower" of modes
   - Mode mass: m_k² = m_0² + (k/R)²
   - k = 0, 1, 2, 3, ... (mode number, like Fourier index)
   - Each k represents motion along the hidden dimension

3. **Gauge Field Emergence**: The metric component g_μ5 (mixing spacetime with 5th dimension) becomes a gauge field in 4D
   - Coupling between modes
   - Energy transfer between KK levels
   - Breaking of circular symmetry

### The Fourier-KK Connection

**Your Fourier neuroevolution project already implements KK physics!**

| KK Theory | Your Fourier System |
|-----------|---------------------|
| 5th compact dimension | Frequency domain |
| KK mode index k | Frequency index k |
| Compactification radius R | Frequency cutoff/bandwidth |
| KK mass tower m_k² = m_0² + (k/R)² | Mode penalty ∝ (k/R)² |
| g_μ5 gauge field | Mode coupling/mixing |
| Mode mixing | Adjacent frequency interaction |

**Why This Matters:**

- Your frequency modes are literally KK tower states
- Damaging frequencies = exciting higher KK modes
- Filter learning = discovering KK gauge couplings
- Neuroevolution = learning the compactification geometry

---

## 🔬 Current Implementation

### File: `kk_inspired_evolution.py`

**Purpose**: Apply KK-style mass hierarchy to frequency modes

**Key Function**: `kk_mode_penalty()`
```python
mass_penalty = sqrt(1.0 + (k/R)²)
```

**Physics Interpretation**:
- Mimics KK mass formula: m_k² = m_0² + (k/R)²
- Higher frequency modes become "heavier"
- Acts as regularization on filter coefficients

**Experiment**:
- Tests different compactification radii R = [1, 5, 10, 50]
- Small R → penalizes high frequencies (smooth filters)
- Large R → allows sharp features
- Shows how R controls mode accessibility

**Results Show**:
- R acts as a physics-based hyperparameter
- Controls smoothness vs sharpness trade-off
- Provides interpretable regularization


### File: `kk_mode_mixing.py`

**Purpose**: Simulate gauge-field-like coupling between modes

**Key Function**: `coupled_mode_evolution()`
```python
coupling = α × (f[k-1] + f[k+1] - 2×f[k])
```

**Physics Interpretation**:
- Mimics g_μ5 gauge field interactions
- Adjacent modes can exchange energy
- Breaks the "circular symmetry" of independent modes

**Experiment**:
- Tests coupling strengths α = [0, 0.05, 0.1, 0.2]
- α = 0 → independent modes (pure KK)
- α > 0 → modes mix (gauge interaction)
- Measures energy transfer between modes

**Results Show**:
- Coupling strength controls mode interaction
- Energy flows between adjacent frequencies
- Models symmetry breaking in KK theory

---

## 🧪 Proposed Experiments

### Experiment 1: **Adaptive KK Radius Evolution**

**Idea**: Let the neuroevolution discover the optimal compactification radius R

**Implementation**:
```python
# Make R part of the genome
genome = [network_weights..., log_R]
R = exp(genome[-1])  # Ensure R > 0

# Evolution discovers optimal R for each task
```

**Expected Insights**:
- Does evolution prefer smooth (small R) or sharp (large R) filters?
- Different damage patterns may prefer different R values
- R might encode task complexity

**Research Questions**:
- Is there a universal optimal R?
- Do different frequency bands need different R?
- Can R predict reconstruction difficulty?

---

### Experiment 2: **Learnable Mode Coupling Matrix**

**Idea**: Learn a full coupling matrix between modes (generalized g_μ5)

**Implementation**:
```python
# Instead of nearest-neighbor coupling
# Learn full interaction matrix
coupling_matrix = network.predict_coupling(damaged_fft)
mixed_modes = coupling_matrix @ fft_coeffs
```

**Expected Insights**:
- Which mode pairs couple most strongly?
- Does evolution discover sparse coupling (locality)?
- Can non-local couplings help reconstruction?

**Research Questions**:
- Is nearest-neighbor coupling sufficient?
- Do long-range correlations emerge?
- How does coupling structure relate to signal structure?

---

### Experiment 3: **Multi-Radius KK Tower**

**Idea**: Use different R for each frequency band (multi-scale compactification)

**Implementation**:
```python
# Low frequencies: large R (easy to access)
# High frequencies: small R (hard to access)
R_low, R_mid, R_high = genome[-3:]

penalty_low = modes_low / sqrt(1 + (k/R_low)²)
penalty_mid = modes_mid / sqrt(1 + (k/R_mid)²)
penalty_high = modes_high / sqrt(1 + (k/R_high)²)
```

**Expected Insights**:
- Hierarchical structure in frequency importance
- Band-specific "physics"
- Natural frequency prioritization

**Research Questions**:
- Does each band prefer its own R?
- How do the three R values relate?
- Can this improve band-specific agents?

---

### Experiment 4: **KK-Inspired Attention Mechanism**

**Idea**: Use KK mode structure to build attention weights

**Implementation**:
```python
# Attention based on KK mass hierarchy
attention_weights = softmax(-mode_masses / temperature)
attended_modes = attention_weights * filter_coeffs

# Temperature controls focus:
# Low temp → focus on low modes (smooth)
# High temp → uniform attention (sharp)
```

**Expected Insights**:
- Natural frequency prioritization mechanism
- Physics-informed attention
- Interpretable attention patterns

**Research Questions**:
- Better than learned attention?
- How does temperature relate to signal complexity?
- Can attention discover KK structure?

---

### Experiment 5: **Dimensional Reduction via KK Truncation**

**Idea**: Keep only lowest N KK modes (effective field theory)

**Implementation**:
```python
# Truncate to first N modes (low-energy EFT)
n_modes_kept = int(genome[-1] * n_total_modes)
truncated_fft = fft[:n_modes_kept]

# Evolve on reduced space
# Cheaper computation, physics-motivated compression
```

**Expected Insights**:
- How many modes are truly necessary?
- Can truncation improve generalization?
- Physics-based dimensionality reduction

**Research Questions**:
- What's the minimum N for good reconstruction?
- Does optimal N depend on signal type?
- Relationship to compressive sensing?

---

### Experiment 6: **KK Symmetry Breaking Patterns**

**Idea**: Analyze learned coupling patterns for symmetry breaking

**Implementation**:
```python
# After training, extract coupling structure
coupling_matrix = extract_learned_couplings(best_genome)

# Measure symmetry breaking
circular_symmetry = measure_angular_invariance(coupling_matrix)
radial_bias = measure_radial_structure(coupling_matrix)

# Visualize as gauge field configuration
plot_gauge_field(coupling_matrix)
```

**Expected Insights**:
- How does evolution break KK symmetry?
- Preferred coupling patterns
- Visual interpretation of learned physics

**Research Questions**:
- Do patterns relate to signal statistics?
- Are there universal symmetry-breaking modes?
- Connection to gauge theory?

---

### Experiment 7: **Temperature-Dependent KK Compactification**

**Idea**: Vary R during evolution (thermal KK decompactification)

**Implementation**:
```python
# Start with small R (cold = smooth)
# Gradually increase R (heating = allow sharper features)
R(t) = R_min + (R_max - R_min) * (t / t_max)

# Or: adaptive based on fitness
if fitness_improving:
    R *= 1.1  # Allow more modes
else:
    R *= 0.9  # Constrain to smoother solutions
```

**Expected Insights**:
- Curriculum learning via KK radius
- Coarse-to-fine reconstruction
- Physics-based annealing schedule

**Research Questions**:
- Does temperature help convergence?
- Optimal cooling/heating schedule?
- Connection to simulated annealing?

---

## 🎯 Priority Experiments

### Tier 1 (Quick Wins):
1. **Adaptive KK Radius** - Add 1 parameter to genome, immediate results
2. **KK Truncation** - Test compression, computational efficiency
3. **Temperature Annealing** - Simple modification, potentially large impact

### Tier 2 (Medium Effort):
4. **Multi-Radius Tower** - Extends band-specific work naturally
5. **KK Attention** - Novel architecture, publishable if successful
6. **Symmetry Analysis** - Post-hoc analysis of existing results

### Tier 3 (Research Projects):
7. **Learnable Coupling Matrix** - Full gauge field learning
8. **2D KK** (bonus) - Extend to images with 2 compact dimensions

---

## 📊 Evaluation Metrics

### Standard Metrics:
- **MSE**: Reconstruction error
- **Fitness**: 1 / (1 + MSE)
- **Improvement Ratio**: Baseline MSE / Evolved MSE

### KK-Specific Metrics:
- **Effective R**: Measure learned compactification scale
- **Mode Occupancy**: Energy distribution across KK tower
- **Coupling Strength**: Magnitude of mode mixing
- **Symmetry Breaking**: Deviation from circular symmetry
- **Truncation Threshold**: Minimum modes for 95% performance

---

## 🔗 Connections to Other Physics

### Quantum Field Theory:
- KK modes = particle tower
- Compactification = mass generation
- Your agents = discovering effective action

### String Theory:
- Multiple compact dimensions → multi-scale KK
- T-duality → R ↔ 1/R symmetry
- Can you discover this in your system?

### Condensed Matter:
- Phonon modes in crystals
- Brillouin zone = compact momentum space
- Your system = learning lattice dynamics

### Information Theory:
- KK modes = information channels
- Compactification = bandwidth limitation
- Coupling = channel crosstalk

---

## 💡 Key Insights

**What Makes This Powerful:**

1. **Physics-Informed ML**: KK provides principled regularization
2. **Interpretability**: Every parameter has physical meaning
3. **Transferability**: KK concepts apply across domains
4. **Novelty**: First(?) application of KK to neuroevolution

**Potential Impact:**

- **ML Theory**: Physics-based neural architecture search
- **Signal Processing**: New filter design principles
- **Quantum ML**: Bridge to quantum field theory
- **Fundamental Physics**: Test KK ideas in computable system

---

## 📝 Implementation Notes

### Quick Start:
```python
# Run basic KK experiments
python kk_inspired_evolution.py
python kk_mode_mixing.py

# Use in band-specific evolution
from kk_inspired_evolution import kk_mode_penalty
# Apply in fitness function
```

### Advanced Usage:
```python
# Custom KK radius schedule
def adaptive_R(generation, fitness):
    if fitness > threshold:
        return R * growth_factor
    return R * decay_factor

# Multi-scale KK
R_bands = {'low': 50, 'mid': 10, 'high': 2}
```

### Hyperparameter Guidelines:
- **R range**: [1, 100] for most signals
- **Coupling α**: [0, 0.5] for stability
- **Temperature**: Start at 1.0, anneal to 0.1
- **Truncation**: Keep at least 10% of modes

---

## 🚀 Next Steps

### Immediate:
1. Run existing KK experiments with different signals
2. Analyze learned R values across tasks
3. Visualize mode coupling patterns

### Short-term:
1. Implement adaptive R evolution (Experiment 1)
2. Test multi-radius bands (Experiment 3)
3. Add KK metrics to analyzer

### Long-term:
1. Write paper on KK-inspired neuroevolution
2. Extend to 2D (images)
3. Apply to real-world signal processing tasks
4. Connect to quantum machine learning

---

## 📚 References & Further Reading

**Kaluza-Klein Theory:**
- Original papers: Kaluza (1921), Klein (1926)
- Modern review: "Extra Dimensions in Physics and Astrophysics" (Antoniadis et al.)

**Fourier Analysis:**
- "The Fourier Transform and Its Applications" (Bracewell)
- "Understanding Digital Signal Processing" (Lyons)

**Neuroevolution:**
- "Deep Neuroevolution" (Uber AI Labs)
- "Hybrid Gradient/Evolutionary Algorithms" (Stanley et al.)

**Related Work:**
- Physics-informed neural networks (PINNs)
- Symmetry-based neural architectures
- Geometric deep learning

---

**Generated**: 2025-01-06
**Project**: Fourier Memory & Neuroevolution
**Author**: KK-Inspired Experiments Framework


