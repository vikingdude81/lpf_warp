
# Fourier Memory Experiment Ideas

## 🧪 Suggested Future Experiments

### 1. **Multi-Scale Fourier Memory** (Wavelet-inspired) ⭐ IMPLEMENTING
Test how different frequency bands contribute to memory reconstruction. Damage low, mid, and high frequencies separately to see their relative importance.

**Implementation:**
- Low frequencies only (0-25%)
- Mid frequencies (25-75%)  
- High frequencies (75-100%)

**Expected insights:**
- Which frequency band is most critical for reconstruction?
- How does the "importance hierarchy" of frequencies affect memory?
- Runs fast (~5 minutes) and provides fascinating results

### 2. **Noisy Channel Communication**
Instead of zeroing frequencies, add Gaussian noise. Test if the evolved agent can learn to denoise better than classical Wiener filtering.

**Implementation:**
- Add σ² noise to frequency coefficients
- Compare evolved denoising vs Wiener filter
- Test different SNR levels

### 3. **Sparse Reconstruction** (Compressive Sensing)
Damage 70-90% of frequencies randomly. Can the agent learn which few frequencies are most informative?

**Key concepts:**
- Relates to compressed sensing theory
- L1 minimization for sparse recovery
- Test if evolution finds similar solutions to CS algorithms

### 4. **Multi-Memory Association**
Store multiple memories in the same frequency space (superposition). Can the agent learn to separate overlapping patterns?

**Challenges:**
- Classic holographic memory problem
- Cross-talk between memories
- Requires associative recall mechanisms

### 5. **2D Image Reconstruction**
Apply the same concept to 2D FFT (images). Damage patches of the frequency domain and see if the agent learns better inpainting than naive IFFT.

**Implementation:**
- Use 2D FFT on grayscale images
- Damage frequency quadrants
- Visual results are compelling

### 6. **Adaptive Filter Evolution**
Instead of fixed damage, have damage patterns change each generation. Can the agent learn a general repair strategy?

**Key insight:**
- Tests generalization
- Meta-learning for robustness
- More realistic noise model

### 7. **Phase-Only vs Magnitude-Only**
Separate FFT into phase and magnitude. Which carries more information? Can the agent reconstruct from just one?

**Classic signal processing question:**
- Phase is often more important than magnitude
- Test reconstruction from phase-only or magnitude-only

### 8. **Benchmark Against Classical Methods**
Compare evolved filters against:
- Wiener filters
- Low-pass filters  
- Interpolation methods
- Adaptive filters

**Provides context for:**
- How good is evolution vs hand-crafted solutions?
- What strategies did evolution discover?

## 📊 Priority Order

1. **Multi-Scale Fourier Memory** - Quick, insightful, foundational
2. **Noisy Channel Communication** - Practical, relates to real systems
3. **Phase vs Magnitude** - Classic question, surprising results
4. **2D Image Reconstruction** - Visual, compelling demonstrations
5. **Sparse Reconstruction** - Advanced, relates to modern CS theory

## 🔬 Research Questions

- Can evolved agents discover classical signal processing techniques?
- What novel strategies emerge from gradient-guided evolution?
- How does the architecture (filter vs full network) affect learned solutions?
- What is the sample efficiency of hybrid neuroevolution?

