# Gravitational Wave Modeling — Binary Black Hole Merger

> **Numerical relativity simulation and analysis of gravitational waves from a binary black hole merger using the Einstein Toolkit.**

This repository contains a complete pipeline for simulating, analyzing, and visualizing gravitational waves from an equal-mass, non-spinning binary black hole (BBH) system. It demonstrates independent computational research spanning numerical modeling, statistical analysis, time-series processing, data visualization, and large-dataset handling.

---

## Repository Contents

| File | Description |
|------|-------------|
| `bbh_merger.par` | Einstein Toolkit parameter file for the BBH merger simulation |
| `analyze_waveform.py` | Extracts gravitational wave strain h(t) from simulation output |
| `visualize_gw.py` | Generates 7 publication-quality visualization plots |
| `statistical_analysis.py` | Convergence testing, PSD, autocorrelation, and uncertainty quantification |
| `requirements.txt` | Python dependencies |

---

## Physics Background

When two black holes orbit each other, they lose energy through **gravitational wave** radiation, spiraling inward until they merge into a single black hole. This process has three phases:

1. **Inspiral** — The two BHs orbit each other, gradually losing energy. The gravitational wave frequency increases (chirps).
2. **Merger** — The BHs plunge together. The wave amplitude peaks.
3. **Ringdown** — The merged BH settles to a Kerr black hole, emitting damped oscillations.

This simulation solves **Einstein's field equations** of General Relativity numerically using the **BSSN formulation** with **moving puncture gauge conditions**.

---

## Prerequisites

### Einstein Toolkit
Install the Einstein Toolkit following the [official guide](https://einsteintoolkit.org/documentation/new-user-tutorial.html):

```bash
# Download the GetComponents script
curl -kLO https://raw.githubusercontent.com/gridaphobe/CRL/ET_2024_05/GetComponents
chmod a+x GetComponents

# Fetch the Einstein Toolkit
./GetComponents --parallel https://bitbucket.org/einsteintoolkit/manifest/raw/ET_2024_05/einsteintoolkit.th

# Compile with the SimFactory
cd Cactus
./simfactory/bin/sim setup-silent
./simfactory/bin/sim build -j4 --thornlist thornlists/einsteintoolkit.th
```

### Python Environment
```bash
pip install -r requirements.txt
```

Required packages: `numpy`, `scipy`, `matplotlib`, `h5py`

---

## Parameter File Walkthrough (`bbh_merger.par`)

The `.par` file configures every aspect of the numerical simulation. Here is a section-by-section explanation:

### 1. Active Thorns
```
ActiveThorns = "Time MoL Carpet CarpetRegrid2 ML_BSSN TwoPunctures ..."
```
**Thorns** are modular components in the Cactus framework. Each provides specific functionality:

| Thorn Category | Thorns | Purpose |
|----------------|--------|---------|
| **Driver (AMR)** | `Carpet`, `CarpetRegrid2`, `CarpetLib` | Adaptive mesh refinement grid infrastructure |
| **Coordinates** | `CoordBase`, `CartGrid3D`, `SymBase` | Define the 3D Cartesian computational domain |
| **Initial Data** | `TwoPunctures` | Generate Bowen-York initial data for two black holes |
| **Evolution** | `ML_BSSN`, `ML_BSSN_Helper` | Solve Einstein equations in BSSN formulation |
| **Gauge** | `CoordGauge` | Lapse and shift evolution (1+log, Gamma-driver) |
| **Analysis** | `AHFinderDirect`, `PunctureTracker`, `QuasiLocalMeasures` | Track apparent horizons and measure BH properties |
| **Wave Extraction** | `WeylScal4`, `Multipole` | Extract Psi4 Weyl scalar and decompose into spherical harmonics |
| **I/O** | `CarpetIOASCII`, `CarpetIOHDF5`, `IOScalar` | Output simulation data in various formats |
| **Time Integration** | `MoL`, `Time` | 4th-order Runge-Kutta Method of Lines |
| **Dissipation** | `Dissipation` | Kreiss-Oliger dissipation for numerical stability |

### 2. Grid Structure (Carpet AMR)
```
CoordBase::xmin = -400.0    # Domain: [-400, 400]^3 in units of M
CoordBase::dx   = 8.0       # Base grid spacing: 8 M

Carpet::max_refinement_levels = 7   # 7 levels of refinement
```

The simulation uses **Adaptive Mesh Refinement** (AMR) with the **Carpet** driver:
- **Domain size**: 800 M across each dimension (M = total mass)
- **Base resolution**: dx = 8.0 M on the coarsest grid
- **Finest resolution**: dx = 8.0 / 2⁶ = **0.125 M** (after 6 refinements)
- **Refinement boxes** are centered on each puncture and follow their motion

The resolution hierarchy provides fine grids near the black holes (where curvature is strong) while keeping the far-field on coarser grids for computational efficiency.

### 3. Initial Data (TwoPunctures)
```
TwoPunctures::par_b         = 5.0      # Half-separation = 5 M (total d = 10 M)
TwoPunctures::par_m_plus    = 0.4824   # Bare mass of BH 1
TwoPunctures::par_m_minus   = 0.4824   # Bare mass of BH 2
TwoPunctures::par_P_plus[1] = 0.0933   # Tangential momentum for quasi-circular orbit
```

- **Equal-mass system**: Each BH has bare mass ≈ 0.48 M (ADM mass ≈ 0.5 M each)
- **Initial separation**: d = 10 M (coordinate distance)
- **Quasi-circular orbit**: Tangential momenta chosen so the BHs start on a nearly circular orbit
- **Non-spinning**: All spin parameters set to zero
- The TwoPunctures solver uses a spectral method (24×24×12 collocation points) to solve the constraint equations

### 4. Evolution (ML_BSSN)
```
ML_BSSN::harmonicN       = 1      # 1+log slicing
ML_BSSN::harmonicF       = 2.0    # f(α) = 2/α
ML_BSSN::shiftGammaCoeff = 0.75   # Gamma-driver shift
```

The BSSN (Baumgarte-Shapiro-Shibata-Nakamura) formulation decomposes the 4D Einstein equations into:
- **Conformal factor** (φ) — tracks spatial curvature
- **Conformal metric** (γ̃ᵢⱼ) — shape of space
- **Extrinsic curvature** (K, Ãᵢⱼ) — how space curves in time
- **Connection functions** (Γ̃ⁱ) — auxiliary variables for stability

**Gauge conditions** (coordinate choices):
- **1+log slicing**: The lapse α collapses near singularities, keeping the simulation stable
- **Gamma-driver shift**: The shift vector βⁱ adapts to follow the puncture motion

### 5. Wave Extraction (WeylScal4 + Multipole)
```
Multipole::nradii    = 5             # Extract at 5 radii
Multipole::radius[0] = 30.0          # Closest extraction sphere
Multipole::radius[4] = 150.0         # Farthest extraction sphere
Multipole::l_max     = 4             # Decompose up to l=4
Multipole::variables = "WeylScal4::Psi4r{sw=-2} WeylScal4::Psi4i{sw=-2}"
```

- **Psi4 (Ψ₄)** is a complex Weyl scalar that encodes outgoing gravitational radiation
- It is related to the strain by: **Ψ₄ = d²h/dt²** (where h = h₊ − ih×)
- Extracted on coordinate spheres at r = 30, 50, 75, 100, 150 M
- Decomposed into **spin-weighted spherical harmonics** Y⁻²ₗₘ up to l = 4
- The dominant mode is **(l, m) = (2, 2)** for equal-mass non-spinning systems

### 6. Output Configuration
```
IOASCII::out1D_every       = 512    # 1D ASCII profiles every 512 iterations
CarpetIOHDF5::out2D_every  = 512    # 2D HDF5 slices every 512 iterations
IOScalar::outScalar_every  = 64     # Scalar reductions (L2 norms) every 64 iterations
```

The simulation outputs:
- **1D ASCII profiles**: Metric components, lapse, constraints along coordinate axes
- **2D HDF5 slices**: Lapse, conformal factor, Psi4 on coordinate planes
- **Scalar reductions**: L2 norms of Hamiltonian and momentum constraints
- **Multipole data**: Psi4 spherical harmonic coefficients (the main waveform data)
- **Checkpoints**: Full state snapshots every 8192 iterations for restart capability

### 7. Time Evolution
```
Cactus::cctk_final_time = 1500.0   # Evolve for 1500 M total time
Time::dtfac             = 0.25     # Courant factor dt = 0.25 * dx
MoL::ODE_Method         = "RK4"    # 4th-order Runge-Kutta
```

- Total simulation time: **1500 M** (covers ~7 orbits of inspiral + merger + ringdown)
- Time step set by Courant condition: dt = 0.25 × dx for CFL stability
- 4th-order Runge-Kutta integration for accuracy

---

## Running the Simulation

```bash
# Navigate to your Einstein Toolkit Cactus directory
cd ~/Cactus

# Copy the parameter file
cp /path/to/bbh_merger.par par/

# Submit the simulation using SimFactory
./simfactory/bin/sim create-submit bbh_merger \
    --parfile par/bbh_merger.par \
    --procs 64 --walltime 48:00:00

# Monitor progress
./simfactory/bin/sim get-output-dir bbh_merger
tail -f <output_dir>/bbh_merger.out
```

**Typical resource requirements:**
- ~64 CPU cores for reasonable turnaround
- ~48 hours wall-clock time
- ~20 GB disk space for output

---

## Analysis Scripts

### 1. Waveform Analysis (`analyze_waveform.py`)

Extracts the gravitational wave strain h(t) from the raw Ψ₄ simulation output:

```bash
# Analyze the dominant (l=2, m=2) mode at extraction radius r=100 M
python analyze_waveform.py /path/to/simulation/output

# Specify different mode and radius
python analyze_waveform.py /path/to/output --ell 2 --emm 2 --radius 150.0

# Save results for later visualization
python analyze_waveform.py /path/to/output --save gw_results.npz
```

**What it computes:**
| Quantity | Method |
|----------|--------|
| Strain h₊(t), h×(t) | Fixed-Frequency Integration of Ψ₄ |
| Merger time | Peak of amplitude envelope |
| Instantaneous frequency | Analytic signal phase derivative |
| Ringdown frequency | FFT of post-merger signal |
| Radiated energy | Isaacson formula integration |

### 2. Data Visualization (`visualize_gw.py`)

Generates 7 publication-quality plots:

```bash
# From simulation output
python visualize_gw.py /path/to/simulation/output --plot-dir plots/

# From saved analysis results
python visualize_gw.py --from-npz gw_results.npz --plot-dir plots/
```

**Generated plots:**
1. `01_strain_waveform.png` — h₊ and h× time series
2. `02_amplitude_phase.png` — Amplitude envelope and phase evolution
3. `03_frequency_chirp.png` — Instantaneous GW frequency (chirp)
4. `04_spectrogram.png` — Time-frequency representation
5. `05_psi4_raw.png` — Raw Weyl scalar Ψ₄
6. `06_energy.png` — Radiated energy (power and cumulative)
7. `07_summary.png` — Multi-panel summary figure

### 3. Statistical Analysis (`statistical_analysis.py`)

Performs rigorous statistical and convergence analysis:

```bash
# Run demo with synthetic data
python statistical_analysis.py --demo --plot-dir plots/

# Analyze actual simulation output
python statistical_analysis.py /path/to/output --plot-dir plots/
```

**Capabilities:**
| Category | Methods |
|----------|---------|
| **Convergence Testing** | Richardson extrapolation, pointwise convergence order, 95% confidence intervals |
| **Time-Series Analysis** | Power spectral density (Welch), autocorrelation, stationarity testing (Bartlett, Kruskal-Wallis) |
| **Statistical Diagnostics** | L2/L∞ constraint norms, distribution fitting, running statistics (Welford's algorithm) |
| **Large Dataset Processing** | Chunked file reading, HDF5 multi-level AMR data, streaming statistics |

---

## Computational Research Coverage

This project demonstrates proficiency in five key areas of independent computational research:

| Area | Implementation |
|------|---------------|
| **Numerical Modeling** | BSSN formulation of Einstein's equations, 4th-order Runge-Kutta time integration, AMR grid hierarchy, Bowen-York initial data via spectral solver |
| **Statistical Analysis** | Richardson convergence testing with confidence intervals, constraint violation norms, Bartlett/Kruskal-Wallis stationarity tests, distribution fitting |
| **Time-Series Analysis** | Fixed-frequency integration (Ψ₄ → strain), Welch PSD estimation, autocorrelation functions, instantaneous frequency via analytic signal, spectrograms |
| **Data Visualization** | 7 publication-quality plot types with dark premium theme, multi-panel summary figures, time-frequency spectrograms, cumulative energy plots |
| **Large Dataset Processing** | Chunked I/O for multi-million-row files, HDF5 AMR data parsing, Welford's online algorithm for streaming statistics, memory-efficient processing |

---

## Expected Simulation Output

For an equal-mass non-spinning BBH merger starting at separation d = 10 M:

| Quantity | Expected Value |
|----------|---------------|
| Number of orbits before merger | ~5–7 |
| Merger time | ~800–1000 M |
| Peak strain (l=2, m=2) | ~0.3–0.4 (in r·h/M) |
| Ringdown frequency | ~0.08 1/M |
| Final BH mass | ~0.95 M (5% radiated) |
| Final BH spin | ~0.69 (dimensionless) |
| Total radiated energy | ~3.5–5% of initial mass |

---

## References

- [Einstein Toolkit Documentation](https://einsteintoolkit.org/documentation/)
- [Einstein Toolkit New User Tutorial](https://einsteintoolkit.org/documentation/new-user-tutorial.html)
- Baumgarte & Shapiro, *Numerical Relativity* (Cambridge, 2010)
- Ansorg et al., [TwoPunctures: A spectral initial data solver](https://arxiv.org/abs/gr-qc/0404056)
- Baker et al., [Moving puncture approach to BBH simulations](https://arxiv.org/abs/gr-qc/0511103)
- Campanelli et al., [Accurate evolutions of orbiting BBH systems](https://arxiv.org/abs/gr-qc/0511048)
- Reisswig & Pollney, [Notes on the integration of Ψ₄](https://arxiv.org/abs/1006.1632)

---

## License

This project is provided for educational and research purposes. See the [Einstein Toolkit license](https://einsteintoolkit.org/license.html) for toolkit-specific terms.

---

*Author: Maya Baireddy | Created: February 2026*
