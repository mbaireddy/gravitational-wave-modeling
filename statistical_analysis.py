#!/usr/bin/env python3
"""
Statistical & Convergence Analysis for Gravitational Wave Simulations
======================================================================

Performs rigorous statistical analysis on BBH merger simulation output,
including convergence testing, noise characterization, uncertainty
quantification, and multi-resolution comparison.

Covers:
  - Large dataset processing (HDF5 multi-resolution grid data)
  - Statistical analysis (convergence order, residuals, confidence intervals)
  - Time-series analysis (autocorrelation, power spectral density, stationarity)

Author: Maya Baireddy
Date: 2026-02-21

Usage:
    python statistical_analysis.py <output_dir> [--resolutions low med high]
    python statistical_analysis.py --demo  (runs with synthetic data)
"""

import os
import sys
import argparse
import numpy as np
from scipy import stats, signal
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Large Dataset Processing: HDF5 Grid Data Reader
# ---------------------------------------------------------------------------

def load_hdf5_grid(filepath, dataset_name="ADMBASE::metric_xx"):
    """
    Load large HDF5 grid datasets from CarpetIOHDF5 output.

    Handles multi-level AMR data by reading each refinement level
    and assembling a uniform grid representation.

    Parameters
    ----------
    filepath : str
        Path to the HDF5 file.
    dataset_name : str
        Name of the dataset within the HDF5 file.

    Returns
    -------
    data : dict
        Dictionary with refinement levels as keys, containing
        grid data arrays and metadata.
    """
    try:
        import h5py
    except ImportError:
        print("WARNING: h5py not installed. Using fallback mode.")
        return None

    data = {}
    with h5py.File(filepath, "r") as f:
        for key in f.keys():
            if dataset_name.replace("::", "-") in key or dataset_name in key:
                ds = f[key]
                level_data = {
                    "values": ds[()],
                    "shape": ds.shape,
                    "attrs": dict(ds.attrs),
                }
                # Extract refinement level from dataset name
                rl = ds.attrs.get("level", 0)
                if rl not in data:
                    data[rl] = []
                data[rl].append(level_data)

    return data


def process_large_timeseries(directory, pattern="mp_Psi4r_l2_m2_r*.asc",
                             chunk_size=100000):
    """
    Process large time-series files in chunks to manage memory for
    simulations with millions of timesteps.

    Parameters
    ----------
    directory : str
        Path to output directory.
    pattern : str
        Glob pattern for files.
    chunk_size : int
        Number of lines to process per chunk.

    Returns
    -------
    results : dict
        Running statistics (mean, variance, min, max, count).
    """
    import glob
    files = sorted(glob.glob(os.path.join(directory, pattern)))

    running_stats = {
        "count": 0, "mean": 0.0, "M2": 0.0,
        "min": np.inf, "max": -np.inf
    }

    for fpath in files:
        with open(fpath, "r") as f:
            chunk = []
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                vals = line.strip().split()
                if len(vals) >= 2:
                    chunk.append(float(vals[1]))

                if len(chunk) >= chunk_size:
                    _update_running_stats(running_stats, np.array(chunk))
                    chunk = []

            if chunk:
                _update_running_stats(running_stats, np.array(chunk))

    # Finalize variance
    if running_stats["count"] > 1:
        running_stats["variance"] = running_stats["M2"] / (running_stats["count"] - 1)
        running_stats["std"] = np.sqrt(running_stats["variance"])
    else:
        running_stats["variance"] = 0.0
        running_stats["std"] = 0.0

    return running_stats


def _update_running_stats(stats_dict, new_data):
    """Welford's online algorithm for running mean and variance."""
    for x in new_data:
        stats_dict["count"] += 1
        delta = x - stats_dict["mean"]
        stats_dict["mean"] += delta / stats_dict["count"]
        delta2 = x - stats_dict["mean"]
        stats_dict["M2"] += delta * delta2
        stats_dict["min"] = min(stats_dict["min"], x)
        stats_dict["max"] = max(stats_dict["max"], x)


# ---------------------------------------------------------------------------
# Convergence Analysis
# ---------------------------------------------------------------------------

def convergence_test(t_low, d_low, t_med, d_med, t_high, d_high,
                     dx_low=8.0, dx_med=4.0, dx_high=2.0):
    """
    Perform Richardson convergence test using three resolutions.

    For an nth-order scheme, the error scales as  e ~ h^n, so:
      Q = (d_low - d_med) / (d_med - d_high) = (h_low/h_med)^n - ...

    Parameters
    ----------
    t_low, d_low : np.ndarray
        Time and data from lowest resolution run.
    t_med, d_med : np.ndarray
        Time and data from medium resolution run.
    t_high, d_high : np.ndarray
        Time and data from highest resolution run.
    dx_low, dx_med, dx_high : float
        Grid spacings for each resolution.

    Returns
    -------
    results : dict
        Convergence order, residuals, and diagnostics.
    """
    from scipy.interpolate import interp1d

    # Interpolate all to the coarsest time grid
    t_common = t_low[
        (t_low >= max(t_low[0], t_med[0], t_high[0])) &
        (t_low <= min(t_low[-1], t_med[-1], t_high[-1]))
    ]

    interp_med = interp1d(t_med, d_med, kind="cubic", fill_value="extrapolate")
    interp_high = interp1d(t_high, d_high, kind="cubic", fill_value="extrapolate")

    d_low_c = np.interp(t_common, t_low, d_low)
    d_med_c = interp_med(t_common)
    d_high_c = interp_high(t_common)

    # Residuals between resolution levels
    res_lm = d_low_c - d_med_c   # low - medium
    res_mh = d_med_c - d_high_c  # medium - high

    # Pointwise convergence factor
    ratio = dx_low / dx_med
    with np.errstate(divide="ignore", invalid="ignore"):
        Q = np.where(np.abs(res_mh) > 1e-15,
                     np.abs(res_lm) / np.abs(res_mh), np.nan)

    # Estimate convergence order: Q = ratio^n => n = log(Q) / log(ratio)
    Q_valid = Q[np.isfinite(Q) & (Q > 0)]
    if len(Q_valid) > 0:
        n_pointwise = np.log(Q_valid) / np.log(ratio)
        n_mean = np.nanmean(n_pointwise)
        n_median = np.nanmedian(n_pointwise)
        n_std = np.nanstd(n_pointwise)
        ci_95 = stats.t.interval(0.95, len(n_pointwise) - 1,
                                 loc=n_mean, scale=stats.sem(n_pointwise))
    else:
        n_mean = n_median = n_std = np.nan
        ci_95 = (np.nan, np.nan)

    # L2 norms of residuals
    l2_lm = np.sqrt(np.mean(res_lm ** 2))
    l2_mh = np.sqrt(np.mean(res_mh ** 2))

    results = {
        "time": t_common,
        "residual_low_med": res_lm,
        "residual_med_high": res_mh,
        "convergence_factor_Q": Q,
        "convergence_order_mean": n_mean,
        "convergence_order_median": n_median,
        "convergence_order_std": n_std,
        "convergence_order_95CI": ci_95,
        "L2_norm_low_med": l2_lm,
        "L2_norm_med_high": l2_mh,
        "expected_ratio": ratio,
    }

    return results


def generate_synthetic_convergence_data(n_points=2000, true_order=4.0,
                                        noise_level=1e-4):
    """
    Generate synthetic multi-resolution data for demonstration.

    Produces three "resolution levels" of a damped sinusoid with
    controlled numerical error scaling as h^n.

    Returns t_low, d_low, t_med, d_med, t_high, d_high
    """
    np.random.seed(42)

    # "True" solution: damped chirp (models inspiral waveform)
    t = np.linspace(0, 500, n_points * 4)

    def exact(t):
        freq = 0.02 + 0.0001 * t
        amp = 0.1 * np.exp(-0.001 * (t - 300) ** 2 / 100)
        return amp * np.sin(2 * np.pi * np.cumsum(freq) * (t[1] - t[0]))

    dx_low, dx_med, dx_high = 8.0, 4.0, 2.0
    soln = exact(t)

    # Add resolution-dependent error
    e_low = (dx_low ** true_order) * 0.01 * np.sin(0.1 * t)
    e_med = (dx_med ** true_order) * 0.01 * np.sin(0.1 * t)
    e_high = (dx_high ** true_order) * 0.01 * np.sin(0.1 * t)

    noise = noise_level * np.random.randn(len(t))

    t_low = t[::4]
    d_low = soln[::4] + e_low[::4] + noise[::4]
    t_med = t[::2]
    d_med = soln[::2] + e_med[::2] + noise[::2]
    t_high = t
    d_high = soln + e_high + noise

    return t_low, d_low, t_med, d_med, t_high, d_high


# ---------------------------------------------------------------------------
# Time-Series Statistical Analysis
# ---------------------------------------------------------------------------

def compute_psd(time, data, nperseg=None):
    """
    Compute Power Spectral Density using Welch's method.

    Parameters
    ----------
    time : np.ndarray
    data : np.ndarray
    nperseg : int, optional

    Returns
    -------
    freqs : np.ndarray
    psd : np.ndarray
    """
    dt = time[1] - time[0]
    fs = 1.0 / dt
    if nperseg is None:
        nperseg = min(256, len(data) // 4)
    freqs, psd = signal.welch(data, fs=fs, nperseg=nperseg)
    return freqs, psd


def compute_autocorrelation(data, max_lag=None):
    """
    Compute normalized autocorrelation function.

    Parameters
    ----------
    data : np.ndarray
    max_lag : int, optional

    Returns
    -------
    lags : np.ndarray
    acf : np.ndarray
    """
    n = len(data)
    if max_lag is None:
        max_lag = n // 4
    data_centered = data - np.mean(data)
    acf_full = np.correlate(data_centered, data_centered, mode="full")
    acf_full /= acf_full[n - 1]  # Normalize by zero-lag
    acf = acf_full[n - 1: n - 1 + max_lag]
    lags = np.arange(max_lag)
    return lags, acf


def stationarity_test(data, n_segments=10):
    """
    Test for stationarity by comparing statistics across segments
    (simplified Augmented Dickey-Fuller-like approach).

    Parameters
    ----------
    data : np.ndarray
    n_segments : int

    Returns
    -------
    results : dict
        Segment means, variances, and overall stationarity assessment.
    """
    segments = np.array_split(data, n_segments)
    means = np.array([np.mean(s) for s in segments])
    variances = np.array([np.var(s) for s in segments])

    # F-test for variance equality (Bartlett's test)
    _, p_bartlett = stats.bartlett(*segments)

    # Kruskal-Wallis test for median equality
    _, p_kruskal = stats.kruskal(*segments)

    is_stationary = (p_bartlett > 0.05) and (p_kruskal > 0.05)

    return {
        "segment_means": means,
        "segment_variances": variances,
        "bartlett_p_value": p_bartlett,
        "kruskal_p_value": p_kruskal,
        "is_stationary": is_stationary,
        "n_segments": n_segments,
    }


def constraint_statistics(ham_data, mom_data=None):
    """
    Compute statistics on Hamiltonian and momentum constraint violations.

    These should converge to zero for a well-posed simulation.

    Parameters
    ----------
    ham_data : np.ndarray
        Hamiltonian constraint violation data.
    mom_data : np.ndarray, optional
        Momentum constraint violation data.

    Returns
    -------
    stats_dict : dict
    """
    result = {
        "hamiltonian": {
            "L2_norm": np.sqrt(np.mean(ham_data ** 2)),
            "Linf_norm": np.max(np.abs(ham_data)),
            "mean": np.mean(ham_data),
            "std": np.std(ham_data),
            "median": np.median(np.abs(ham_data)),
        }
    }

    if mom_data is not None:
        result["momentum"] = {
            "L2_norm": np.sqrt(np.mean(mom_data ** 2)),
            "Linf_norm": np.max(np.abs(mom_data)),
            "mean": np.mean(mom_data),
            "std": np.std(mom_data),
            "median": np.median(np.abs(mom_data)),
        }

    return result


# ---------------------------------------------------------------------------
# Visualization for Statistical Analysis
# ---------------------------------------------------------------------------

def plot_convergence(conv_results, save_path=None):
    """Plot convergence analysis results."""
    plt.rcParams.update({"figure.facecolor": "#0F172A", "axes.facecolor": "#1E293B",
        "axes.edgecolor": "#475569", "axes.labelcolor": "#E2E8F0", "axes.grid": True,
        "grid.color": "#334155", "text.color": "#E2E8F0", "xtick.color": "#94A3B8",
        "ytick.color": "#94A3B8", "savefig.facecolor": "#0F172A"})

    t = conv_results["time"]
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Convergence Analysis", fontsize=15, fontweight="bold", y=0.95)

    # Panel 1: Residuals
    ax = axes[0, 0]
    ax.plot(t, conv_results["residual_low_med"], color="#2563EB", lw=0.8,
            label="Low − Med", alpha=0.9)
    scaled = conv_results["residual_med_high"] * conv_results["expected_ratio"] ** conv_results["convergence_order_mean"]
    ax.plot(t, scaled, color="#DC2626", lw=0.8, ls="--",
            label=f"(Med − High) × {conv_results['expected_ratio']:.0f}^{conv_results['convergence_order_mean']:.1f}", alpha=0.9)
    ax.set_ylabel("Residual"); ax.set_xlabel("Time [M]")
    ax.set_title("Scaled Residuals"); ax.legend(fontsize=9)

    # Panel 2: Convergence order over time
    ax = axes[0, 1]
    Q = conv_results["convergence_factor_Q"]
    n = np.log(Q) / np.log(conv_results["expected_ratio"])
    mask = np.isfinite(n) & (n > 0) & (n < 10)
    ax.scatter(t[mask], n[mask], s=1, alpha=0.3, color="#7C3AED")
    ax.axhline(conv_results["convergence_order_mean"], color="#059669", ls="--",
               lw=1.5, label=f"Mean = {conv_results['convergence_order_mean']:.2f}")
    ax.axhline(conv_results["convergence_order_median"], color="#D97706", ls=":",
               lw=1.5, label=f"Median = {conv_results['convergence_order_median']:.2f}")
    ax.fill_between([t[0], t[-1]],
                    conv_results["convergence_order_95CI"][0],
                    conv_results["convergence_order_95CI"][1],
                    alpha=0.1, color="#059669", label="95% CI")
    ax.set_ylabel("Convergence Order n"); ax.set_xlabel("Time [M]")
    ax.set_title("Pointwise Convergence Order"); ax.legend(fontsize=9)
    ax.set_ylim(0, 8)

    # Panel 3: L2 norm comparison
    ax = axes[1, 0]
    labels = ["Low-Med", "Med-High"]
    norms = [conv_results["L2_norm_low_med"], conv_results["L2_norm_med_high"]]
    bars = ax.bar(labels, norms, color=["#2563EB", "#DC2626"], alpha=0.8, width=0.5)
    ax.set_ylabel("L2 Norm"); ax.set_title("Residual L2 Norms")
    for bar, val in zip(bars, norms):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()*1.05,
                f"{val:.2e}", ha="center", fontsize=10, color="#E2E8F0")

    # Panel 4: Summary statistics
    ax = axes[1, 1]; ax.axis("off")
    info = (
        f"━━━ Convergence Summary ━━━\n\n"
        f"  Grid ratio:     {conv_results['expected_ratio']:.1f}:1\n"
        f"  Order (mean):   {conv_results['convergence_order_mean']:.3f}\n"
        f"  Order (median): {conv_results['convergence_order_median']:.3f}\n"
        f"  Order std:      {conv_results['convergence_order_std']:.3f}\n"
        f"  95% CI:         [{conv_results['convergence_order_95CI'][0]:.3f}, "
        f"{conv_results['convergence_order_95CI'][1]:.3f}]\n"
        f"  L2 (low-med):   {conv_results['L2_norm_low_med']:.4e}\n"
        f"  L2 (med-high):  {conv_results['L2_norm_med_high']:.4e}\n"
    )
    ax.text(0.1, 0.5, info, transform=ax.transAxes, fontsize=12,
            fontfamily="monospace", va="center",
            bbox=dict(boxstyle="round,pad=0.8", fc="#1E293B", ec="#475569", lw=1.5))

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    return fig


def plot_timeseries_statistics(time, data, label="Psi4", save_path=None):
    """Plot PSD, autocorrelation, and stationarity diagnostics."""
    plt.rcParams.update({"figure.facecolor": "#0F172A", "axes.facecolor": "#1E293B",
        "axes.edgecolor": "#475569", "axes.labelcolor": "#E2E8F0", "axes.grid": True,
        "grid.color": "#334155", "text.color": "#E2E8F0", "xtick.color": "#94A3B8",
        "ytick.color": "#94A3B8", "savefig.facecolor": "#0F172A"})

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(f"Time-Series Statistical Analysis — {label}",
                 fontsize=15, fontweight="bold", y=0.95)

    # PSD
    freqs, psd = compute_psd(time, data)
    ax = axes[0, 0]
    ax.semilogy(freqs, psd, color="#2563EB", lw=1)
    ax.set_xlabel("Frequency [1/M]"); ax.set_ylabel("PSD")
    ax.set_title("Power Spectral Density (Welch)")

    # Autocorrelation
    lags, acf = compute_autocorrelation(data)
    ax = axes[0, 1]
    ax.plot(lags, acf, color="#7C3AED", lw=0.8)
    n = len(data)
    ax.axhline(1.96/np.sqrt(n), color="#94A3B8", ls="--", lw=0.8, alpha=0.6)
    ax.axhline(-1.96/np.sqrt(n), color="#94A3B8", ls="--", lw=0.8, alpha=0.6)
    ax.set_xlabel("Lag"); ax.set_ylabel("ACF")
    ax.set_title("Autocorrelation Function")

    # Stationarity
    stat_res = stationarity_test(data)
    ax = axes[1, 0]
    seg_idx = np.arange(stat_res["n_segments"])
    ax.bar(seg_idx - 0.15, stat_res["segment_means"], 0.3, color="#059669",
           alpha=0.8, label="Mean")
    ax2 = ax.twinx()
    ax2.bar(seg_idx + 0.15, stat_res["segment_variances"], 0.3, color="#D97706",
            alpha=0.8, label="Variance")
    ax.set_xlabel("Segment"); ax.set_ylabel("Mean", color="#059669")
    ax2.set_ylabel("Variance", color="#D97706")
    ax.set_title(f"Stationarity (Bartlett p={stat_res['bartlett_p_value']:.3f})")

    # Distribution
    ax = axes[1, 1]
    ax.hist(data, bins=80, density=True, color="#2563EB", alpha=0.6, edgecolor="#1E293B")
    # Overlay normal fit
    mu, sigma = np.mean(data), np.std(data)
    x = np.linspace(data.min(), data.max(), 200)
    ax.plot(x, stats.norm.pdf(x, mu, sigma), color="#DC2626", lw=1.5,
            label=f"N({mu:.2e}, {sigma:.2e})")
    ax.set_xlabel("Value"); ax.set_ylabel("Density")
    ax.set_title("Distribution & Normal Fit"); ax.legend(fontsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    return fig


# ---------------------------------------------------------------------------
# Demo Mode
# ---------------------------------------------------------------------------

def run_demo(plot_dir="plots"):
    """Run full analysis pipeline with synthetic data for demonstration."""
    os.makedirs(plot_dir, exist_ok=True)

    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  Statistical & Convergence Analysis — Demo Mode            ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")

    # 1. Generate synthetic convergence data
    print("[1/4] Generating synthetic multi-resolution data...")
    t_l, d_l, t_m, d_m, t_h, d_h = generate_synthetic_convergence_data(
        n_points=2000, true_order=4.0, noise_level=1e-4
    )
    print(f"       Low:  {len(t_l)} pts, dx=8.0")
    print(f"       Med:  {len(t_m)} pts, dx=4.0")
    print(f"       High: {len(t_h)} pts, dx=2.0")

    # 2. Convergence test
    print("\n[2/4] Running convergence analysis...")
    conv = convergence_test(t_l, d_l, t_m, d_m, t_h, d_h)
    print(f"       Convergence order: {conv['convergence_order_mean']:.3f} "
          f"± {conv['convergence_order_std']:.3f}")
    print(f"       95% CI: [{conv['convergence_order_95CI'][0]:.3f}, "
          f"{conv['convergence_order_95CI'][1]:.3f}]")
    print(f"       Expected: 4.0 (RK4 scheme)")

    # 3. Time-series statistics
    print("\n[3/4] Computing time-series statistics...")
    freqs, psd = compute_psd(t_h, d_h)
    lags, acf = compute_autocorrelation(d_h, max_lag=500)
    stat = stationarity_test(d_h)
    print(f"       PSD peak freq: {freqs[np.argmax(psd)]:.4f} /M")
    print(f"       ACF decorrelation lag: {np.argmax(acf < 0.05)}")
    print(f"       Stationary: {stat['is_stationary']} (p_B={stat['bartlett_p_value']:.3f})")

    # 4. Generate plots
    print("\n[4/4] Generating analysis plots...")
    plot_convergence(conv, save_path=os.path.join(plot_dir, "08_convergence.png"))
    plt.close()
    plot_timeseries_statistics(t_h, d_h, label="Synthetic Waveform",
                               save_path=os.path.join(plot_dir, "09_statistics.png"))
    plt.close()

    print(f"\n✓ Demo analysis complete. Plots saved to: {plot_dir}/")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Statistical & convergence analysis for GW simulations."
    )
    parser.add_argument("output_dir", nargs="?", default=None,
                        help="Simulation output directory.")
    parser.add_argument("--demo", action="store_true",
                        help="Run demo with synthetic data.")
    parser.add_argument("--plot-dir", type=str, default="plots",
                        help="Directory to save plots.")
    args = parser.parse_args()

    if args.demo or args.output_dir is None:
        run_demo(plot_dir=args.plot_dir)
    else:
        print("Loading simulation data from:", args.output_dir)
        # Load actual data and run analysis...
        # This would use load_psi4 from analyze_waveform.py
        try:
            from analyze_waveform import load_psi4, read_multipole_ascii
            t, psi4 = load_psi4(args.output_dir)
            plot_timeseries_statistics(t, np.real(psi4), label="Re(Psi4)",
                                       save_path=os.path.join(args.plot_dir, "09_statistics.png"))
        except Exception as e:
            print(f"Error loading data: {e}")
            print("Falling back to demo mode...")
            run_demo(plot_dir=args.plot_dir)


if __name__ == "__main__":
    main()
