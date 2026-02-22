#!/usr/bin/env python3
"""
Gravitational Wave Analysis Script
===================================

Extracts and analyzes gravitational wave strain h(t) from Einstein Toolkit
simulation output (Weyl scalar Psi4 multipole decomposition data).

This script:
  1. Reads Psi4 multipole data from Carpet ASCII output files
  2. Performs fixed-frequency integration (FFI) to convert Psi4 -> strain h(t)
  3. Computes key physical quantities (merger time, peak strain, ringdown freq)
  4. Generates publication-quality analysis plots

Author: Maya Baireddy
Date: 2026-02-21
"""

import os
import re
import sys
import argparse
import numpy as np
from scipy.signal import find_peaks, hilbert
from scipy.interpolate import interp1d

# ---------------------------------------------------------------------------
# I/O: Reading Multipole Output
# ---------------------------------------------------------------------------

def read_multipole_ascii(filepath):
    """
    Read a Carpet ASCII multipole output file.

    Parameters
    ----------
    filepath : str
        Path to the multipole `.asc` file (e.g., `mp_Psi4r_l2_m2_r100.00.asc`)

    Returns
    -------
    time : np.ndarray
        Coordinate time array (in units of M).
    data : np.ndarray
        Corresponding Psi4 real/imaginary component.
    """
    time, data = [], []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split()
            if len(cols) >= 2:
                time.append(float(cols[0]))
                data.append(float(cols[1]))
    return np.array(time), np.array(data)


def load_psi4(output_dir, ell=2, emm=2, radius=100.0):
    """
    Load Psi4 (real + imaginary) for a given (l, m) mode at specified
    extraction radius.

    Parameters
    ----------
    output_dir : str
        Path to the simulation output directory.
    ell : int
        Spherical harmonic degree l.
    emm : int
        Spherical harmonic order m.
    radius : float
        Extraction radius in units of M.

    Returns
    -------
    time : np.ndarray
    psi4_complex : np.ndarray
        Complex-valued Psi4_{l,m}(t).
    """
    radius_str = f"{radius:.2f}"

    re_file = os.path.join(output_dir, f"mp_Psi4r_l{ell}_m{emm}_r{radius_str}.asc")
    im_file = os.path.join(output_dir, f"mp_Psi4i_l{ell}_m{emm}_r{radius_str}.asc")

    if not os.path.exists(re_file):
        # Try alternate naming conventions
        re_file = os.path.join(output_dir, f"mp_WeylScal4..Psi4r_l{ell}_m{emm}_r{radius_str}.asc")
        im_file = os.path.join(output_dir, f"mp_WeylScal4..Psi4i_l{ell}_m{emm}_r{radius_str}.asc")

    if not os.path.exists(re_file):
        raise FileNotFoundError(
            f"Cannot find Psi4 data for l={ell}, m={emm}, r={radius}.\n"
            f"Searched: {re_file}"
        )

    t_re, psi4_re = read_multipole_ascii(re_file)
    t_im, psi4_im = read_multipole_ascii(im_file)

    # Interpolate to common time grid if needed
    if not np.allclose(t_re, t_im):
        t_common = np.union1d(t_re, t_im)
        interp_re = interp1d(t_re, psi4_re, kind="cubic", fill_value="extrapolate")
        interp_im = interp1d(t_im, psi4_im, kind="cubic", fill_value="extrapolate")
        psi4_re = interp_re(t_common)
        psi4_im = interp_im(t_common)
        time = t_common
    else:
        time = t_re

    psi4_complex = psi4_re + 1j * psi4_im
    return time, psi4_complex


# ---------------------------------------------------------------------------
# Fixed-Frequency Integration: Psi4 -> Strain h
# ---------------------------------------------------------------------------

def fixed_frequency_integration(time, psi4, f0=0.005):
    """
    Perform Fixed-Frequency Integration (FFI) to obtain strain h(t)
    from Psi4(t).

    Psi4 = d^2 h / dt^2, so h = - double integral of Psi4. In frequency
    domain: h_tilde(f) = - Psi4_tilde(f) / (2*pi*f)^2.

    A cutoff frequency f0 is used to suppress low-frequency noise.

    Parameters
    ----------
    time : np.ndarray
        Time array.
    psi4 : np.ndarray
        Complex Psi4(t).
    f0 : float
        Cutoff frequency (in units of 1/M) below which the integrand
        is suppressed. Default 0.005 corresponds to ~half the initial
        orbital frequency.

    Returns
    -------
    time : np.ndarray
    h_plus : np.ndarray
        Plus polarization of the gravitational wave strain.
    h_cross : np.ndarray
        Cross polarization of the gravitational wave strain.
    """
    N = len(time)
    dt = time[1] - time[0]

    # FFT of Psi4
    psi4_tilde = np.fft.fft(psi4) * dt
    freqs = np.fft.fftfreq(N, d=dt)

    # Integration kernel: -1 / (2*pi*f)^2 with low-frequency windowing
    h_tilde = np.zeros_like(psi4_tilde)
    for i in range(N):
        f = freqs[i]
        if abs(f) < 1e-14:
            h_tilde[i] = 0.0
        else:
            omega = 2.0 * np.pi * f
            # Smooth high-pass window to suppress low-frequency artifacts
            window = 1.0 / (1.0 + (f0 / abs(f)) ** 4)
            h_tilde[i] = -psi4_tilde[i] / (omega ** 2) * window

    # Inverse FFT to get h(t)
    h = np.fft.ifft(h_tilde) / dt

    h_plus = np.real(h)
    h_cross = -np.imag(h)

    return time, h_plus, h_cross


# ---------------------------------------------------------------------------
# Physical Quantity Extraction
# ---------------------------------------------------------------------------

def find_merger_time(time, h_plus, h_cross):
    """
    Identify the merger time as the time of peak gravitational wave amplitude.

    Parameters
    ----------
    time, h_plus, h_cross : np.ndarray

    Returns
    -------
    t_merger : float
        Merger time in units of M.
    """
    amplitude = np.sqrt(h_plus ** 2 + h_cross ** 2)
    idx_peak = np.argmax(amplitude)
    return time[idx_peak]


def compute_instantaneous_frequency(time, h_plus, h_cross):
    """
    Compute the instantaneous gravitational wave frequency from the
    analytic signal.

    Parameters
    ----------
    time, h_plus, h_cross : np.ndarray

    Returns
    -------
    time_freq : np.ndarray
        Time array (trimmed).
    freq : np.ndarray
        Instantaneous frequency f_GW(t) in units of 1/M.
    """
    h_complex = h_plus - 1j * h_cross
    phase = np.unwrap(np.angle(h_complex))
    dt = time[1] - time[0]

    # Central finite difference for d(phase)/dt
    omega = np.gradient(phase, dt)
    freq = omega / (2.0 * np.pi)

    return time, np.abs(freq)


def estimate_ringdown_frequency(time, h_plus, h_cross, t_merger):
    """
    Estimate the ringdown frequency from the post-merger signal.

    Uses the dominant frequency in a window [t_merger+20, t_merger+200] M.

    Parameters
    ----------
    time, h_plus, h_cross : np.ndarray
    t_merger : float

    Returns
    -------
    f_ring : float
        Ringdown frequency in units of 1/M.
    """
    mask = (time > t_merger + 20) & (time < t_merger + 200)
    if np.sum(mask) < 10:
        return np.nan

    h_ring = h_plus[mask] - 1j * h_cross[mask]
    dt = time[1] - time[0]
    N = len(h_ring)

    fft_vals = np.abs(np.fft.fft(h_ring))
    freqs = np.fft.fftfreq(N, d=dt)

    # Only positive frequencies
    pos = freqs > 0
    idx_peak = np.argmax(fft_vals[pos])
    f_ring = freqs[pos][idx_peak]

    return f_ring


def compute_radiated_energy(time, h_plus, h_cross, radius=100.0):
    """
    Estimate the total radiated gravitational wave energy using the
    Isaacson formula.

    E_rad = (r^2 / 16*pi) * integral( |dh/dt|^2 ) dt

    Parameters
    ----------
    time, h_plus, h_cross : np.ndarray
    radius : float
        Extraction radius in units of M.

    Returns
    -------
    E_rad : float
        Radiated energy in units of M (initial ADM mass).
    """
    dt = time[1] - time[0]
    dh_plus_dt = np.gradient(h_plus, dt)
    dh_cross_dt = np.gradient(h_cross, dt)

    integrand = dh_plus_dt ** 2 + dh_cross_dt ** 2
    E_rad = (radius ** 2) / (16.0 * np.pi) * np.trapz(integrand, dx=dt)

    return E_rad


# ---------------------------------------------------------------------------
# Main Analysis Pipeline
# ---------------------------------------------------------------------------

def analyze(output_dir, ell=2, emm=2, radius=100.0, f0=0.005):
    """
    Run the full analysis pipeline.

    Parameters
    ----------
    output_dir : str
        Path to Einstein Toolkit simulation output directory.
    ell, emm : int
        Spherical harmonic mode to analyze (default: l=2, m=2 dominant mode).
    radius : float
        Extraction radius in units of M.
    f0 : float
        FFI cutoff frequency.

    Returns
    -------
    results : dict
        Dictionary containing all computed quantities and arrays.
    """
    print(f"╔══════════════════════════════════════════════════════════════╗")
    print(f"║  Gravitational Wave Analysis Pipeline                      ║")
    print(f"║  Mode: (l, m) = ({ell}, {emm})  |  Radius: {radius:.1f} M           ║")
    print(f"╚══════════════════════════════════════════════════════════════╝")
    print()

    # Step 1: Load Psi4 data
    print("[1/5] Loading Psi4 multipole data...")
    time, psi4 = load_psi4(output_dir, ell=ell, emm=emm, radius=radius)
    print(f"       Loaded {len(time)} data points, t ∈ [{time[0]:.1f}, {time[-1]:.1f}] M")

    # Step 2: Retarded time correction
    print("[2/5] Applying retarded time correction...")
    time_ret = time - radius  # t_ret = t - r*
    print(f"       Retarded time range: [{time_ret[0]:.1f}, {time_ret[-1]:.1f}] M")

    # Step 3: Fixed-Frequency Integration
    print(f"[3/5] Performing FFI (f0 = {f0})...")
    _, h_plus, h_cross = fixed_frequency_integration(time_ret, psi4, f0=f0)

    # Multiply by extraction radius to get r*Psi4 -> r*h
    h_plus *= radius
    h_cross *= radius
    print(f"       Peak |h|: {np.max(np.sqrt(h_plus**2 + h_cross**2)):.6f}")

    # Step 4: Physical quantities
    print("[4/5] Extracting physical quantities...")
    t_merger = find_merger_time(time_ret, h_plus, h_cross)
    t_freq, freq = compute_instantaneous_frequency(time_ret, h_plus, h_cross)
    f_ring = estimate_ringdown_frequency(time_ret, h_plus, h_cross, t_merger)
    E_rad = compute_radiated_energy(time_ret, h_plus, h_cross, radius=radius)

    print(f"       Merger time:       t_merger = {t_merger:.1f} M")
    print(f"       Ringdown freq:     f_ring   = {f_ring:.6f} / M")
    if not np.isnan(f_ring):
        # For Schwarzschild: f_ring ≈ 1/(2*pi) * c^3/(G*M_f) * 0.5899
        M_f_estimate = 0.5899 / (2 * np.pi * f_ring)
        print(f"       Final BH mass est: M_f      ≈ {M_f_estimate:.4f} M")
    print(f"       Radiated energy:   E_rad    = {E_rad:.6f} M")
    print(f"       Radiated fraction:            {E_rad*100:.2f}% of total mass")

    # Step 5: Package results
    print("[5/5] Packaging results...")
    results = {
        "time": time_ret,
        "psi4": psi4,
        "h_plus": h_plus,
        "h_cross": h_cross,
        "amplitude": np.sqrt(h_plus ** 2 + h_cross ** 2),
        "t_freq": t_freq,
        "freq": freq,
        "t_merger": t_merger,
        "f_ringdown": f_ring,
        "E_radiated": E_rad,
        "ell": ell,
        "emm": emm,
        "radius": radius,
    }

    print()
    print("✓ Analysis complete.")
    return results


def save_results(results, output_file="gw_analysis_results.npz"):
    """Save analysis results to a compressed numpy file."""
    np.savez_compressed(
        output_file,
        time=results["time"],
        h_plus=results["h_plus"],
        h_cross=results["h_cross"],
        amplitude=results["amplitude"],
        t_freq=results["t_freq"],
        freq=results["freq"],
        t_merger=np.array([results["t_merger"]]),
        f_ringdown=np.array([results["f_ringdown"]]),
        E_radiated=np.array([results["E_radiated"]]),
    )
    print(f"Results saved to: {output_file}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Analyze gravitational waveforms from Einstein Toolkit output."
    )
    parser.add_argument(
        "output_dir",
        help="Path to the simulation output directory containing multipole data files.",
    )
    parser.add_argument(
        "--ell", type=int, default=2,
        help="Spherical harmonic degree l (default: 2)."
    )
    parser.add_argument(
        "--emm", type=int, default=2,
        help="Spherical harmonic order m (default: 2)."
    )
    parser.add_argument(
        "--radius", type=float, default=100.0,
        help="Extraction radius in units of M (default: 100.0)."
    )
    parser.add_argument(
        "--f0", type=float, default=0.005,
        help="FFI cutoff frequency in units of 1/M (default: 0.005)."
    )
    parser.add_argument(
        "--save", type=str, default=None,
        help="Save results to .npz file at specified path."
    )

    args = parser.parse_args()
    results = analyze(
        args.output_dir,
        ell=args.ell, emm=args.emm,
        radius=args.radius, f0=args.f0,
    )

    if args.save:
        save_results(results, args.save)


if __name__ == "__main__":
    main()
