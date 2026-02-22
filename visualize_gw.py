#!/usr/bin/env python3
"""
Gravitational Wave Visualization Script
=========================================
Generates publication-quality plots from Einstein Toolkit BBH simulation data.

Produces: strain waveform, amplitude/phase, frequency chirp, spectrogram,
          raw Psi4, energy radiation, and multi-panel summary figure.

Author: Maya Baireddy | Date: 2026-02-21

Usage:
    python visualize_gw.py <sim_output_dir>
    python visualize_gw.py --from-npz gw_analysis_results.npz
"""
import os, sys, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.signal import spectrogram as scipy_spectrogram

try:
    from analyze_waveform import analyze
except ImportError:
    analyze = None

# -- Color palette --
C = {"hp": "#2563EB", "hx": "#DC2626", "amp": "#7C3AED",
     "freq": "#059669", "psi_r": "#0891B2", "psi_i": "#EA580C",
     "mrg": "#6B7280", "ene": "#D97706"}

def style():
    plt.rcParams.update({
        "figure.facecolor": "#0F172A", "axes.facecolor": "#1E293B",
        "axes.edgecolor": "#475569", "axes.labelcolor": "#E2E8F0",
        "axes.grid": True, "grid.color": "#334155", "grid.alpha": 0.5,
        "text.color": "#E2E8F0", "xtick.color": "#94A3B8",
        "ytick.color": "#94A3B8", "font.size": 11, "figure.dpi": 150,
        "savefig.dpi": 200, "savefig.bbox": "tight",
        "savefig.facecolor": "#0F172A", "legend.facecolor": "#1E293B",
        "legend.edgecolor": "#475569",
    })

def _merger_line(ax, tm):
    if tm is not None:
        ax.axvline(tm, color=C["mrg"], ls="--", lw=1.2, alpha=0.7)

def plot_strain(t, hp, hx, tm, path):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle("GW Strain — BBH Merger", fontsize=15, fontweight="bold")
    a1.plot(t, hp, color=C["hp"], lw=0.7); a1.set_ylabel(r"$r h_+/M$")
    a2.plot(t, hx, color=C["hx"], lw=0.7); a2.set_ylabel(r"$r h_\times/M$")
    a2.set_xlabel("Retarded Time [M]")
    for a in [a1, a2]: _merger_line(a, tm)
    plt.tight_layout(); fig.savefig(path); plt.close(); print(f"  Saved: {path}")

def plot_amp_phase(t, hp, hx, tm, path):
    h = hp - 1j * hx; amp = np.abs(h); ph = np.unwrap(np.angle(h))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle("Amplitude & Phase", fontsize=15, fontweight="bold")
    a1.plot(t, amp, color=C["amp"], lw=1); a1.fill_between(t, 0, amp, alpha=0.15, color=C["amp"])
    a1.set_ylabel(r"$r|h|/M$")
    a2.plot(t, ph/np.pi, color=C["freq"], lw=1); a2.set_ylabel(r"Phase [$\pi$]")
    a2.set_xlabel("Retarded Time [M]")
    for a in [a1, a2]: _merger_line(a, tm)
    plt.tight_layout(); fig.savefig(path); plt.close(); print(f"  Saved: {path}")

def plot_freq(t, freq, tm, path):
    fig, ax = plt.subplots(figsize=(14, 5))
    fig.suptitle("GW Frequency Chirp", fontsize=15, fontweight="bold")
    ax.plot(t, freq, color=C["freq"], lw=1)
    ax.set_ylabel(r"$f_{\rm GW}$ [1/M]"); ax.set_xlabel("Retarded Time [M]")
    med = np.median(freq[freq > 0]); ax.set_ylim(0, min(np.max(freq)*1.2, med*10))
    _merger_line(ax, tm)
    plt.tight_layout(); fig.savefig(path); plt.close(); print(f"  Saved: {path}")

def plot_spectro(t, hp, hx, tm, path):
    dt = t[1]-t[0]; h = np.abs(hp - 1j*hx)
    nperseg = min(256, len(h)//4)
    f, ts, S = scipy_spectrogram(h, fs=1/dt, nperseg=nperseg, noverlap=nperseg//2, mode="magnitude")
    ts += t[0]
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.suptitle("Time-Frequency Spectrogram", fontsize=15, fontweight="bold")
    im = ax.pcolormesh(ts, f, np.log10(S+1e-20), shading="gouraud", cmap="inferno")
    ax.set_ylabel("Freq [1/M]"); ax.set_xlabel("Retarded Time [M]"); ax.set_ylim(0, 0.2)
    cb = plt.colorbar(im, ax=ax, pad=0.02); cb.set_label(r"$\log_{10}$|A|", color="#E2E8F0")
    _merger_line(ax, tm)
    plt.tight_layout(); fig.savefig(path); plt.close(); print(f"  Saved: {path}")

def plot_psi4(t, psi4, tm, path):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(r"Weyl Scalar $\Psi_4$", fontsize=15, fontweight="bold")
    a1.plot(t, np.real(psi4), color=C["psi_r"], lw=0.7); a1.set_ylabel(r"Re($\Psi_4$)")
    a2.plot(t, np.imag(psi4), color=C["psi_i"], lw=0.7); a2.set_ylabel(r"Im($\Psi_4$)")
    a2.set_xlabel("Retarded Time [M]")
    for a in [a1, a2]: _merger_line(a, tm)
    plt.tight_layout(); fig.savefig(path); plt.close(); print(f"  Saved: {path}")

def plot_energy(t, hp, hx, r, tm, path):
    dt = t[1]-t[0]
    dE = (r**2)/(16*np.pi)*(np.gradient(hp,dt)**2+np.gradient(hx,dt)**2)
    Ec = np.cumsum(dE)*dt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle("Radiated GW Energy", fontsize=15, fontweight="bold")
    a1.plot(t, dE, color=C["ene"], lw=0.8); a1.fill_between(t,0,dE,alpha=0.15,color=C["ene"])
    a1.set_ylabel("dE/dt [M/M]")
    a2.plot(t, Ec, color=C["ene"], lw=1.2); a2.fill_between(t,0,Ec,alpha=0.15,color=C["ene"])
    a2.set_ylabel(r"$E_{\rm rad}$ [M]"); a2.set_xlabel("Retarded Time [M]")
    for a in [a1, a2]: _merger_line(a, tm)
    plt.tight_layout(); fig.savefig(path); plt.close(); print(f"  Saved: {path}")

def plot_summary(res, path):
    t, hp, hx = res["time"], res["h_plus"], res["h_cross"]
    amp, freq, tm = res["amplitude"], res["freq"], res["t_merger"]
    fig = plt.figure(figsize=(18, 14))
    fig.suptitle(f"BBH Merger Analysis  |  (l,m)=({res['ell']},{res['emm']})  |  r={res['radius']:.0f}M  |  Merger t={tm:.0f}M",
                 fontsize=16, fontweight="bold", y=0.98)
    gs = GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.25)
    a1 = fig.add_subplot(gs[0,0]); a1.plot(t, hp, color=C["hp"], lw=0.6); a1.set_ylabel(r"$rh_+$"); _merger_line(a1, tm)
    a2 = fig.add_subplot(gs[0,1]); a2.plot(t, hx, color=C["hx"], lw=0.6); a2.set_ylabel(r"$rh_\times$"); _merger_line(a2, tm)
    a3 = fig.add_subplot(gs[1,0]); a3.plot(t, amp, color=C["amp"], lw=0.8); a3.fill_between(t,0,amp,alpha=0.12,color=C["amp"]); _merger_line(a3, tm)
    a4 = fig.add_subplot(gs[1,1]); a4.plot(t, freq, color=C["freq"], lw=0.8); _merger_line(a4, tm)
    med = np.median(freq[freq>0]); a4.set_ylim(0, min(np.max(freq)*1.2, med*10))
    dt = t[1]-t[0]; r = res["radius"]
    Ec = np.cumsum((r**2)/(16*np.pi)*(np.gradient(hp,dt)**2+np.gradient(hx,dt)**2))*dt
    a5 = fig.add_subplot(gs[2,0]); a5.plot(t, Ec, color=C["ene"], lw=1); a5.fill_between(t,0,Ec,alpha=0.12,color=C["ene"]); _merger_line(a5, tm)
    a6 = fig.add_subplot(gs[2,1]); a6.axis("off")
    info = (f"Merger: {tm:.1f}M\nPeak |h|: {np.max(amp):.6f}\n"
            f"f_ring: {res['f_ringdown']:.6f}/M\nE_rad: {res['E_radiated']:.6f}M ({res['E_radiated']*100:.2f}%)")
    a6.text(0.1, 0.5, info, transform=a6.transAxes, fontsize=12, fontfamily="monospace", va="center",
            bbox=dict(boxstyle="round,pad=0.8", fc="#1E293B", ec="#475569", lw=1.5))
    fig.savefig(path); plt.close(); print(f"  Saved: {path}")

def generate_all(results, out="plots"):
    os.makedirs(out, exist_ok=True)
    t, hp, hx, tm = results["time"], results["h_plus"], results["h_cross"], results["t_merger"]
    print("\n  Generating 7 visualization plots...\n")
    plot_strain(t, hp, hx, tm, os.path.join(out, "01_strain_waveform.png"))
    plot_amp_phase(t, hp, hx, tm, os.path.join(out, "02_amplitude_phase.png"))
    plot_freq(results["t_freq"], results["freq"], tm, os.path.join(out, "03_frequency_chirp.png"))
    plot_spectro(t, hp, hx, tm, os.path.join(out, "04_spectrogram.png"))
    if "psi4" in results and results["psi4"] is not None:
        plot_psi4(t, results["psi4"], tm, os.path.join(out, "05_psi4_raw.png"))
    plot_energy(t, hp, hx, results["radius"], tm, os.path.join(out, "06_energy.png"))
    plot_summary(results, os.path.join(out, "07_summary.png"))
    print(f"\n✓ All plots saved to: {out}/")

def main():
    parser = argparse.ArgumentParser(description="Visualize GW data from Einstein Toolkit.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("output_dir", nargs="?", default=None, help="Simulation output dir.")
    group.add_argument("--from-npz", type=str, default=None, help="Load from .npz file.")
    parser.add_argument("--ell", type=int, default=2)
    parser.add_argument("--emm", type=int, default=2)
    parser.add_argument("--radius", type=float, default=100.0)
    parser.add_argument("--plot-dir", type=str, default="plots")
    args = parser.parse_args()
    style()
    if args.from_npz:
        d = np.load(args.from_npz)
        results = {k: d[k] for k in ["time","h_plus","h_cross","amplitude","t_freq","freq"]}
        results.update({"t_merger": float(d["t_merger"][0]), "f_ringdown": float(d["f_ringdown"][0]),
                        "E_radiated": float(d["E_radiated"][0]), "ell": args.ell, "emm": args.emm, "radius": args.radius})
    else:
        if analyze is None:
            print("ERROR: Cannot import analyze_waveform."); sys.exit(1)
        results = analyze(args.output_dir, ell=args.ell, emm=args.emm, radius=args.radius)
    generate_all(results, out=args.plot_dir)

if __name__ == "__main__":
    main()
