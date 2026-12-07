#!/usr/bin/env python3
"""
Enhanced Salt Bridge Persistence Figure (Time-Series + Marginal Distribution)
Supports any DRD2-ligand trajectory via CLI arguments.
"""

import argparse
import os
import shutil
import numpy as np
import mdtraj as md
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from analyze_trajectory_interactions import find_residue_indices, select_anchor_atoms


def main():
    parser = argparse.ArgumentParser(description="Enhanced Asp114 salt-bridge time-series + distribution plot")
    parser.add_argument("--workdir", default="/home/devanandanj/drd2_md_10ns")
    parser.add_argument("--out-dir", default="/mnt/c/Users/devan/OneDrive/Desktop/final project/md_simulation_10ns")
    parser.add_argument("--dcd", default="trajectory_10ns.dcd")
    parser.add_argument("--pdb", default="md_10ns_final.pdb")
    parser.add_argument("--ligand-name", default="Molecule 1")
    parser.add_argument("--lig-resname", default="UNL")
    parser.add_argument("--duration-ns", type=float, default=10.0)
    parser.add_argument("--copy-to", default=None)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dcd_path = os.path.join(args.workdir, args.dcd)
    pdb_path = os.path.join(args.workdir, args.pdb)

    print("[1/3] Loading Trajectory...")
    traj = md.load(dcd_path, top=pdb_path)
    traj.image_molecules()
    time_ns = np.linspace(0.0, args.duration_ns, traj.n_frames)

    asp_od = find_residue_indices(traj.topology, "ASP", 79, {"OD1", "OD2"})
    if not asp_od:
        asp_od = [1289, 1290]
    _, best_n, _ = select_anchor_atoms(traj, asp_od, args.lig_resname)

    pairs = [[best_n, int(od)] for od in asp_od]
    d_min = np.min(md.compute_distances(traj, pairs) * 10.0, axis=1)

    dist_csv = os.path.join(args.out_dir, "salt_bridge_distances.csv")
    np.savetxt(dist_csv, np.column_stack((time_ns, d_min)), delimiter=",", header="Time_ns,Min_Distance_Angstroms", comments="")

    window = 5
    rolling_mean = np.convolve(d_min, np.ones(window) / window, mode="same")
    rolling_mean[:window // 2] = d_min[:window // 2]
    rolling_mean[-window // 2:] = d_min[-window // 2:]

    mean_dist = float(np.mean(d_min))
    std_dist = float(np.std(d_min))
    occupancy_3_5 = float(np.mean(d_min <= 3.5) * 100.0)
    occupancy_4_0 = float(np.mean(d_min <= 4.0) * 100.0)
    eq_mean = float(np.median(rolling_mean))

    print(f"[2/3] Mean: {mean_dist:.2f} +/- {std_dist:.2f} A, Occupancy (< 3.5 A): {occupancy_3_5:.1f}%")
    print("[3/3] Creating Publication-Quality Dual-Panel Figure...")
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    fig = plt.figure(figsize=(11, 5.2), dpi=300)
    gs = GridSpec(1, 2, width_ratios=[4, 1], wspace=0.06)
    ax_main = fig.add_subplot(gs[0])
    ax_hist = fig.add_subplot(gs[1], sharey=ax_main)

    ax_main.plot(time_ns, d_min, color="#10b981", alpha=0.30, linewidth=1.0, label="Raw Thermal Trajectory (310 K atomic jiggling)")
    ax_main.plot(time_ns, rolling_mean, color="#047857", linewidth=2.3, label=f"Running Average (Median ≈ {eq_mean:.2f} Å)")
    ax_main.axhline(y=3.5, color="#dc2626", linestyle="--", linewidth=1.6, label="Salt Bridge Cutoff (3.5 Å)")
    ax_main.axhline(y=4.0, color="#f59e0b", linestyle="-.", linewidth=1.3, label="Electrostatic Contact Cutoff (4.0 Å)")
    ax_main.fill_between(time_ns, 0, 3.5, color="#10b981", alpha=0.10, label=f"Salt Bridge Bound Region ({occupancy_3_5:.1f}% Occupancy)")

    stats_text = (
        r"$\mathbf{Asp114^{3.32}\ Ionic\ Salt\ Bridge}$" + "\n"
        f"• Ligand: {args.ligand_name}\n"
        f"• Mean Distance: {mean_dist:.2f} ± {std_dist:.2f} Å\n"
        f"• Salt Bridge Residency (< 3.5 Å): {occupancy_3_5:.1f}%\n"
        f"• Electrostatic Contact (< 4.0 Å): {occupancy_4_0:.1f}%"
    )
    props = dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#cbd5e1", alpha=0.96)
    ax_main.text(0.025, 0.94, stats_text, transform=ax_main.transAxes, fontsize=9.5, verticalalignment="top", bbox=props)

    ax_main.set_xlim(0, args.duration_ns)
    ax_main.set_ylim(1.8, max(5.8, float(np.percentile(d_min, 99)) + 0.5))
    ax_main.set_xlabel("Simulation Time (ns)", fontsize=12, fontweight="bold", labelpad=8)
    ax_main.set_ylabel("Distance (Å)", fontsize=12, fontweight="bold", labelpad=8)
    ax_main.set_title(rf"{args.duration_ns:.0f} ns Trajectory: Salt Bridge Stability to $\text{{Asp114}}^{{3.32}}$ ({args.ligand_name} + DRD2)", fontsize=12, fontweight="bold", pad=10)
    ax_main.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", loc="upper right", fontsize=8.8)
    ax_main.grid(True, linestyle=":", alpha=0.6)

    counts, bins, patches = ax_hist.hist(d_min, bins=40, orientation="horizontal", density=True, color="#047857", alpha=0.75, edgecolor="white", linewidth=0.5)
    for patch, bin_edge in zip(patches, bins[:-1]):
        if bin_edge <= 3.5:
            patch.set_facecolor("#10b981")
        elif bin_edge <= 4.0:
            patch.set_facecolor("#f59e0b")
        else:
            patch.set_facecolor("#ef4444")

    ax_hist.axhline(y=3.5, color="#dc2626", linestyle="--", linewidth=1.6)
    ax_hist.axhline(y=4.0, color="#f59e0b", linestyle="-.", linewidth=1.3)
    ax_hist.fill_between([0, max(counts) * 1.1], 0, 3.5, color="#10b981", alpha=0.10)
    ax_hist.text(
        max(counts) * 0.5, 2.7, f"{occupancy_3_5:.1f}%\nof frames\n< 3.5 Å",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#10b981", alpha=0.9)
    )
    ax_hist.set_xlabel("Density", fontsize=11, fontweight="bold", labelpad=8)
    ax_hist.set_title("Distribution", fontsize=11, fontweight="bold", pad=10)
    ax_hist.grid(True, linestyle=":", alpha=0.6)
    plt.setp(ax_hist.get_yticklabels(), visible=False)

    plt.subplots_adjust(top=0.90, bottom=0.15, left=0.08, right=0.96, wspace=0.07)
    plot_path = os.path.join(args.out_dir, "salt_bridge_persistence_10ns.png")
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)

    if args.copy_to and os.path.isdir(args.copy_to):
        shutil.copy2(plot_path, os.path.join(args.copy_to, "salt_bridge_persistence_10ns.png"))

    print(f"[SUCCESS] Saved enhanced plot: {plot_path}")


if __name__ == "__main__":
    main()
