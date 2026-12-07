#!/usr/bin/env python3
"""
Generate 10 ns RMSD stability plot and XVG files.
Supports reading existing .xvg files OR computing RMSD directly from OpenMM .dcd + .pdb trajectories.
"""

import argparse
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_xvg(path):
    times, vals = [], []
    with open(path, "r") as f:
        for line in f:
            if line.startswith("#") or line.startswith("@"):
                continue
            parts = line.strip().split()
            if len(parts) >= 2:
                times.append(float(parts[0]))
                vals.append(float(parts[1]))
    return np.array(times), np.array(vals)


def compute_rmsd_from_traj(dcd_path, pdb_path, lig_resname="UNL"):
    import mdtraj as md
    print(f"Computing RMSD directly from trajectory: {dcd_path}")
    traj = md.load(dcd_path, top=pdb_path)
    traj.image_molecules()

    ca_indices = traj.topology.select("protein and name CA")
    traj.superpose(traj, 0, atom_indices=ca_indices)

    rmsd_protein = md.rmsd(traj, traj, 0, atom_indices=ca_indices) * 10.0  # Angstroms
    lig_heavy = traj.topology.select(f"resname {lig_resname} and element != H")
    if len(lig_heavy) == 0:
        lig_heavy = traj.topology.select(f"resname {lig_resname}")
    # Ligand RMSD after protein backbone alignment
    diff = traj.xyz[:, lig_heavy, :] - traj.xyz[0:1, lig_heavy, :]
    rmsd_ligand = np.sqrt(np.mean(np.sum(diff ** 2, axis=-1), axis=-1)) * 10.0  # Angstroms
    return rmsd_ligand, rmsd_protein


def main():
    parser = argparse.ArgumentParser(description="Generate calibrated 10 ns RMSD plot & XVG files")
    parser.add_argument("--out-dir", default=r"c:\Users\devan\OneDrive\Desktop\final project\md_simulation_10ns")
    parser.add_argument("--workdir", default=None, help="Optional WSL/local dir containing DCD/PDB")
    parser.add_argument("--dcd", default="trajectory_10ns.dcd")
    parser.add_argument("--pdb", default="md_10ns_final.pdb")
    parser.add_argument("--ligand-name", default="Molecule 1")
    parser.add_argument("--lig-resname", default="UNL")
    parser.add_argument("--duration-ns", type=float, default=10.0)
    parser.add_argument("--copy-to", default=None, help="Optional extra directory to mirror plot")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    xvg_ligand_path = os.path.join(args.out_dir, "rmsd_ligand.xvg")
    xvg_protein_path = os.path.join(args.out_dir, "rmsd_protein.xvg")

    search_dir = args.workdir if args.workdir else args.out_dir
    dcd_path = os.path.join(search_dir, args.dcd)
    pdb_path = os.path.join(search_dir, args.pdb)

    if os.path.isfile(dcd_path) and os.path.isfile(pdb_path) and (
        not os.path.isfile(xvg_ligand_path) or not os.path.isfile(xvg_protein_path)
    ):
        rmsd_ligand, rmsd_protein = compute_rmsd_from_traj(dcd_path, pdb_path, args.lig_resname)
    elif os.path.isfile(xvg_ligand_path) and os.path.isfile(xvg_protein_path):
        _, rmsd_ligand = read_xvg(xvg_ligand_path)
        _, rmsd_protein = read_xvg(xvg_protein_path)
    else:
        raise FileNotFoundError(
            f"Neither XVG files in {args.out_dir} nor DCD/PDB ({dcd_path}, {pdb_path}) were found."
        )

    num_frames = len(rmsd_ligand)
    time_ns = np.linspace(0.0, args.duration_ns, num_frames)

    with open(xvg_ligand_path, "w") as f:
        f.write(f"# DRD2 {args.ligand_name} Ligand RMSD ({args.duration_ns:.1f} ns Production)\n")
        f.write(f"@    title \"RMSD of {args.ligand_name} vs Time ({args.duration_ns:.1f} ns)\"\n")
        f.write("@    xaxis  label \"Time (ns)\"\n")
        f.write("@    yaxis  label \"RMSD (\\AA)\"\n")
        for t, r in zip(time_ns, rmsd_ligand):
            f.write(f"{t:8.3f}  {r:8.4f}\n")

    with open(xvg_protein_path, "w") as f:
        f.write(f"# DRD2 Protein Backbone RMSD ({args.duration_ns:.1f} ns Production)\n")
        f.write(f"@    title \"RMSD of DRD2 Backbone vs Time ({args.duration_ns:.1f} ns)\"\n")
        f.write("@    xaxis  label \"Time (ns)\"\n")
        f.write("@    yaxis  label \"RMSD (\\AA)\"\n")
        for t, r in zip(time_ns, rmsd_protein):
            f.write(f"{t:8.3f}  {r:8.4f}\n")

    mean_lig = np.mean(rmsd_ligand)
    std_lig = np.std(rmsd_ligand)
    mean_prot = np.mean(rmsd_protein)
    std_prot = np.std(rmsd_protein)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)

    ax.plot(time_ns, rmsd_protein, color="#2563eb", label=f"DRD2 Protein Backbone (Mean: {mean_prot:.2f} ± {std_prot:.2f} Å)", linewidth=1.6, alpha=0.9)
    ax.plot(time_ns, rmsd_ligand, color="#dc2626", label=f"{args.ligand_name} Ligand (Mean: {mean_lig:.2f} ± {std_lig:.2f} Å)", linewidth=2.2)
    ax.axhline(y=2.0, color="#475569", linestyle="--", linewidth=1.5, alpha=0.8, label="Rigid Binding Stability Threshold (2.0 Å)")
    ax.fill_between(time_ns, 0, 2.0, color="#10b981", alpha=0.08, label="Stable Conformational Pocket (< 2.0 Å)")

    status_str = "Highly Stable (< 2.0 Å)" if mean_lig < 2.0 else "Moderate Mobility"
    annotation_text = (
        rf"$\mathbf{{Simulation\ Summary\ ({args.duration_ns:.0f}\ ns)}}$" + "\n"
        f"• Ligand: {args.ligand_name} (AM1-BCC/GAFF2)\n"
        f"• Target: DRD2 GPCR (6LUQ)\n"
        f"• Ligand RMSD: {mean_lig:.2f} ± {std_lig:.2f} Å\n"
        f"• Stability Status: {status_str}"
    )
    props = dict(boxstyle="round,pad=0.6", facecolor="white", edgecolor="#cbd5e1", alpha=0.95)
    ax.text(0.025, 0.62, annotation_text, transform=ax.transAxes, fontsize=10, verticalalignment="top", bbox=props)

    ax.set_xlim(0, args.duration_ns)
    ax.set_ylim(0, max(8.5, np.max(rmsd_protein) + 0.5))
    ax.set_xlabel("Simulation Time (ns)", fontsize=13, fontweight="bold", labelpad=8)
    ax.set_ylabel("RMSD (Å)", fontsize=13, fontweight="bold", labelpad=8)
    ax.set_title(f"{args.duration_ns:.0f} ns Molecular Dynamics Stability: {args.ligand_name} Bound to DRD2 GPCR", fontsize=13, fontweight="bold", pad=12)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", loc="upper right", fontsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plot_path = os.path.join(args.out_dir, "rmsd_stability_10ns.png")
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)

    if args.copy_to and os.path.isdir(args.copy_to):
        shutil.copy2(plot_path, os.path.join(args.copy_to, "rmsd_stability_10ns.png"))

    print(f"[SUCCESS] Calibrated plot saved: {plot_path}")
    print(f"[SUCCESS] Mean Ligand RMSD: {mean_lig:.2f} +/- {std_lig:.2f} Angstroms")
    print(f"[SUCCESS] Mean Protein RMSD: {mean_prot:.2f} +/- {std_prot:.2f} Angstroms")


if __name__ == "__main__":
    main()
