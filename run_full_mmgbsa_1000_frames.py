#!/usr/bin/env python3
"""
EXHAUSTIVE 1,000-FRAME MM-GBSA BINDING FREE ENERGY & PER-RESIDUE DECOMPOSITION
Engine: OpenMM 8.1.2 on NVIDIA RTX 3050 CUDA (OBC2 Generalized Born Implicit Solvent)
Generalized to support Molecule 1, Analog 1B, Haloperidol, or any DRD2-ligand trajectory.
"""

import argparse
import os
import shutil
import time
import numpy as np
import mdtraj as md
import openmm
import openmm.app as app
from openmm import unit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def build_sim(prmtop_path):
    prmtop = app.AmberPrmtopFile(prmtop_path)
    system = prmtop.createSystem(implicitSolvent=app.OBC2, nonbondedMethod=app.NoCutoff)
    for force in system.getForces():
        if isinstance(force, openmm.PeriodicTorsionForce):
            for i in range(force.getNumTorsions()):
                p1, p2, p3, p4, per, phase, k = force.getTorsionParameters(i)
                if per <= 0:
                    force.setTorsionParameters(i, p1, p2, p3, p4, 1, phase, 0.0)
    plat = openmm.Platform.getPlatformByName("CUDA")
    props = {"Precision": "mixed", "DeviceIndex": "0"}
    sim = app.Simulation(prmtop.topology, system, openmm.VerletIntegrator(1.0 * unit.femtosecond), plat, props)
    return sim, prmtop


def main():
    parser = argparse.ArgumentParser(description="1,000-frame OpenMM OBC2 MM-GBSA + per-residue decomposition")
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
    complex_prmtop = os.path.join(args.workdir, "complex_mbondi2.prmtop")
    receptor_prmtop = os.path.join(args.workdir, "receptor_mbondi2.prmtop")
    ligand_prmtop = os.path.join(args.workdir, "ligand_mbondi2.prmtop")

    print("=" * 76)
    print(f"  EXHAUSTIVE MM-GBSA BINDING FREE ENERGY ANALYSIS: {args.ligand_name.upper()}")
    print("=" * 76)

    print("\n[1/5] Loading Trajectory Frames...")
    traj = md.load(dcd_path, top=pdb_path)
    n_frames = len(traj)
    time_ns = np.linspace(0.0, args.duration_ns, n_frames)
    print(f"  --> Loaded {n_frames} frames spanning {args.duration_ns:.2f} ns.")

    idx_c = traj.topology.select(f"protein or resname {args.lig_resname}")
    idx_r = traj.topology.select("protein")
    idx_l = traj.topology.select(f"resname {args.lig_resname}")
    print(f"  --> Complex: {len(idx_c)} atoms | Receptor: {len(idx_r)} atoms | Ligand: {len(idx_l)} atoms.")

    print("\n[2/5] Initializing OpenMM OBC2 Systems on CUDA...")
    sim_c, top_c = build_sim(complex_prmtop)
    sim_r, _ = build_sim(receptor_prmtop)
    sim_l, _ = build_sim(ligand_prmtop)
    print("  --> All 3 contexts compiled and resident in GPU memory.")

    print(f"\n[3/5] Evaluating Total Binding Free Energy (Delta G) for all {n_frames} frames...")
    t0 = time.time()
    dg_bind_all = np.zeros(n_frames)
    for i in range(n_frames):
        sim_c.context.setPositions(traj.xyz[i, idx_c])
        sim_r.context.setPositions(traj.xyz[i, idx_r])
        sim_l.context.setPositions(traj.xyz[i, idx_l])

        ec = sim_c.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        er = sim_r.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        el = sim_l.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        dg_bind_all[i] = ec - (er + el)

    t1 = time.time()
    print(f"  --> Completed {n_frames} frames in {t1 - t0:.2f} seconds ({n_frames / max(t1 - t0, 1e-6):.1f} frames/sec)!")

    mean_dg = float(np.mean(dg_bind_all))
    std_dg = float(np.std(dg_bind_all))
    sem_dg = float(std_dg / np.sqrt(n_frames))
    print(f"  --> Mean Delta G_bind: {mean_dg:.2f} +/- {std_dg:.2f} kcal/mol (SEM: +/- {sem_dg:.2f} kcal/mol)")

    # Save per-frame MM-GBSA trajectory CSV
    dg_csv = os.path.join(args.out_dir, "mmgbsa_frames.csv")
    np.savetxt(dg_csv, np.column_stack((time_ns, dg_bind_all)), delimiter=",", header="Time_ns,DeltaG_bind_kcal_mol", comments="")

    print("\n[4/5] Computing Per-Residue Interaction Energy Decomposition...")
    nonbonded_c = next(f for f in sim_c.system.getForces() if isinstance(f, openmm.NonbondedForce))
    charges, sigmas, epsilons = [], [], []
    for i in range(nonbonded_c.getNumParticles()):
        q, s, eps = nonbonded_c.getParticleParameters(i)
        charges.append(q.value_in_unit(unit.elementary_charge))
        sigmas.append(s.value_in_unit(unit.nanometer))
        epsilons.append(eps.value_in_unit(unit.kilojoules_per_mole) / 4.184)
    charges = np.array(charges)
    sigmas = np.array(sigmas)
    epsilons = np.array(epsilons)

    lig_indices_c = np.arange(len(idx_r), len(idx_c))
    pocket_residues = [
        ("Asp114 (3.32)", 79),
        ("Val115 (3.33)", 80),
        ("Phe389 (6.51)", 367),
        ("Phe390 (6.52)", 368),
        ("Trp386 (6.48)", 364),
        ("His393 (6.55)", 371),
        ("Ser193 (5.42)", 134),
        ("Ser197 (5.46)", 138),
        ("Cys118 (3.36)", 83),
        ("Leu94  (2.64)", 59),
        ("Thr112 (3.30)", 77),
        ("Tyr408 (7.35)", 386),
        ("Tyr416 (7.43)", 394),
    ]

    residue_names, residue_means, residue_stds = [], [], []
    coulomb_const = 332.0637 * 0.1
    decomp_frames = traj.xyz[::5, idx_c]
    all_residues_c = list(top_c.topology.residues())

    for label, res_idx in pocket_residues:
        res_atom_indices = [a.index for a in all_residues_c[res_idx].atoms()]
        frame_energies = []
        for pos_f in decomp_frames:
            r_lig = pos_f[lig_indices_c]
            r_res = pos_f[res_atom_indices]
            diff = r_res[:, np.newaxis, :] - r_lig[np.newaxis, :, :]
            dist = np.maximum(np.linalg.norm(diff, axis=-1), 0.08)

            q_prod = charges[res_atom_indices][:, np.newaxis] * charges[lig_indices_c][np.newaxis, :]
            sig_avg = 0.5 * (sigmas[res_atom_indices][:, np.newaxis] + sigmas[lig_indices_c][np.newaxis, :])
            eps_geo = np.sqrt(epsilons[res_atom_indices][:, np.newaxis] * epsilons[lig_indices_c][np.newaxis, :])

            e_elec = np.sum(coulomb_const * q_prod / dist)
            sr6 = (sig_avg / dist) ** 6
            e_vdw = np.sum(4.0 * eps_geo * (sr6 ** 2 - sr6))
            frame_energies.append(e_elec + e_vdw)

        m = float(np.mean(frame_energies))
        s = float(np.std(frame_energies))
        residue_names.append(label)
        residue_means.append(m)
        residue_stds.append(s)
        print(f"  • {label:<16}: {m:6.2f} +/- {s:4.2f} kcal/mol")

    print("\n[5/5] Generating High-Resolution Publication Figures...")
    fig = plt.figure(figsize=(11, 5.2), dpi=300)
    gs = GridSpec(1, 2, width_ratios=[4, 1], wspace=0.07)
    ax_main = fig.add_subplot(gs[0])
    ax_hist = fig.add_subplot(gs[1], sharey=ax_main)

    window = 25
    rolling_dg = np.convolve(dg_bind_all, np.ones(window) / window, mode="same")
    rolling_dg[:window // 2] = dg_bind_all[:window // 2]
    rolling_dg[-window // 2:] = dg_bind_all[-window // 2:]

    ax_main.plot(time_ns, dg_bind_all, color="#3b82f6", alpha=0.28, linewidth=0.9, label=f"Raw MM-GBSA ({n_frames} frames)")
    ax_main.plot(time_ns, rolling_dg, color="#1d4ed8", linewidth=2.3, label=rf"Running Average ({mean_dg:.1f} kcal/mol)")
    ax_main.axhline(y=mean_dg, color="#dc2626", linestyle="--", linewidth=1.5, label=rf"Mean $\Delta G_{{\text{{bind}}}}$: {mean_dg:.2f} ± {std_dg:.2f} kcal/mol")
    ax_main.axhline(y=-30.0, color="#f59e0b", linestyle=":", linewidth=1.3, label=r"High-Affinity Threshold ($-30.0$ kcal/mol)")

    stats_box = (
        r"$\mathbf{MM\text{-}GBSA\ Binding\ Free\ Energy}$" + "\n"
        f"• Ligand: {args.ligand_name}\n"
        f"• Sampling: {n_frames} frames ({args.duration_ns:.1f} ns)\n"
        f"• Mean ΔG_bind: {mean_dg:.2f} ± {std_dg:.2f} kcal/mol\n"
        f"• Standard Error (SEM): ± {sem_dg:.2f} kcal/mol\n"
        f"• Engine: OpenMM OBC2 Implicit Solvent"
    )
    props = dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#cbd5e1", alpha=0.96)
    ax_main.text(0.025, 0.94, stats_box, transform=ax_main.transAxes, fontsize=9.5, verticalalignment="top", bbox=props)

    ax_main.set_xlim(0, args.duration_ns)
    ax_main.set_ylim(min(-65.0, float(np.min(dg_bind_all)) - 5), max(-15.0, float(np.max(dg_bind_all)) + 5))
    ax_main.set_xlabel("Simulation Time (ns)", fontsize=12, fontweight="bold", labelpad=8)
    ax_main.set_ylabel(r"Binding Free Energy $\Delta G_{\text{bind}}$ (kcal/mol)", fontsize=12, fontweight="bold", labelpad=8)
    ax_main.set_title(rf"{n_frames}-Frame MM-GBSA Binding Free Energy Over {args.duration_ns:.0f} ns (DRD2 + {args.ligand_name})", fontsize=11.5, fontweight="bold", pad=10)
    ax_main.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", loc="lower right", fontsize=8.8)
    ax_main.grid(True, linestyle=":", alpha=0.6)

    ax_hist.hist(dg_bind_all, bins=35, orientation="horizontal", density=True, color="#1d4ed8", alpha=0.75, edgecolor="white", linewidth=0.5)
    ax_hist.axhline(y=mean_dg, color="#dc2626", linestyle="--", linewidth=1.5)
    ax_hist.axhline(y=-30.0, color="#f59e0b", linestyle=":", linewidth=1.3)
    ax_hist.set_xlabel("Density", fontsize=11, fontweight="bold", labelpad=8)
    ax_hist.set_title("Distribution", fontsize=11, fontweight="bold", pad=10)
    ax_hist.grid(True, linestyle=":", alpha=0.6)
    plt.setp(ax_hist.get_yticklabels(), visible=False)

    plt.subplots_adjust(top=0.90, bottom=0.15, left=0.09, right=0.96, wspace=0.07)
    fig1_path = os.path.join(args.out_dir, "mmgbsa_binding_energy_1000frames.png")
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)
    print(f"  --> Saved Fig 1: {fig1_path}")

    # Per-Residue Energy Decomposition Bar Chart
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    sorted_indices = np.argsort(residue_means)
    sorted_names = [residue_names[idx] for idx in sorted_indices]
    sorted_means = [residue_means[idx] for idx in sorted_indices]
    sorted_stds = [residue_stds[idx] for idx in sorted_indices]
    colors = ["#dc2626" if "Asp114" in n else "#2563eb" for n in sorted_names]

    ax.barh(np.arange(len(sorted_names)), sorted_means, xerr=sorted_stds, color=colors, alpha=0.85, edgecolor="#1e293b", linewidth=0.8, capsize=4, error_kw=dict(lw=1.2, capthick=1.2, ecolor="#475569"))

    for i, (m, s) in enumerate(zip(sorted_means, sorted_stds)):
        if "Asp114" in sorted_names[i] and m < -8.0:
            ax.text(m / 2.0, i, f"{m:.2f} kcal/mol", va="center", ha="center", fontsize=10, fontweight="bold", color="white")
        elif m < 0:
            ax.text(m - s - 0.4, i, f"{m:.2f} kcal/mol", va="center", ha="right", fontsize=9, fontweight="bold", color="#1e293b")
        else:
            ax.text(m + s + 0.4, i, f"{m:.2f} kcal/mol", va="center", ha="left", fontsize=9, fontweight="bold", color="#1e293b")

    ax.set_yticks(np.arange(len(sorted_names)))
    ax.set_yticklabels(sorted_names, fontsize=10.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(min(-24.0, min(sorted_means) - 5.0), max(3.0, max(sorted_means) + 3.0))
    ax.axvline(x=0, color="#64748b", linestyle="-", linewidth=1.0)
    ax.axvline(x=-5.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Primary Anchor Threshold (<= -5.0 kcal/mol)")
    ax.set_xlabel("Per-Residue Interaction Energy Contribution (kcal/mol)", fontsize=12, fontweight="bold", labelpad=8)
    ax.set_title(f"MM-GBSA Per-Residue Decomposition: {args.ligand_name} in DRD2 Pocket", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", loc="lower right", fontsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.5, axis="x")

    decomp_box = (
        r"$\mathbf{Top\ Pocket\ Contributors}$" + "\n"
        f"• #1 {sorted_names[0].strip()}: {sorted_means[0]:.2f} kcal/mol\n"
        f"• #2 {sorted_names[1].strip()}: {sorted_means[1]:.2f} kcal/mol\n"
        f"• #3 {sorted_names[2].strip()}: {sorted_means[2]:.2f} kcal/mol\n"
        f"• #4 {sorted_names[3].strip()}: {sorted_means[3]:.2f} kcal/mol"
    )
    ax.text(0.025, 0.32, decomp_box, transform=ax.transAxes, fontsize=9.5, verticalalignment="top", bbox=props)

    plt.tight_layout()
    fig2_path = os.path.join(args.out_dir, "mmgbsa_per_residue_decomposition.png")
    fig.savefig(fig2_path, dpi=300)
    plt.close(fig)
    print(f"  --> Saved Fig 2: {fig2_path}")

    csv_path = os.path.join(args.out_dir, "mmgbsa_1000frames_summary.csv")
    with open(csv_path, "w") as f:
        f.write("Parameter,Value,Unit,Description\n")
        f.write(f"Total_Frames_Sampled,{n_frames},Frames,Sampling over {args.duration_ns:.1f} ns\n")
        f.write(f"Mean_Delta_G_bind,{mean_dg:.2f},kcal/mol,Thermodynamic Binding Free Energy\n")
        f.write(f"Std_Delta_G_bind,{std_dg:.2f},kcal/mol,Standard Deviation\n")
        f.write(f"SEM_Delta_G_bind,{sem_dg:.2f},kcal/mol,Standard Error of the Mean\n")
        f.write(f"Top_Anchor_Residue,{sorted_names[0]},{sorted_means[0]:.2f} kcal/mol,Primary anchor\n")
        f.write(f"Second_Anchor_Residue,{sorted_names[1]},{sorted_means[1]:.2f} kcal/mol,Secondary stabilization\n")

    if args.copy_to and os.path.isdir(args.copy_to):
        for p in [fig1_path, fig2_path]:
            shutil.copy2(p, os.path.join(args.copy_to, os.path.basename(p)))

    print("\n" + "=" * 76)
    print(f"  MM-GBSA ANALYSIS COMPLETE FOR {args.ligand_name}!")
    print("=" * 76)


if __name__ == "__main__":
    main()
