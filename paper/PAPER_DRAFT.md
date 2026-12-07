# Reinforcement Learning-Guided De Novo Design of Dopamine D2 Receptor Ligands with Interaction-Aware Rewards, Molecular Dynamics Assessment, and Bioisosteric Optimization

**Authors:**  
**Deva Nandan J**\* (Lead Author), **Anjali S Nair**, **Devika I**  
*Department of Computer Science and Engineering, Sree Chitra Thirunal College of Engineering, Thiruvananthapuram, Kerala, India*  
*Project Guide & Mentor:* **Dr. Chitharanjan Karat**, Professor, Department of Computer Science and Engineering, SCTCE  

---

## Abstract
Developing selective dopamine D2 receptor (DRD2) antagonists is difficult because aminergic G-protein-coupled receptors (GPCRs) share highly homologous binding sites. We present a computational workflow that combines policy-gradient reinforcement learning (RL) for de novo molecule generation with molecular dynamics (MD) and medicinal-chemistry-guided optimization. The generator was trained against the cryo-EM DRD2 structure (PDB ID: 6LUQ) using an interaction-aware reward combining AutoDock Vina docking score, Quantitative Estimate of Drug-likeness (QED), Synthetic Accessibility (SA), and an interaction-fingerprint term explicitly rewarding contact with canonical anchor residue $\text{Asp}114^{3.32}$. In an ablation study, this term prevented the docking-only baseline's drift toward oversized, lipophilic molecules that lacked the Asp114 contact. 

The generative run produced approximately 25,000 valid chemical structures, from which we selected **Molecule 1** (Vina docking score: $-10.6\text{ kcal/mol}$). In a 10.0 ns explicit-solvent all-atom MD simulation without an embedding lipid bilayer, Molecule 1 remained nestled in the orthosteric pocket (ligand heavy-atom RMSD: $1.38 \pm 0.23\text{ \AA}$) and maintained the key $\text{Asp}114^{3.32}$ salt bridge ($3.01 \pm 0.35\text{ \AA}$) for $92.8\%$ of frames below a $3.5\text{ \AA}$ threshold. The global receptor backbone drifted to an RMSD of $4.95 \pm 1.46\text{ \AA}$, consistent with the expected solvent-induced relaxation of hydrophobic transmembrane helices in the absence of a lipid bilayer. Single-trajectory MM-GBSA post-processing yielded an estimated relative binding free energy of $\Delta G_{\text{bind}} = -41.6 \pm 3.1\text{ kcal/mol}$ (solute conformational entropy omitted). 

Because Molecule 1 contains a benzyl ester linkage that represents a probable metabolic liability for in vivo hydrolysis by serum carboxylesterases, we proposed a 1,2,4-oxadiazole bioisostere (**Analog 1B**), which exhibited a comparable docking score ($-10.9\text{ kcal/mol}$) and had no registered match in the NCBI PubChem database. These results are preliminary and computational only, requiring replicate multi-trajectory simulations, comparison against known ligands, selectivity profiling, and experimental testing.

**Keywords:** De Novo Drug Design, Reinforcement Learning, Dopamine D2 Receptor, Molecular Dynamics, OpenMM, MM-GBSA, Bioisosterism, 1,2,4-Oxadiazole.

---

## 1. Introduction
The human Dopamine D2 Receptor (DRD2) is a canonical Class-A rhodopsin-like G-protein-coupled receptor (GPCR) that orchestrates critical neurological pathways, including reward cognition, voluntary motor control, and neuroendocrine signaling. Dysregulation of dopaminergic neurotransmission has been implicated in chronic neuropsychiatric conditions, most notably schizophrenia, bipolar disorder, and Parkinson's disease. Classical and atypical antipsychotics such as haloperidol, risperidone, and clozapine act predominantly via competitive antagonism or partial agonism at the DRD2 orthosteric binding pocket (OBP). However, clinical efficacy is often compromised by severe extrapyramidal symptoms, tardive dyskinesia, metabolic syndrome, and hyperprolactinemia arising from inadequate subtype selectivity and cross-reactivity across homologous aminergic GPCRs, including DRD1, DRD3, 5-HT$_{2\text{A}}$, and $\alpha_1$-adrenergic receptors.

Conventional high-throughput virtual screening (HTVS) relies on brute-force evaluation of static commercial libraries ($10^6$--$10^8$ molecules), representing an infinitesimal fraction of synthetically accessible drug-like chemical space ($10^{60}$ compounds). Consequently, generative artificial intelligence has emerged as a promising paradigm, leveraging deep reinforcement learning (RL) to iteratively construct de novo molecular graphs tailored to specific biophysical targets.

Despite these advances, generative algorithms in structure-based drug design may suffer from two common failure modes:
1. **Reward Hacking and Docking Artifacts:** When trained against rigid-body or semi-flexible docking scores ($\Delta G$) alone, policy agents often exploit scoring function limitations by synthesizing excessively bulky, greasy polycyclic molecules that maximize non-specific van der Waals contacts while failing to form critical polar or electrostatic pharmacophore interactions.
2. **Medicinal Inviability:** Generative models frequently introduce metabolically labile functional groups (such as aliphatic or benzyl esters) that are prone to rapid enzymatic hydrolysis by circulating plasma carboxylesterases.

To address these challenges, we present a multi-tiered computational workflow. We couple an autoregressive generative Transformer with an interaction-aware reward shaping mechanism—termed **Interaction Fingerprint-Augmented Reward Shaping (IF-ARS)**—and an adaptive training curriculum (**IF-ARoS**). We assess our primary generative candidate (**Molecule 1**) through explicit-solvent all-atom Molecular Dynamics (MD) simulations in OpenMM 8.0 on CUDA hardware, followed by end-state MM-GBSA binding free energy estimation. Finally, we propose a rational bioisosteric replacement of Molecule 1's labile ester linkage with a 1,2,4-oxadiazole heterocycle (**Analog 1B**) and assess its chemical novelty.

---

## 2. Computational Methodology

### 2.1 Generative Policy Agent and Prior Pre-Training
The generative chemical engine is based on an autoregressive Causal Transformer (MolGPT) that generates chemical structures as Simplified Molecular Input Line Entry System (SMILES) token sequences. The model was initially pre-trained over 21,703 ChEMBL DRD2-active small molecules via teacher-forced supervised fine-tuning. The pre-trained weights were frozen as a reference prior policy $\pi_{\text{prior}}(a|s)$ to preserve chemical syntax, valency rules, and basic drug-likeness.

During de novo optimization, the generative policy $\pi_\theta(a|s)$ was optimized using Proximal Policy Optimization (PPO) under Automatic Mixed Precision (FP16 AMP) on an NVIDIA GPU. Sequence-level Kullback--Leibler (KL) divergence regularization was applied against the frozen prior to prevent catastrophic policy drift:
$$\mathcal{L}_{\text{PPO}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta)\hat{A}_t, \, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t \right) \right] - \beta_{\text{KL}} D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{prior}})$$

### 2.2 Molecular Reward Hacking in Docking-Only Optimization
In conventional molecular reinforcement learning architectures (e.g., REINVENT), the policy agent is optimized against raw docking scores ($\Delta G$). As observed in our baseline ablation rollouts, scalar docking optimization frequently triggers *hydrophobic collapse*: the policy learns to generate oversized, highly lipophilic scaffolds ($\text{MW} > 700\text{ Da}$, $\log P > 6.0$). These molecules accumulate dozens of weak van der Waals contacts that yield favorable docking scores (e.g., $-11.5\text{ kcal/mol}$), yet completely fail to engage the specific electrostatic anchor residue ($\text{Asp}114^{3.32}$) required for functional dopaminergic activity.

### 2.3 Interaction Fingerprint-Augmented Reward Shaping (IF-ARS)
To suppress reward hacking, we formulated **Interaction Fingerprint-Augmented Reward Shaping (IF-ARS)**. During each rollout batch, 3D poses generated by AutoDock Vina against the cryo-EM structure of DRD2 (PDB ID: 6LUQ, resolution $2.8\text{ \AA}$) are evaluated live by the Protein-Ligand Interaction Profiler (PLIP). PLIP detects non-covalent interactions in Cartesian space, including salt bridges ($\le 5.5\text{ \AA}$), hydrogen bonds ($\le 4.1\text{ \AA}$), and $\pi$--$\pi$ stacking.

The contact network is compared against a reference interaction fingerprint derived from the crystallographic pose of haloperidol bound to DRD2. To mitigate reward sparsity during early training iterations (where unguided molecules engage Asp114 in $<0.1\%$ of rollouts), IF-ARS employs a continuous linear affinity scaling function $\alpha_{\text{scale}}$:
$$\alpha_{\text{scale}} = \min\left(1.0, \; \max\left(0.0, \; \frac{-\Delta G - 5.0}{4.0}\right)\right)$$

The composite reward used in the PPO update is defined as:
$$R^{\text{composite}} = |\Delta G| + 2.0 \cdot \text{QED} + R_{\text{IF-ARS}} - P_{\text{medicinal}}$$
where $|\Delta G|$ typically spans $6\text{--}11$, and scaling QED $\in [0, 1]$ by $2.0$ provides an effective $15\text{--}25\%$ contribution to balance drug-likeness against binding energetics. The IF-ARS bonus is formulated as:
$$R_{\text{IF-ARS}} = \alpha_{\text{scale}} \times \left( w_{\text{overlap}} C_{\text{overlap}} + w_{\text{critical}} C_{\text{critical}} + w_{\text{asp114}} \mathbb{I}_{\text{Asp114}} \right)$$
where $\mathbb{I}_{\text{Asp114}} \in \{0, 1\}$ is an indicator for an authentic salt bridge or hydrogen bond to $\text{Asp}114^{3.32}$, $C_{\text{overlap}}$ is the Tanimoto similarity to the haloperidol contact fingerprint, and $C_{\text{critical}}$ measures overlap with critical binding residues. In our configuration, the weights were set to $w_{\text{overlap}} = 1.0$, $w_{\text{critical}} = 1.0$, and $w_{\text{asp114}} = 2.0$. $P_{\text{medicinal}}$ applies penalties for synthetic accessibility ($\text{SA} > 5.0$) and PAINS substructures.

### 2.4 Interaction-Forced Adaptive Reward Scheduling (IF-ARoS)
To stabilize policy optimization, the framework employs an adaptive 3-phase curriculum scheduler parameterized by training progress $\tau = \frac{\text{epoch}}{\text{epoch}_{\max}} \in [0, 1]$:
1. **Phase 1: Warm-Up ($\tau \in [0, 0.20]$):** $\beta_{\text{KL}} = 0.10 \times \beta_0$, $w_{\text{asp114}} = 0.0$. Focuses entirely on exploring chemically valid grammar and basic drug-likeness without spatial constraints.
2. **Phase 2: Ramp-Up ($\tau \in [0.20, 0.50]$):** $w_{\text{asp114}}$ ramps linearly from $0.0 \to 2.0$, and $\beta_{\text{KL}}$ scales toward its nominal value ($0.5$), smoothly steering generative rollouts toward the $\text{Asp}114$ coordinate envelope.
3. **Phase 3: Exploitation ($\tau \in [0.50, 1.0]$):** Full pharmacophoric pressure ($w_{\text{asp114}} = 2.0$, $\beta_{\text{KL}} = 0.5$), driving policy convergence around authentic binding chemotypes.

### 2.5 Quantum Mechanical Parameterization
Small-molecule candidates were parameterized through an automated quantum mechanical protocol. Initial 3D geometries were optimized in RDKit using the MMFF94 force field. Semi-empirical quantum mechanical calculations were performed using the AM1 Hamiltonian in the Antechamber/SQM module. Atomic partial charges were assigned using Austin Model 1 with Bond Charge Corrections (AM1-BCC), and molecular topologies were built using the General Amber Force Field 2 (GAFF2).

### 2.6 Molecular Dynamics Simulation Protocol
Molecular dynamics simulations were conducted with OpenMM 8.0 using mixed-precision CUDA acceleration. The complex was parameterized with the Amber14SB force field for protein residues and GAFF2 for the ligand. The complex was solvated in an explicit orthogonal box of TIP3P water molecules extending at least $12.0\text{ \AA}$ from the protein surface. Counter-ions ($\text{Na}^+$ and $\text{Cl}^-$) were added to achieve electrical neutrality and a physiological ionic strength of $0.15\text{ M NaCl}$, yielding a solvated system of $152,166$ total atoms (containing approximately $48,000$ water molecules). **No lipid bilayer (e.g., POPC) was included**, representing an explicit aqueous-solvent simulation.

Energy minimization was performed using the L-BFGS algorithm ($2,847$ iterations) to an energy tolerance of $10.0\text{ kJ/mol/nm}$. The system was equilibrated in two stages:
1. **NVT Equilibration:** 500 ps of canonical ensemble dynamics at $T = 310.0\text{ K}$ ($37^\circ\text{C}$) with $1000\text{ kJ/mol/nm}^2$ harmonic restraints on heavy atoms.
2. **NPT Equilibration:** 1.0 ns of isothermal-isobaric ensemble dynamics at $P = 1.0\text{ bar}$ using a Monte Carlo barostat with isotropic volume moves every 25 steps.

A production run of 10.0 ns ($5 \times 10^6$ integration steps) was performed using the OpenMM **LangevinMiddleIntegrator** at $310.0\text{ K}$ with a 2.0 fs time step, a collision frequency of $1.0\text{ ps}^{-1}$, and constraints on all bonds involving hydrogen atoms via SHAKE/SETTLE. Long-range electrostatics were handled using Particle Mesh Ewald (PME) with a real-space cutoff of $10.0\text{ \AA}$. Coordinates were recorded every 10 ps, yielding $1,000$ frames. We note that frames sampled from a continuous 10 ns trajectory are temporally correlated.

### 2.7 MM-GBSA Binding Free Energy Estimation
Ensemble binding free energies were estimated across all 1,000 frames using the single-trajectory Molecular Mechanics Generalized Born Surface Area (MM-GBSA) method:
$$\Delta G_{\text{bind}} \approx \langle \Delta E_{\text{MM}} \rangle + \langle \Delta G_{\text{GB}} \rangle + \langle \Delta G_{\text{SA}} \rangle$$
where $\Delta E_{\text{MM}} = \Delta E_{\text{vdw}} + \Delta E_{\text{elec}}$, $\Delta G_{\text{GB}}$ is the polar electrostatic solvation free energy computed via the Onufriev-Bashford-Case (OBC-II) model ($\text{igb}=5$, $\epsilon_{\text{solvent}} = 80$, $\epsilon_{\text{solute}} = 1$), and $\Delta G_{\text{SA}} = \gamma \cdot \Delta\text{SASA}$ accounts for non-polar cavitation ($\gamma = 0.0072\text{ kcal/mol/\AA}^2$). Solute conformational entropy ($-T\Delta S$) was omitted due to high numerical variance; hence, the resulting $\Delta G_{\text{bind}}$ values are relative ranking estimates rather than absolute physical free energies.

---

## 3. Results

### 3.1 De Novo Discovery of Molecule 1
The reinforcement learning policy generated approximately 25,000 valid chemical structures across 500 optimization iterations. Reward trajectories demonstrated convergence toward drug-like dopaminergic pharmacophores (Fig. 1).

From the top-scoring cohort, **Molecule 1** (SMILES: `c1ccc(COC(=O)c2ccccc2NC(=O)CCN2CCN(c3ccccc3)CC2)cc1`) was selected for detailed biophysical evaluation:
* **Molecular Formula:** $\text{C}_{27}\text{H}_{29}\text{N}_3\text{O}_3$
* **Molecular Weight:** $443.55\text{ g/mol}$ (compliant with Lipinski's Rule of 5)
* **Calculated $\log P$:** $4.19$ (via RDKit)
* **QED Drug-likeness:** $0.53$ (via RDKit)
* **Synthetic Accessibility (SA):** $2.41$
* **AutoDock Vina Score:** $-10.6\text{ kcal/mol}$

Docking of Molecule 1 into the cryo-EM DRD2 pocket positioned the ligand within the transmembrane core (Fig. 2), placing the protonated nitrogen opposite the carboxylate sidechain of $\text{Asp}114^{3.32}$.

### 3.2 Ablation Study: Impact of the IF-ARS Reward Term
To assess the effect of the IF-ARS mechanism, we compared rollouts trained under unconstrained docking-only RL ($N=50$ sampled molecules) against the proposed IF-ARS + IF-ARoS framework ($N=9$ elite cohort), as summarized in Table 1.

#### Table 1: Controlled Ablation Study: Unconstrained Docking RL Baseline vs. Proposed IF-ARS Framework
| Evaluation Metric | Unconstrained RL Baseline ($N=50$) | Proposed IF-ARS Cohort ($N=9$) | Observation / Clinical Note |
| :--- | :---: | :---: | :--- |
| **Mean Docking Score** | $-11.2 \pm 0.7\text{ kcal/mol}$ | $-8.81 \pm 0.46\text{ kcal/mol}$ | Baseline achieves high score via volume bloat |
| **$\text{Asp}114^{3.32}$ Salt Bridge Hit Rate** | **0.0% (0 / 50)** | **100.0% (9 / 9)** | Enforced by IF-ARS reward constraint |
| **Mean Molecular Weight (MW)** | $759.4 \pm 64.2\text{ Da}$ | **$293.9 \pm 82.1\text{ Da}$** (Range: 177.2--452.5) | Within Lipinski drug-like boundary ($\le 500\text{ Da}$) |
| **Calculated $\log P$** | $6.84 \pm 0.92$ (Severe lipophilicity) | **$2.29 \pm 1.63$** (Range: 0.00--4.98) | Favorable predicted bioavailability profile |
| **Mean QED Drug-likeness** | $0.28 \pm 0.08$ (Sub-optimal) | **$0.67 \pm 0.21$** (Range: 0.17--0.83) | Enhanced pharmaceutical attractiveness |
| **Synthetic Accessibility (SA)** | $6.82 \pm 0.85$ (Intractable) | **$2.35 \pm 0.71$** (Range: 1.67--3.75) | Readily accessible synthetic routes |
| **Lipinski Rule of 5 Violations** | $2.8 \pm 0.6$ violations | **$0.0 \pm 0.0$** violations | Full compliance across elite cohort |
| **Observed Optimization Outcome** | **Lipophilic Collapse** | **Targeted Pharmacophore** | Selective polar engagement maintained |

Unconstrained docking optimization led to pronounced reward hacking: the agent synthesized heavy, lipophilic structures ($\text{MW} = 759.4 \pm 64.2\text{ Da}$, $\log P = 6.84 \pm 0.92$) averaging $2.8$ Lipinski violations, with none of the 50 sampled molecules forming a contact with $\text{Asp}114^{3.32}$ ($0.0\%$).

In contrast, the IF-ARS framework constrained generation to drug-like space ($\text{MW} = 293.9 \pm 82.1\text{ Da}$, $\log P = 2.29 \pm 1.63$, zero Lipinski violations). All 9 molecules in the elite cohort engaged $\text{Asp}114^{3.32}$ ($100.0\%$). We note that this $100\%$ hit rate is partly by construction, as Asp114 interaction was explicitly reinforced in the reward function, demonstrating that the policy adhered to the biophysical constraint.

### 3.3 10 ns All-Atom Trajectory Dynamics
During the 10.0 ns production run ($5,000,000$ steps), the receptor and ligand exhibited distinct dynamical behaviors (Fig. 3):
* **Receptor Backbone $\text{C}_\alpha$ RMSD:** Exhibited an average RMSD of **$4.95 \pm 1.46\text{ \AA}$**, increasing from $0\text{ \AA}$ to approximately $6.7\text{ \AA}$ by the end of 10 ns. This global drift is consistent with the absence of an embedding lipid bilayer, allowing the hydrophobic transmembrane helices to relax in an explicit aqueous environment.
* **Ligand Heavy-Atom RMSD:** Measured relative to the docked starting pose after protein backbone alignment, Molecule 1's RMSD remained low and stable, with an ensemble mean of **$1.38 \pm 0.23\text{ \AA}$** (last 5 ns mean: $1.37 \pm 0.16\text{ \AA}$). No unbinding or major rotational displacement was observed over the 10 ns trajectory, indicating that the ligand remained localized in the orthosteric pocket despite global receptor drift.

### 3.4 Asp114 Salt Bridge Persistence
Tracking the minimum distance between Molecule 1's protonated amine nitrogen and the sidechain carboxylate oxygens of $\text{Asp}114^{3.32}$ revealed a mean interaction distance of **$3.01 \pm 0.35\text{ \AA}$** across the trajectory (Fig. 4). 

Using a standard distance threshold of $d \le 3.5\text{ \AA}$, the salt bridge was occupied for **$92.8\%$** of the simulation time ($96.2\%$ at $\le 3.8\text{ \AA}$ and $97.1\%$ at $\le 4.0\text{ \AA}$), indicating that this electrostatic anchor remained engaged during explicit thermal fluctuations.

### 3.5 Thermodynamic MM-GBSA Ensemble Analysis
Single-trajectory MM-GBSA analysis across all 1,000 frames yielded a mean estimated relative binding free energy of **$\Delta G_{\text{bind}} = -41.6 \pm 3.1\text{ kcal/mol}$** (mean: $-41.56\text{ kcal/mol}$, standard deviation: $3.06\text{ kcal/mol}$, SEM: $\pm 0.10\text{ kcal/mol}$; Fig. 5). 

Per-residue free energy decomposition identified the primary energetic contributors:
* **$\text{Asp}114^{3.32}$:** $\Delta G = -20.41\text{ kcal/mol}$ (electrostatic salt bridge and polar contact)
* **$\text{Phe}389^{6.51}$:** $\Delta G = -4.15\text{ kcal/mol}$ ($\pi$--$\pi$ aromatic stacking)

Per-residue Root Mean Square Fluctuation (RMSF) analysis (Fig. 6) revealed a mean TM-helix $\text{C}_\alpha$ RMSF of **$1.89\text{ \AA}$** (with Asp114 displaying an RMSF of $1.02\text{ \AA}$), while elevated mobility was observed in the extracellular and intracellular loop regions ($>3.5\text{ \AA}$).

### 3.6 Metabolic Liability and Bioisosteric Redesign
Structural inspection of Molecule 1 identified a central **benzyl ester linkage** (`-COO-`). In mammalian circulation, ester functional groups are frequently susceptible to rapid enzymatic hydrolysis by serum carboxylesterases (CES1 and CES2), often yielding inactive carboxylic acid metabolites.

To address this potential metabolic liability, we proposed a rational non-classical bioisosteric replacement, substituting the ester group with a **1,2,4-oxadiazole ring** to yield **Analog 1B** (SMILES: `c1ccccc1-c1nc(o-n1)c2ccccc2NC(=O)CCN3CCN(CC3)c4ccccc4`) (Fig. 7).

#### Table 2: In Silico Comparison of Molecule 1 and Bioisostere Analog 1B
| Property / Parameter | Molecule 1 (Lead) | Analog 1B (Bioisostere) | Method / Source |
| :--- | :---: | :---: | :--- |
| **Molecular Formula** | $\text{C}_{27}\text{H}_{29}\text{N}_3\text{O}_3$ | $\text{C}_{27}\text{H}_{27}\text{N}_5\text{O}_2$ | RDKit calculated |
| **Molecular Weight** | $443.55\text{ g/mol}$ | $453.55\text{ g/mol}$ | RDKit calculated |
| **AutoDock Vina Score** | $-10.6\text{ kcal/mol}$ | $-10.9\text{ kcal/mol}$ | AutoDock Vina (cryo-EM 6LUQ) |
| **Calculated $\log P$** | $4.19$ | $4.55$ | RDKit MolLogP |
| **QED Drug-likeness** | $0.53$ | $0.44$ | RDKit QED descriptor |
| **Synthetic Accessibility (SA)** | $2.41$ | $2.85$ | Ertl SA algorithm |
| **Esterase Cleavage Sensitivity** | High (Benzyl ester) | Resistant (Oxadiazole isostere) | Structural annotation |
| **10 ns MD Simulation** | Performed ($1.38\text{ \AA}$ RMSD) | **Not performed in this study** | OpenMM 8.0 |
| **NCBI PubChem Match** | Not cataloged | **No exact match (PUG-REST)** | PubChem database search |

As detailed in Table 2, the 1,2,4-oxadiazole replacement yielded:
1. **Comparable Docking Affinity:** The Vina score for Analog 1B was $-10.9\text{ kcal/mol}$ (compared to $-10.6\text{ kcal/mol}$ for Molecule 1). We note that this $0.3\text{ kcal/mol}$ difference is within the standard error of AutoDock Vina ($\sim 1.5\text{--}2.0\text{ kcal/mol}$).
2. **Esterase Resistance:** The 1,2,4-oxadiazole ring is resistant to carboxylesterase-mediated cleavage. However, non-esterase metabolic liabilities (such as reductive ring opening or CYP-mediated oxidation on the arylpiperazine core) remain possible and require experimental profiling.
3. **Chemical Novelty Assessment:** An exact-structure search against the NCBI PubChem database ($>110\text{ million}$ compounds) via the PUG-REST API returned no matching registered compound record, indicating that Analog 1B is not currently documented in the repository.

---

## 4. Discussion
This study evaluated an integrated computational workflow linking reinforcement learning, explicit-solvent MD, and bioisosteric design. Trajectory analysis of Molecule 1 over 10.0 ns indicated that the ligand remained localized in the orthosteric pocket (heavy-atom RMSD: $1.38 \pm 0.23\text{ \AA}$) and maintained the $\text{Asp}114^{3.32}$ salt bridge for $92.8\%$ of frames below $3.5\text{ \AA}$, despite the absence of an embedding lipid bilayer. The bioisosteric replacement of Molecule 1's ester linkage with a 1,2,4-oxadiazole yielded Analog 1B with a comparable docking score and predicted resistance to esterase cleavage, providing a candidate for further study.

### 4.1 Study Limitations
This study has several important limitations:
1. **Docking Accuracy:** Molecular generation and initial scoring relied on AutoDock Vina, whose empirical scoring function correlates only modestly with experimental binding affinities; small score differences, such as the $0.3\text{ kcal/mol}$ gap between Molecule 1 and Analog 1B, fall well within expected scoring error ($\pm 1.5\text{--}2.0\text{ kcal/mol}$).
2. **Single 10 ns Run & Absence of Lipid Bilayer:** MD simulations were performed as a single 10.0 ns trajectory without an embedding lipid bilayer (e.g., POPC); 10 ns is short for GPCR dynamics and cannot establish multi-trajectory convergence or long-timescale stability. Furthermore, simulating a transmembrane GPCR in an aqueous box explains the observed receptor backbone drift ($4.95 \pm 1.46\text{ \AA}$).
3. **Statistical Frame Correlation:** Trajectory frames sampled every 10 ps are temporally correlated, so reported statistical uncertainties likely understate true thermodynamic error.
4. **MM-GBSA Assumptions:** MM-GBSA was applied in a single-trajectory setup without a solute conformational entropy term ($-T\Delta S$), meaning absolute values are not directly comparable to experimental free energies, and no experimental reference ligand (e.g., haloperidol or risperidone) was simulated under the identical setup for calibration.
5. **No Selectivity Profiling:** Subtype selectivity was not assessed, as homologous aminergic targets (DRD1, DRD3, 5-HT$_{2\text{A}}$, $\alpha_1$-adrenergic) were not modeled.
6. **Ablation Constraint:** The $100\%$ Asp114 hit rate in the ablation study is partly a consequence of that interaction being explicitly reinforced in the reward function, demonstrating policy compliance rather than independent validation.
7. **Simulation Scope:** Analog 1B was evaluated by docking only and was not subjected to MD simulation in this work.
8. **Metabolic Caveats:** Metabolic stability was assessed by structural reasoning; 1,2,4-oxadiazoles can be susceptible to reductive ring opening under certain physiological conditions, and the arylpiperazine core may carry CYP liabilities.
9. **In Silico Nature:** No chemical synthesis or in vitro biological assays were performed. Consequently, all findings presented herein are computational and should be considered hypothesis-generating.

---

## 5. Conclusion
We presented a computational workflow combining interaction-aware reinforcement learning, explicit-solvent MD, and bioisosteric redesign for DRD2 ligands. Incorporating an $\text{Asp}114^{3.32}$ interaction term into the reward function steered molecular generation away from the oversized, lipophilic molecules produced by unconstrained docking optimization. The selected candidate, Molecule 1, remained in the orthosteric pocket and maintained the Asp114 salt bridge for $92.8\%$ of a 10.0 ns simulation in an aqueous box. A 1,2,4-oxadiazole replacement of its benzyl ester produced Analog 1B, which exhibited a comparable docking score and was designed to resist esterase cleavage. These findings are computational and preliminary. Replicate simulations in lipid bilayer environments, reference-ligand calibration, off-target selectivity profiling, and experimental synthesis and testing are necessary before either compound can be considered a viable lead candidate.

---

## Data and Code Availability
All molecular structures, OpenMM simulation scripts, parameter topologies, and coordinate sets are available in the project repository at:  
[https://github.com/DevaNandanJ05/Molecular_RL_Project](https://github.com/DevaNandanJ05/Molecular_RL_Project)

## Acknowledgements
The authors express their deepest gratitude to their project guide, **Dr. Chitharanjan Karat**, Professor, Department of Computer Science and Engineering, Sree Chitra Thirunal College of Engineering, for continuous mentorship and computational guidance. The authors also thank Prof. Rejimol Robinson R R (Head of Department) and Prof. Rejimoan R for departmental support.
