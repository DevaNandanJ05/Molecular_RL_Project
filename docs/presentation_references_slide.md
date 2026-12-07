# Project Presentation: Contents & References Slides

> **Project:** Deep Reinforcement Learning for 3D Molecular Drug Discovery: Targeting Dopamine Receptor D2 (DRD2) with IF-ARS  
> **Target Target:** Dopamine Receptor D2 (DRD2) — Cryo-EM PDB: 6LUQ  
> **Evaluation:** KTU B.Tech Phase 1 Project Evaluation / Viva

---

## Slide 2: Table of Contents / Outline

*(Copy directly to your PowerPoint Slide 2 or presentation agenda slide)*

| Sl. No. | Section Title | Slide / Page Number |
|:---:|:---|:---:|
| **1** | **Introduction & Clinical Motivation** | **Slide 3** |
| **2** | **Problem Statement & Clinical Liabilities** | **Slide 5** |
| **3** | **Objectives & Scope of Phase 1** | **Slide 6** |
| **4** | **Literature Review & Benchmark Analysis** | **Slide 7** |
| **5** | **Research Gap Identification** | **Slide 11** |
| **6** | **Overall System Architecture (End-to-End)** | **Slide 12** |
| **7** | **Stage 1: Generative Chemical Prior (SFT & MolGPT)** | **Slide 13** |
| **8** | **Stage 2: Vectorized GPU Rollout & Policy Engine** | **Slide 14** |
| **9** | **Stage 3: Multi-Worker 3D Conformer & Docking Oracle** | **Slide 15** |
| **10** | **Stage 4: Live 3D Interaction Fingerprinting (IF-ARS & PPO)** | **Slide 16** |
| **11** | **Mathematical Framework & Reward Shaping Mechanics** | **Slide 17** |
| **12** | **Tools, Technologies & HPC Infrastructure** | **Slide 19** |
| **13** | **Conclusion & Phase 2 Implementation Roadmap** | **Slide 21** |
| **14** | **References (Base & Supporting Papers 1–6 + Key Studies)** | **Slide 23** |

---

## Slides 23–24: References

### Core Benchmark Papers (Foundation)

1. **[Base Paper]**  
   **Fang, Y., Pan, X., & Shen, H.-B.** (**April 2023**).  
   *De Novo Drug Design by Iterative Multiobjective Deep Reinforcement Learning with Graph-Based Molecular Quality Assessment* (QADD).  
   **Bioinformatics**, Vol. 39, No. 4, btad157. DOI: `10.1093/bioinformatics/btad157`.

2. **[Supporting Paper 1]**  
   **Pereira, T. O., Abbasi, M., & Arrais, J. P.** (**November 2023**).  
   *Enhancing Reinforcement Learning for De Novo Molecular Design Applying Self-Attention Mechanisms*.  
   **Briefings in Bioinformatics**, Vol. 24, No. 6, bbad368. DOI: `10.1093/bib/bbad368`.

3. **[Supporting Paper 2]**  
   **Wang, Q., Wei, Z., Hu, X., Wang, Z., Dong, Y., & Liu, H.** (**September 2023**).  
   *Molecular Generation Strategy and Optimization Based on A2C Reinforcement Learning in De Novo Drug Design*.  
   **Bioinformatics**, Vol. 39, No. 9, btad560. DOI: `10.1093/bioinformatics/btad560`.

4. **[Supporting Paper 3]**  
   **Clyde, A., Brettin, T., Partin, A., Maulik, R., Yoo, H., et al.** (**February 2023**).  
   *AI-Accelerated Protein-Ligand Docking for SARS-CoV-2 is 100-Fold Faster with No Significant Change in Detection*.  
   **Scientific Reports**, Vol. 13, No. 1, 2105. DOI: `10.1038/s41598-023-28785-9`.

5. **[Supporting Paper 4]**  
   **Alberga, D., Nanna, V., Papadopoulos, M. G. E., Ancona, A., Lomuscio, M. C., & Mangiatordi, G. F.** (**April 2026**).  
   *A Reinforcement Learning-Guided Genetic Algorithm Integrating Medicinal Chemistry-Inspired Molecular Transformations* (ALCHIMIA).  
   **Journal of Chemical Information and Modeling**, Vol. 66, No. 8, pp. 4576–4591. DOI: `10.1021/acs.jcim.6c00397`.

6. **[Supporting Paper 5]**  
   **Kim, H., Han, J., & Kim, W. Y.** (**December 2024**).  
   *CSearch: Chemical Space Search via Virtual Synthesis and Global Optimization*.  
   **Journal of Cheminformatics**, Vol. 16, No. 1, 137. DOI: `10.1186/s13321-024-00936-8`.

7. **[Supporting Paper 6]**  
   **Loeffler, H. H., Arús-Pous, J., Margreitter, C., Engkvist, O., & Chen, H.** (**February 2024**).  
   *Reinvent 4: Modern AI-Driven Generative Molecule Design*.  
   **Journal of Cheminformatics**, Vol. 16, No. 1, 20. DOI: `10.1186/s13321-024-00812-5`.

---

### Additional Relevant Research Papers

8. **Zhung, W., Kim, H., & Kim, W. Y.** (**March 2024**).  
   *3D Molecular Generative Framework for Interaction-Guided Drug Design* (DeepICL).  
   **Nature Communications**, Vol. 15, No. 1, 2688. DOI: `10.1038/s41467-024-47011-2`.

9. **Adury, V. S. S., & Mukherjee, A.** (**March 2024**).  
   *SPOTLIGHT: Structure-Based Prediction and Optimization Tool for Ligand Generation on Hard-to-Drug Targets — Combining Deep Reinforcement Learning with Physics-Based De Novo Drug Design*.  
   **Digital Discovery**, Vol. 3, No. 4, pp. 705–718. DOI: `10.1039/D3DD00194F`.

10. **Schneuing, A., Du, Y., Harris, C., Jamasb, A., Igashov, I., et al.** (**December 2024**).  
    *Structure-Based Drug Design with Equivariant Diffusion Models* (DiffSBDD).  
    **Nature Computational Science**, Vol. 4, No. 12, pp. 899–909. DOI: `10.1038/s43588-024-00737-x`.

11. **Hu, X., Zhang, P., Liu, H., Li, W., Tang, Y., & Liu, G.** (**April 2025**).  
    *Activity Cliff-Aware Reinforcement Learning for De Novo Drug Design*.  
    **Journal of Cheminformatics**, Vol. 17, No. 1, 54. DOI: `10.1186/s13321-025-01006-3`.

12. **Chen, L.-Y., & Li, Y.-P.** (**April 2025**).  
    *Uncertainty Quantification with Graph Neural Networks for Efficient Molecular Design*.  
    **Nature Communications**, Vol. 16, No. 1, 3177. DOI: `10.1038/s41467-025-58503-0`.

13. **Schake, P., Bolz, S. N., Linnemann, K., & Schroeder, M.** (**May 2025**).  
    *PLIP 2025: Introducing Protein–Protein Interactions to the Protein–Ligand Interaction Profiler*.  
    **Nucleic Acids Research**, Vol. 53, No. W1, pp. W463–W465. DOI: `10.1093/nar/gkaf361`.

14. **Salentin, S., Schreiber, S., Haupt, V. J., Adasme, M. F., & Schroeder, M.** (**July 2015**).  
    *PLIP: Fully Automated Protein–Ligand Interaction Profiler*.  
    **Nucleic Acids Research**, Vol. 43, No. W1, pp. W443–W447. DOI: `10.1093/nar/gkv315`.

---

## LaTeX Beamer Code: Contents & References Slides

```latex
% ----------------------------------------------------
% SLIDE 2: CONTENTS / OUTLINE FRAME
% ----------------------------------------------------
\begin{frame}{Table of Contents}
\footnotesize
\begin{columns}[t]
    \begin{column}{0.48\textwidth}
        \textbf{Foundational & Literature:}
        \begin{itemize}
            \item Introduction \& Clinical Motivation \hfill \textit{p. 3}
            \item Problem Statement \& Liabilities \hfill \textit{p. 5}
            \item Objectives \& Scope \hfill \textit{p. 6}
            \item Literature Review (Key Baselines) \hfill \textit{p. 7}
            \item Research Gap Identification \hfill \textit{p. 11}
        \end{itemize}
    \end{column}
    \begin{column}{0.48\textwidth}
        \textbf{System Design & Roadmap:}
        \begin{itemize}
            \item Overall System Architecture \hfill \textit{p. 12}
            \item 4-Stage HPC Design Pipeline \hfill \textit{p. 13}
            \item Mathematical IF-ARS \& PPO \hfill \textit{p. 17}
            \item Tools \& Infrastructure \hfill \textit{p. 19}
            \item Conclusion \& Phase 2 Roadmap \hfill \textit{p. 21}
            \item \textbf{References} \hfill \textbf{\textit{p. 23}}
        \end{itemize}
    \end{column}
\end{columns}
\end{frame}

% ----------------------------------------------------
% SLIDES 23-24: REFERENCES FRAMES
% ----------------------------------------------------
\begin{frame}[allowframebreaks]{References}
\scriptsize
\textbf{Core Benchmark Papers:}
\begin{enumerate}
    \item \textbf{[Base Paper]} Y. Fang, X. Pan, H.-B. Shen, ``De Novo Drug Design by Iterative Multiobjective Deep Reinforcement Learning with Graph-Based Molecular Quality Assessment'', \textit{Bioinformatics}, Apr. 2023.
    \item \textbf{[Supporting Paper 1]} T. O. Pereira, M. Abbasi, J. P. Arrais, ``Enhancing Reinforcement Learning for De Novo Molecular Design Applying Self-Attention Mechanisms'', \textit{Briefings in Bioinformatics}, Nov. 2023.
    \item \textbf{[Supporting Paper 2]} Q. Wang et al., ``Molecular generation strategy and optimization based on A2C reinforcement learning in de novo drug design'', \textit{Bioinformatics}, Sept. 2023.
    \item \textbf{[Supporting Paper 3]} A. Clyde et al., ``AI-accelerated protein-ligand docking for SARS-CoV-2 is 100-fold faster with no significant change in detection'', \textit{Scientific Reports}, Feb. 2023.
    \item \textbf{[Supporting Paper 4]} D. Alberga et al., ``A Reinforcement Learning-Guided Genetic Algorithm Integrating Medicinal Chemistry-Inspired Molecular Transformations'', \textit{JCIM}, Apr. 2026.
    \item \textbf{[Supporting Paper 5]} H. Kim et al., ``CSearch: chemical space search via virtual synthesis and global optimization'', \textit{J. Cheminform.}, Dec. 2024.
    \item \textbf{[Supporting Paper 6]} H. H. Loeffler et al., ``Reinvent 4: Modern AI-driven generative molecule design'', \textit{J. Cheminform.}, Feb. 2024.
\end{enumerate}

\framebreak

\textbf{Additional Relevant Research Papers:}
\begin{enumerate}
    \setcounter{enumi}{7}
    \item W. Zhung et al., ``3D molecular generative framework for interaction-guided drug design'', \textit{Nat. Commun.}, Mar. 2024.
    \item V. S. S. Adury \& A. Mukherjee, ``SPOTLIGHT: structure-based prediction and optimization tool for ligand generation on hard-to-drug targets'', \textit{Digit. Discov.}, Mar. 2024.
    \item A. Schneuing et al., ``Structure-based drug design with equivariant diffusion models'', \textit{Nat. Comput. Sci.}, Dec. 2024.
    \item X. Hu et al., ``Activity cliff-aware reinforcement learning for de novo drug design'', \textit{J. Cheminform.}, Apr. 2025.
    \item L.-Y. Chen \& Y.-P. Li, ``Uncertainty quantification with graph neural networks for efficient molecular design'', \textit{Nat. Commun.}, Apr. 2025.
    \item P. Schake et al., ``PLIP 2025: introducing protein-protein interactions to the protein-ligand interaction profiler'', \textit{Nucleic Acids Res.}, May 2025.
    \item S. Salentin et al., ``PLIP: fully automated protein-ligand interaction profiler'', \textit{Nucleic Acids Res.}, Jul. 2015.
\end{enumerate}
\end{frame}
```
