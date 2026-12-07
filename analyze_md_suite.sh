#!/bin/bash
# ==============================================================================
# Unified Post-Processing Suite for 10 ns OpenMM DRD2-Ligand Trajectories
# Usage:
#   bash analyze_md_suite.sh analog_1b
#   bash analyze_md_suite.sh haloperidol
#   bash analyze_md_suite.sh molecule_1
# ==============================================================================
set -e

TARGET=${1:-analog_1b}
export PATH="/opt/conda/envs/md_env/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:$PATH"
PROJECT_DIR="/mnt/c/Users/devan/OneDrive/Desktop/final project"

case "$TARGET" in
  analog_1b)
    WORKDIR="$HOME/drd2_md_analog_1b"
    OUTDIR="$PROJECT_DIR/md_simulation_analog_1b"
    DCD="trajectory_analog_1b_10ns.dcd"
    PDB="md_analog_1b_10ns_final.pdb"
    NAME="Analog 1B (Oxadiazole)"
    EXTRA_FLAGS="--track-his393"
    ;;
  haloperidol)
    WORKDIR="$HOME/drd2_md_haloperidol"
    OUTDIR="$PROJECT_DIR/md_simulation_haloperidol"
    DCD="trajectory_haloperidol_10ns.dcd"
    PDB="md_haloperidol_10ns_final.pdb"
    NAME="Haloperidol (Reference)"
    EXTRA_FLAGS=""
    ;;
  molecule_1)
    WORKDIR="$HOME/drd2_md_10ns"
    OUTDIR="$PROJECT_DIR/md_simulation_10ns"
    DCD="trajectory_10ns.dcd"
    PDB="md_10ns_final.pdb"
    NAME="Molecule 1"
    EXTRA_FLAGS=""
    ;;
  *)
    echo "Unknown target: $TARGET (choose: analog_1b | haloperidol | molecule_1)"
    exit 1
    ;;
esac

echo "=========================================================================="
echo "  RUNNING FULL MD + MM-GBSA ANALYSIS SUITE FOR: $NAME"
echo "  Workdir: $WORKDIR"
echo "  Outdir : $OUTDIR"
echo "=========================================================================="

python3 "$PROJECT_DIR/convert_to_amber.py" --workdir "$WORKDIR"
python3 "$PROJECT_DIR/fix_rmsd_plot.py" --workdir "$WORKDIR" --out-dir "$OUTDIR" --dcd "$DCD" --pdb "$PDB" --ligand-name "$NAME"
python3 "$PROJECT_DIR/analyze_trajectory_interactions.py" --workdir "$WORKDIR" --out-dir "$OUTDIR" --dcd "$DCD" --pdb "$PDB" --ligand-name "$NAME" $EXTRA_FLAGS
python3 "$PROJECT_DIR/plot_enhanced_salt_bridge.py" --workdir "$WORKDIR" --out-dir "$OUTDIR" --dcd "$DCD" --pdb "$PDB" --ligand-name "$NAME"
python3 "$PROJECT_DIR/run_full_mmgbsa_1000_frames.py" --workdir "$WORKDIR" --out-dir "$OUTDIR" --dcd "$DCD" --pdb "$PDB" --ligand-name "$NAME"

echo "=========================================================================="
echo "  ALL ANALYSES COMPLETE FOR $NAME!"
echo "  Outputs saved in: $OUTDIR"
echo "=========================================================================="
