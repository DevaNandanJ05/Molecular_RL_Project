import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Draw

# Output paths
fig_dir = "c:/Users/devan/OneDrive/Desktop/final project/paper/figures"
os.makedirs(fig_dir, exist_ok=True)
fig_path = os.path.join(fig_dir, "fig6_bioisostere_rational_design.png")

# Canonical SMILES
smi_mol1 = "O=C(OCC1=CC=CC=C1)C2=CC=CC=C2NC(=O)CCN3CCN(CC3)C4=CC=CC=C4" # Molecule 1
smi_1b = "c1ccccc1-c1nc(o-n1)c2ccccc2NC(=O)CCN3CCN(CC3)c4ccccc4" # Analog 1B (1,2,4-oxadiazole)

mol1 = Chem.MolFromSmiles(smi_mol1)
mol_1b = Chem.MolFromSmiles(smi_1b)

# Generate 2D images
img1 = Draw.MolToImage(mol1, size=(500, 320))
img_1b = Draw.MolToImage(mol_1b, size=(500, 320))

# Plot composite figure
fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

# Left: Molecule 1
axes[0].imshow(img1)
axes[0].axis('off')
axes[0].set_title("(A) Molecule 1 (De Novo Generative Lead)\nFormula: C27H29N3O3 | MW: 443.55 g/mol | Vina: -10.6 kcal/mol", 
                  fontsize=11, fontweight='bold', pad=10)
axes[0].text(0.5, -0.05, "Metabolic Liability: Benzyl Ester Linkage (-COO-)\nSusceptible to systemic hydrolysis by plasma carboxylesterases", 
             ha='center', va='top', transform=axes[0].transAxes, fontsize=10, color='#B71C1C', 
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFEBEE", edgecolor="#EF5350", lw=1.5))

# Right: Analog 1B
axes[1].imshow(img_1b)
axes[1].axis('off')
axes[1].set_title("(B) Analog 1B (1,2,4-Oxadiazole Bioisostere)\nFormula: C27H27N5O2 | MW: 453.55 g/mol | Vina: -10.9 kcal/mol", 
                  fontsize=11, fontweight='bold', pad=10)
axes[1].text(0.5, -0.05, "Bioisosteric Replacement: 1,2,4-Oxadiazole Core\nDesigned to resist esterase cleavage; No exact match in PubChem", 
             ha='center', va='top', transform=axes[1].transAxes, fontsize=10, color='#1B5E20', 
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#E8F5E9", edgecolor="#66BB6A", lw=1.5))

plt.suptitle("Rational Bioisosteric Design: Benzyl Ester to 1,2,4-Oxadiazole Replacement", fontsize=14, fontweight='bold', y=0.98)
plt.tight_layout()
plt.subplots_adjust(bottom=0.22, top=0.88)
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()
print("Figure generated cleanly without warnings:", fig_path)
