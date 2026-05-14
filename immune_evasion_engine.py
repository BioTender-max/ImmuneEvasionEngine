"""
ImmuneEvasionEngine: Tumor Immune Evasion Analysis Pipeline
- Immune checkpoint expression scoring
- MHC-I/II antigen presentation analysis
- T cell exclusion signature
- Tumor mutational burden (TMB) estimation
- Immune evasion classification
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

print("=" * 60)
print("ImmuneEvasionEngine v1.0")
print("Tumor Immune Evasion Analysis Pipeline")
print("=" * 60)

# ─── 1. SYNTHETIC TUMOR DATA ─────────────────────────────────
N_TUMORS = 300
N_GENES = 1500

# Immune evasion subtypes
subtypes = np.array(
    ['immune_desert'] * 80 +
    ['immune_excluded'] * 80 +
    ['immune_inflamed'] * 80 +
    ['checkpoint_high'] * 60
)
n_tumors = len(subtypes)
subtype_idx = {s: np.where(subtypes == s)[0] for s in np.unique(subtypes)}

# Base expression
expr = np.random.lognormal(mean=1.5, sigma=1.0, size=(n_tumors, N_GENES))
gene_names = [f'GENE{i:04d}' for i in range(N_GENES)]

# ─── 2. IMMUNE GENE SETS ─────────────────────────────────────
CHECKPOINT_GENES = ['PDCD1', 'CD274', 'CTLA4', 'LAG3', 'HAVCR2', 'TIGIT', 'VSIR', 'BTLA']
MHC_I_GENES = ['HLA-A', 'HLA-B', 'HLA-C', 'B2M', 'TAP1', 'TAP2', 'TAPBP', 'NLRC5']
MHC_II_GENES = ['HLA-DRA', 'HLA-DRB1', 'HLA-DQA1', 'HLA-DQB1', 'HLA-DPA1', 'HLA-DPB1', 'CIITA', 'CD74']
T_CELL_GENES = ['CD3D', 'CD3E', 'CD8A', 'CD8B', 'GZMB', 'PRF1', 'IFNG', 'TBX21']
NK_GENES = ['NCAM1', 'KLRB1', 'KLRD1', 'NKG7', 'GNLY', 'FCGR3A', 'TYROBP', 'FCER1G']
EXCLUSION_GENES = ['TGFB1', 'TGFB2', 'VEGFA', 'CXCL5', 'CXCL12', 'CCL2', 'IL10', 'IDO1']
NEOANTIGEN_GENES = ['POLE', 'POLD1', 'MSH2', 'MSH6', 'MLH1', 'PMS2', 'BRCA1', 'BRCA2']

gene_sets = {
    'Checkpoint': CHECKPOINT_GENES,
    'MHC_I': MHC_I_GENES,
    'MHC_II': MHC_II_GENES,
    'T_Cell': T_CELL_GENES,
    'NK': NK_GENES,
    'Exclusion': EXCLUSION_GENES,
    'Neoantigen': NEOANTIGEN_GENES,
}

gs_indices = {}
offset = 0
for gs_name, gs_genes in gene_sets.items():
    idxs = list(range(offset, offset + len(gs_genes)))
    gs_indices[gs_name] = idxs
    for j, g in enumerate(gs_genes):
        gene_names[idxs[j]] = g
    offset += len(gs_genes)

# Modulate by subtype
# immune_desert: low T cells, low MHC, low checkpoint
for gi in gs_indices['T_Cell'] + gs_indices['NK']:
    expr[subtype_idx['immune_desert'], gi] *= np.random.uniform(0.05, 0.2, size=len(subtype_idx['immune_desert']))
for gi in gs_indices['MHC_I'] + gs_indices['MHC_II']:
    expr[subtype_idx['immune_desert'], gi] *= np.random.uniform(0.1, 0.3, size=len(subtype_idx['immune_desert']))

# immune_excluded: high exclusion signals, low T cells in tumor
for gi in gs_indices['Exclusion']:
    expr[subtype_idx['immune_excluded'], gi] *= np.random.uniform(3, 8, size=len(subtype_idx['immune_excluded']))
for gi in gs_indices['T_Cell']:
    expr[subtype_idx['immune_excluded'], gi] *= np.random.uniform(0.3, 0.6, size=len(subtype_idx['immune_excluded']))

# immune_inflamed: high T cells, high MHC, moderate checkpoint
for gi in gs_indices['T_Cell'] + gs_indices['NK']:
    expr[subtype_idx['immune_inflamed'], gi] *= np.random.uniform(4, 10, size=len(subtype_idx['immune_inflamed']))
for gi in gs_indices['MHC_I'] + gs_indices['MHC_II']:
    expr[subtype_idx['immune_inflamed'], gi] *= np.random.uniform(2, 5, size=len(subtype_idx['immune_inflamed']))

# checkpoint_high: high checkpoint, high T cells (exhausted)
for gi in gs_indices['Checkpoint']:
    expr[subtype_idx['checkpoint_high'], gi] *= np.random.uniform(5, 12, size=len(subtype_idx['checkpoint_high']))
for gi in gs_indices['T_Cell']:
    expr[subtype_idx['checkpoint_high'], gi] *= np.random.uniform(3, 7, size=len(subtype_idx['checkpoint_high']))

print(f"\n[Data] {n_tumors} tumors, {N_GENES} genes")
print(f"  Subtypes: {dict(zip(*np.unique(subtypes, return_counts=True)))}")

# ─── 3. IMMUNE SCORES ────────────────────────────────────────
def mean_score(expr_matrix, indices):
    return np.log1p(expr_matrix[:, indices]).mean(axis=1)

checkpoint_score = mean_score(expr, gs_indices['Checkpoint'])
mhc1_score = mean_score(expr, gs_indices['MHC_I'])
mhc2_score = mean_score(expr, gs_indices['MHC_II'])
tcell_score = mean_score(expr, gs_indices['T_Cell'])
nk_score = mean_score(expr, gs_indices['NK'])
exclusion_score = mean_score(expr, gs_indices['Exclusion'])
neoantigen_score = mean_score(expr, gs_indices['Neoantigen'])

# Immune evasion index
evasion_index = (exclusion_score - tcell_score - mhc1_score + checkpoint_score) / 4

print(f"\n[Scores] Immune evasion index by subtype:")
for st in ['immune_desert', 'immune_excluded', 'immune_inflamed', 'checkpoint_high']:
    idx = subtype_idx[st]
    print(f"  {st:20s}: evasion={evasion_index[idx].mean():.3f} ± {evasion_index[idx].std():.3f}")

# ─── 4. TMB ESTIMATION ───────────────────────────────────────
print("\n[TMB] Estimating tumor mutational burden...")

# Simulate mutation counts (Poisson, modulated by MMR/POLE status)
mmr_deficient = np.random.random(n_tumors) < 0.15  # 15% MMR-deficient
pole_mutant = np.random.random(n_tumors) < 0.05    # 5% POLE mutant

base_tmb = np.random.poisson(lam=3, size=n_tumors).astype(float)
base_tmb[mmr_deficient] += np.random.poisson(lam=30, size=mmr_deficient.sum())
base_tmb[pole_mutant] += np.random.poisson(lam=100, size=pole_mutant.sum())

# TMB-high threshold: 10 mut/Mb
tmb_high = base_tmb >= 10
print(f"  TMB-high tumors (>=10 mut/Mb): {tmb_high.sum()} ({100*tmb_high.mean():.1f}%)")
print(f"  MMR-deficient: {mmr_deficient.sum()} ({100*mmr_deficient.mean():.1f}%)")
print(f"  POLE-mutant: {pole_mutant.sum()} ({100*pole_mutant.mean():.1f}%)")
print(f"  Median TMB: {np.median(base_tmb):.1f} mut/Mb")

# ─── 5. MHC-I LOSS DETECTION ─────────────────────────────────
print("\n[MHC-I] Detecting antigen presentation loss...")

# B2M and HLA-A as key markers
b2m_idx = gs_indices['MHC_I'][3]  # B2M
hlaa_idx = gs_indices['MHC_I'][0]  # HLA-A

b2m_expr = expr[:, b2m_idx]
hlaa_expr = expr[:, hlaa_idx]

# MHC-I loss: both B2M and HLA-A below 25th percentile
b2m_low = b2m_expr < np.percentile(b2m_expr, 25)
hlaa_low = hlaa_expr < np.percentile(hlaa_expr, 25)
mhc1_loss = b2m_low & hlaa_low

print(f"  MHC-I loss (B2M+HLA-A low): {mhc1_loss.sum()} ({100*mhc1_loss.mean():.1f}%)")
print(f"  MHC-I loss in immune_desert: {mhc1_loss[subtype_idx['immune_desert']].sum()}/{len(subtype_idx['immune_desert'])}")

# ─── 6. T CELL EXCLUSION SIGNATURE ──────────────────────────
print("\n[Exclusion] Computing T cell exclusion signature...")

# Exclusion score components
tgfb_idx = gs_indices['Exclusion'][0]  # TGFB1
vegf_idx = gs_indices['Exclusion'][2]  # VEGFA
ido1_idx = gs_indices['Exclusion'][7]  # IDO1

tgfb_expr = expr[:, tgfb_idx]
vegf_expr = expr[:, vegf_idx]
ido1_expr = expr[:, ido1_idx]

# Exclusion classification
tgfb_high = tgfb_expr > np.percentile(tgfb_expr, 75)
vegf_high = vegf_expr > np.percentile(vegf_expr, 75)
ido1_high = ido1_expr > np.percentile(ido1_expr, 75)

exclusion_class = np.where(tgfb_high & vegf_high, 'TGFb+VEGF',
                  np.where(tgfb_high, 'TGFb-driven',
                  np.where(vegf_high, 'VEGF-driven',
                  np.where(ido1_high, 'IDO1-driven', 'None'))))

for ec in ['TGFb+VEGF', 'TGFb-driven', 'VEGF-driven', 'IDO1-driven', 'None']:
    n = (exclusion_class == ec).sum()
    print(f"  {ec:15s}: {n} ({100*n/n_tumors:.1f}%)")

# ─── 7. IMMUNE EVASION CLASSIFICATION ────────────────────────
print("\n[Classification] Immune evasion classification...")

# Classify each tumor
def classify_evasion(i):
    if tcell_score[i] < np.percentile(tcell_score, 25) and mhc1_score[i] < np.percentile(mhc1_score, 25):
        return 'Desert'
    elif exclusion_score[i] > np.percentile(exclusion_score, 75) and tcell_score[i] < np.percentile(tcell_score, 50):
        return 'Excluded'
    elif checkpoint_score[i] > np.percentile(checkpoint_score, 75):
        return 'Checkpoint'
    elif tcell_score[i] > np.percentile(tcell_score, 75):
        return 'Inflamed'
    else:
        return 'Mixed'

evasion_class = np.array([classify_evasion(i) for i in range(n_tumors)])
for ec in ['Desert', 'Excluded', 'Checkpoint', 'Inflamed', 'Mixed']:
    n = (evasion_class == ec).sum()
    print(f"  {ec:12s}: {n} ({100*n/n_tumors:.1f}%)")

# ─── 8. IMMUNOTHERAPY RESPONSE PREDICTION ────────────────────
print("\n[ICI] Predicting immunotherapy response...")

# ICI response score: high checkpoint + high T cell + high TMB + high MHC-I
ici_score = (
    (checkpoint_score - checkpoint_score.mean()) / checkpoint_score.std() +
    (tcell_score - tcell_score.mean()) / tcell_score.std() +
    (np.log1p(base_tmb) - np.log1p(base_tmb).mean()) / np.log1p(base_tmb).std() +
    (mhc1_score - mhc1_score.mean()) / mhc1_score.std()
) / 4

ici_responder = ici_score > np.percentile(ici_score, 75)
print(f"  Predicted ICI responders (top 25%): {ici_responder.sum()}")
print(f"  ICI score by subtype:")
for st in ['immune_desert', 'immune_excluded', 'immune_inflamed', 'checkpoint_high']:
    idx = subtype_idx[st]
    print(f"    {st:20s}: {ici_score[idx].mean():.3f}")

# ─── 9. VISUALIZATION ────────────────────────────────────────
print("\n[Viz] Generating dashboard...")

colors_sub = {
    'immune_desert': '#607D8B',
    'immune_excluded': '#FF9800',
    'immune_inflamed': '#4CAF50',
    'checkpoint_high': '#E91E63'
}
ct_colors = np.array([colors_sub[s] for s in subtypes])

fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor('#0a0a0a')
gs_main = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.4)

# Panel 1: Checkpoint vs T cell score
ax1 = fig.add_subplot(gs_main[0, 0])
ax1.set_facecolor('#111111')
for st, col in colors_sub.items():
    idx = subtype_idx[st]
    ax1.scatter(tcell_score[idx], checkpoint_score[idx], c=col, s=10, alpha=0.6, label=st[:8])
ax1.set_xlabel('T Cell Score', color='white', fontsize=9)
ax1.set_ylabel('Checkpoint Score', color='white', fontsize=9)
ax1.set_title('T Cell vs Checkpoint', color='white', fontsize=10, fontweight='bold')
ax1.tick_params(colors='white', labelsize=7)
for spine in ax1.spines.values():
    spine.set_color('#333333')
ax1.legend(fontsize=6, facecolor='#222222', labelcolor='white', markerscale=2)

# Panel 2: Evasion index boxplot
ax2 = fig.add_subplot(gs_main[0, 1])
ax2.set_facecolor('#111111')
st_order = ['immune_desert', 'immune_excluded', 'immune_inflamed', 'checkpoint_high']
bp_data = [evasion_index[subtype_idx[st]] for st in st_order]
bp = ax2.boxplot(bp_data, patch_artist=True)
for patch, st in zip(bp['boxes'], st_order):
    patch.set_facecolor(colors_sub[st])
    patch.set_alpha(0.8)
for element in ['whiskers', 'caps', 'medians', 'fliers']:
    for item in bp[element]:
        item.set_color('white')
ax2.set_xticklabels([st[:6] for st in st_order], color='white', fontsize=7)
ax2.set_ylabel('Evasion Index', color='white', fontsize=9)
ax2.set_title('Immune Evasion Index', color='white', fontsize=10, fontweight='bold')
ax2.tick_params(colors='white', labelsize=7)
for spine in ax2.spines.values():
    spine.set_color('#333333')

# Panel 3: TMB distribution
ax3 = fig.add_subplot(gs_main[0, 2])
ax3.set_facecolor('#111111')
ax3.hist(base_tmb[~mmr_deficient & ~pole_mutant], bins=20, color='#2196F3', alpha=0.7, label='MMR-proficient')
ax3.hist(base_tmb[mmr_deficient], bins=15, color='#FF9800', alpha=0.7, label='MMR-deficient')
ax3.hist(base_tmb[pole_mutant], bins=10, color='#E91E63', alpha=0.7, label='POLE-mutant')
ax3.axvline(x=10, color='yellow', linestyle='--', linewidth=1, label='TMB-high (10)')
ax3.set_xlabel('TMB (mut/Mb)', color='white', fontsize=9)
ax3.set_ylabel('Count', color='white', fontsize=9)
ax3.set_title('Tumor Mutational Burden', color='white', fontsize=10, fontweight='bold')
ax3.tick_params(colors='white', labelsize=7)
for spine in ax3.spines.values():
    spine.set_color('#333333')
ax3.legend(fontsize=7, facecolor='#222222', labelcolor='white')

# Panel 4: Score heatmap
ax4 = fig.add_subplot(gs_main[1, 0])
ax4.set_facecolor('#111111')
score_matrix = np.array([
    [mean_score(expr[subtype_idx[st]], gs_indices[gs]).mean()
     for gs in ['Checkpoint', 'MHC_I', 'MHC_II', 'T_Cell', 'NK', 'Exclusion']]
    for st in st_order
])
score_norm = (score_matrix - score_matrix.min(axis=0)) / (score_matrix.max(axis=0) - score_matrix.min(axis=0) + 1e-6)
im = ax4.imshow(score_norm, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
ax4.set_xticks(range(6))
ax4.set_xticklabels(['Checkpoint', 'MHC-I', 'MHC-II', 'T Cell', 'NK', 'Exclusion'],
                    rotation=45, ha='right', fontsize=8, color='white')
ax4.set_yticks(range(4))
ax4.set_yticklabels([st[:10] for st in st_order], color='white', fontsize=8)
ax4.set_title('Immune Score Heatmap', color='white', fontsize=10, fontweight='bold')
plt.colorbar(im, ax=ax4, fraction=0.046, pad=0.04).ax.yaxis.set_tick_params(color='white', labelcolor='white')

# Panel 5: Evasion classification pie
ax5 = fig.add_subplot(gs_main[1, 1])
ax5.set_facecolor('#111111')
ec_counts = {ec: (evasion_class == ec).sum() for ec in ['Desert', 'Excluded', 'Checkpoint', 'Inflamed', 'Mixed']}
ec_colors = ['#607D8B', '#FF9800', '#E91E63', '#4CAF50', '#9E9E9E']
wedges, texts, autotexts = ax5.pie(
    ec_counts.values(), labels=ec_counts.keys(),
    colors=ec_colors, autopct='%1.0f%%', startangle=90,
    textprops={'color': 'white', 'fontsize': 8}
)
for at in autotexts:
    at.set_color('black')
    at.set_fontsize(7)
ax5.set_title('Evasion Classification', color='white', fontsize=10, fontweight='bold')

# Panel 6: ICI response score
ax6 = fig.add_subplot(gs_main[1, 2])
ax6.set_facecolor('#111111')
ax6.scatter(checkpoint_score, ici_score, c=ct_colors, s=8, alpha=0.6)
ax6.axhline(y=np.percentile(ici_score, 75), color='yellow', linestyle='--', linewidth=0.8, label='Responder threshold')
ax6.set_xlabel('Checkpoint Score', color='white', fontsize=9)
ax6.set_ylabel('ICI Response Score', color='white', fontsize=9)
ax6.set_title(f'ICI Response Prediction\n({ici_responder.sum()} predicted responders)', color='white', fontsize=10, fontweight='bold')
ax6.tick_params(colors='white', labelsize=7)
for spine in ax6.spines.values():
    spine.set_color('#333333')
ax6.legend(fontsize=7, facecolor='#222222', labelcolor='white')

# Panel 7: MHC-I loss
ax7 = fig.add_subplot(gs_main[2, 0])
ax7.set_facecolor('#111111')
ax7.scatter(b2m_expr, hlaa_expr, c=np.where(mhc1_loss, '#FF5722', '#2196F3'), s=8, alpha=0.6)
ax7.axvline(x=np.percentile(b2m_expr, 25), color='yellow', linestyle='--', linewidth=0.8)
ax7.axhline(y=np.percentile(hlaa_expr, 25), color='yellow', linestyle='--', linewidth=0.8)
ax7.set_xlabel('B2M expression', color='white', fontsize=9)
ax7.set_ylabel('HLA-A expression', color='white', fontsize=9)
ax7.set_title(f'MHC-I Loss ({mhc1_loss.sum()} tumors)', color='white', fontsize=10, fontweight='bold')
ax7.tick_params(colors='white', labelsize=7)
for spine in ax7.spines.values():
    spine.set_color('#333333')

# Panel 8: Exclusion mechanisms
ax8 = fig.add_subplot(gs_main[2, 1])
ax8.set_facecolor('#111111')
excl_counts = {ec: (exclusion_class == ec).sum() for ec in ['TGFb+VEGF', 'TGFb-driven', 'VEGF-driven', 'IDO1-driven', 'None']}
excl_colors = ['#9C27B0', '#FF5722', '#2196F3', '#FF9800', '#607D8B']
bars = ax8.barh(list(excl_counts.keys()), list(excl_counts.values()), color=excl_colors, alpha=0.85)
ax8.set_xlabel('Tumor Count', color='white', fontsize=9)
ax8.set_title('T Cell Exclusion Mechanisms', color='white', fontsize=10, fontweight='bold')
ax8.tick_params(colors='white', labelsize=8)
for spine in ax8.spines.values():
    spine.set_color('#333333')

# Panel 9: Summary
ax9 = fig.add_subplot(gs_main[2, 2])
ax9.set_facecolor('#111111')
ax9.axis('off')
summary = [
    "ImmuneEvasionEngine v1.0",
    "",
    f"Tumors analyzed: {n_tumors}",
    f"Genes profiled: {N_GENES}",
    "",
    f"TMB-high: {tmb_high.sum()} ({100*tmb_high.mean():.0f}%)",
    f"MMR-deficient: {mmr_deficient.sum()} ({100*mmr_deficient.mean():.0f}%)",
    f"MHC-I loss: {mhc1_loss.sum()} ({100*mhc1_loss.mean():.0f}%)",
    "",
    f"Evasion classes:",
    f"  Desert: {ec_counts['Desert']}",
    f"  Excluded: {ec_counts['Excluded']}",
    f"  Checkpoint: {ec_counts['Checkpoint']}",
    f"  Inflamed: {ec_counts['Inflamed']}",
    "",
    f"ICI responders: {ici_responder.sum()} ({100*ici_responder.mean():.0f}%)",
]
for i, line in enumerate(summary):
    color = '#E9ED4C' if i == 0 else 'white'
    ax9.text(0.05, 0.97 - i * 0.058, line, transform=ax9.transAxes,
             color=color, fontsize=8.5, va='top',
             fontweight='bold' if i == 0 else 'normal')

fig.suptitle('ImmuneEvasionEngine: Tumor Immune Evasion Analysis Dashboard',
             color='white', fontsize=14, fontweight='bold', y=0.98)

plt.savefig('/workspace/immune_evasion_dashboard.png', dpi=150, bbox_inches='tight',
            facecolor='#0a0a0a')
plt.close()
print("  Dashboard saved.")

print("\n" + "=" * 60)
print("ImmuneEvasionEngine COMPLETE")
print(f"  Tumors: {n_tumors} | Genes: {N_GENES}")
print(f"  TMB-high: {tmb_high.sum()} ({100*tmb_high.mean():.1f}%)")
print(f"  MHC-I loss: {mhc1_loss.sum()} ({100*mhc1_loss.mean():.1f}%)")
print(f"  ICI predicted responders: {ici_responder.sum()}")
print(f"  Top exclusion: TGFb+VEGF ({excl_counts['TGFb+VEGF']} tumors)")
print("=" * 60)
