"""
============================================================================
PHASE VII: CROSS-SPECIES HUMAN GBM COHORT VALIDATION (Python)
============================================================================
Project: Perturbation-Guided Ensemble Machine Learning Framework for
         Glioblastoma Regulatory Network Discovery
============================================================================
Methods Implemented:
- Automated retrieval of public TCGA-GBM (UCSC Xena) and CGGA (mRNAseq_693,
  mRNAseq_325, CGGA_RNAseq_Control_20) transcriptomic & clinical datasets
- Mouse-to-human ortholog mapping for Tier 1 (CRISPR-direct) and Tier 2
  (consensus DAG) regulatory interactions
- Cross-species co-expression conservation vs. 3,000 random background pairs
- Differential expression (GBM vs. non-tumor brain, primary vs. recurrent GBM),
  WHO grade II-IV escalation, and TCGA molecular subtype stratification
- Publication figure generation (Figure 13 and Figure 14 when survival outputs
  from Phase VII-B are present)
============================================================================
"""

# --- PHASE VII START ---

import os
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import requests
from scipy import stats
from statsmodels.stats.multitest import multipletests

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.linewidth"] = 1.1

# Dynamic Directory Resolution for Cross-Platform Portability
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))

OUTPUT_PATH = os.environ.get(
    "GBM_OUTPUT_PATH",
    os.path.join(REPO_ROOT, "outputs") if os.path.exists(os.path.join(REPO_ROOT, "outputs"))
    else os.path.join(SCRIPT_DIR, "outputs"),
)
DATA_PATH = os.environ.get(
    "GBM_DATA_PATH",
    os.path.join(REPO_ROOT, "Dataset") if os.path.exists(os.path.join(REPO_ROOT, "Dataset"))
    else os.path.join(SCRIPT_DIR, "Dataset"),
)

HUMAN_DATA_PATH = os.path.join(DATA_PATH, "human_cohorts")
PHASE3_PATH = os.path.join(OUTPUT_PATH, "phase3")
PHASE4_PATH = os.path.join(OUTPUT_PATH, "phase4")
PHASE5_PATH = os.path.join(OUTPUT_PATH, "phase5")
PHASE7_PATH = os.path.join(OUTPUT_PATH, "phase7_human_validation")
FIGURE_PATH = os.path.join(OUTPUT_PATH, "figures", "phase7")

os.makedirs(HUMAN_DATA_PATH, exist_ok=True)
os.makedirs(PHASE7_PATH, exist_ok=True)
os.makedirs(FIGURE_PATH, exist_ok=True)

GENES = ["EEF1A1", "PSMB8", "FLT1", "VIM", "CENPA", "HSPH1", "NR4A1", "JUNB", "AKR1B1", "SP110"]
ROLES = {
    "EEF1A1": "Candidate Hub #1",
    "PSMB8": "Candidate Hub #2",
    "FLT1": "Candidate Hub #3",
    "VIM": "Candidate Hub #4",
    "CENPA": "Candidate Hub #5",
    "HSPH1": "RT-Gained Regulator (#1)",
    "NR4A1": "RT-Gained Regulator (#2)",
    "JUNB": "RT-Gained Regulator (#3)",
    "AKR1B1": "RT-Lost Regulator (#1)",
    "SP110": "RT-Lost Regulator (#2)",
}

# 7.1 Download Public TCGA-GBM & CGGA Datasets if Not Present
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "http://www.cgga.org.cn/download.jsp"}
DIRECT_FILES = {
    "TCGA_GBM_HiSeqV2.gz": "https://tcga.xenahubs.net/download/TCGA.GBM.sampleMap/HiSeqV2.gz",
    "TCGA_GBM_clinicalMatrix.tsv": "https://tcga.xenahubs.net/download/TCGA.GBM.sampleMap/GBM_clinicalMatrix",
    "TCGA_GBM_survival.txt": "https://tcga.xenahubs.net/download/survival/GBM_survival.txt",
}
ZIP_FILES = {
    "CGGA_693_clinical.zip": "http://www.cgga.org.cn/download?file=download/20200506/CGGA.mRNAseq_693_clinical.20200506.txt.zip&type=mRNAseq_693_clinical&time=20200506",
    "CGGA_693_expr.zip": "http://www.cgga.org.cn/download?file=download/20200506/CGGA.mRNAseq_693.RSEM-genes.20200506.txt.zip&type=mRNAseq_693&time=20200506",
    "CGGA_325_clinical.zip": "http://www.cgga.org.cn/download?file=download/20200506/CGGA.mRNAseq_325_clinical.20200506.txt.zip&type=mRNAseq_325_clinical&time=20200506",
    "CGGA_325_expr.zip": "http://www.cgga.org.cn/download?file=download/20200506/CGGA.mRNAseq_325.RSEM-genes.20200506.txt.zip&type=mRNAseq_325&time=20200506",
    "CGGA_Control_20.zip": "http://www.cgga.org.cn/download?file=download/20200614/CGGA_RNAseq_Control_20.txt.zip&type=CGGA_RNAseq_Control_20&time=20200614",
}

def fetch_range(idx, url, start, end):
    h = dict(HEADERS)
    h["Range"] = f"bytes={start}-{end}"
    for attempt in range(10):
        try:
            r = requests.get(url, headers=h, timeout=(15, 60))
            if r.status_code in (200, 206) and len(r.content) == (end - start + 1):
                return idx, r.content
        except Exception:
            pass
    raise RuntimeError(f"Download chunk failed: {url} [{start}-{end}]")

def ensure_human_cohorts():
    for fname, url in DIRECT_FILES.items():
        dst = os.path.join(HUMAN_DATA_PATH, fname)
        if not os.path.exists(dst) or os.path.getsize(dst) < 1024:
            print(f"[GET] {fname} ...")
            r = requests.get(url, headers=HEADERS, stream=True, timeout=180)
            r.raise_for_status()
            with open(dst, "wb") as f:
                for ch in r.iter_content(65536):
                    if ch:
                        f.write(ch)

    for zname, url in ZIP_FILES.items():
        dst = os.path.join(HUMAN_DATA_PATH, zname)
        if os.path.exists(dst) and os.path.getsize(dst) > 1024:
            continue
        r = requests.get(url, headers=HEADERS, stream=True, timeout=20)
        r.raise_for_status()
        size = int(r.headers.get("Content-Length", "0"))
        r.close()
        if size < 512_000:
            data = requests.get(url, headers=HEADERS, timeout=60).content
            with open(dst, "wb") as f:
                f.write(data)
        else:
            chunk_size = 512 * 1024
            ranges = []
            pos, idx = 0, 0
            while pos < size:
                end = min(pos + chunk_size - 1, size - 1)
                ranges.append((idx, pos, end))
                pos = end + 1
                idx += 1
            parts = [None] * len(ranges)
            with ThreadPoolExecutor(max_workers=12) as ex:
                for ci, data in [f.result() for f in as_completed([ex.submit(fetch_range, i, url, s, e) for i, s, e in ranges])]:
                    parts[ci] = data
            with open(dst, "wb") as f:
                for p in parts:
                    f.write(p)
        with zipfile.ZipFile(dst, "r") as zf:
            for member in zf.namelist():
                if not os.path.basename(member).startswith("._"):
                    zf.extract(member, HUMAN_DATA_PATH)

ensure_human_cohorts()

# 7.2 Load Murine Edges & Human Transcriptomic Cohorts
t1_df = pd.read_csv(os.path.join(PHASE3_PATH, "edges_rci.csv"))
t2_df = pd.read_csv(os.path.join(PHASE4_PATH, "phase4_final_disease_GRN.csv"))
p5_df = pd.read_csv(os.path.join(PHASE5_PATH, "node_condition_stats.csv"))
mouse_hvg = [g.upper() for g in p5_df["Gene"].dropna().tolist()]

tcga_expr = pd.read_csv(os.path.join(HUMAN_DATA_PATH, "TCGA_GBM_HiSeqV2.gz"), sep="\t", compression="gzip", index_col=0)
tcga_expr.index = tcga_expr.index.str.upper()
tcga_clin = pd.read_csv(os.path.join(HUMAN_DATA_PATH, "TCGA_GBM_clinicalMatrix.tsv"), sep="\t", low_memory=False)
tcga_prim = tcga_clin[(tcga_clin["sample_type"] == "Primary Tumor") & (tcga_clin["sampleID"].isin(tcga_expr.columns))]["sampleID"].tolist()
tcga_norm = tcga_clin[(tcga_clin["sample_type"] == "Solid Tissue Normal") & (tcga_clin["sampleID"].isin(tcga_expr.columns))]["sampleID"].tolist()

cgga693_c = pd.read_csv(os.path.join(HUMAN_DATA_PATH, "CGGA.mRNAseq_693_clinical.20200506.txt"), sep="\t")
cgga693_e = pd.read_csv(os.path.join(HUMAN_DATA_PATH, "CGGA.mRNAseq_693.RSEM-genes.20200506.txt"), sep="\t", index_col=0)
cgga693_e = np.log2(cgga693_e.groupby(cgga693_e.index.str.upper()).mean() + 1.0)
cgga693_gbm = [x for x in cgga693_c[cgga693_c["Histology"].fillna("").str.contains("GBM", case=False) | (cgga693_c["Grade"] == "WHO IV")]["CGGA_ID"] if x in cgga693_e.columns]

cgga325_c = pd.read_csv(os.path.join(HUMAN_DATA_PATH, "CGGA.mRNAseq_325_clinical.20200506.txt"), sep="\t")
cgga325_e = pd.read_csv(os.path.join(HUMAN_DATA_PATH, "CGGA.mRNAseq_325.RSEM-genes.20200506.txt"), sep="\t", index_col=0)
cgga325_e = np.log2(cgga325_e.groupby(cgga325_e.index.str.upper()).mean() + 1.0)
cgga325_gbm = [x for x in cgga325_c[cgga325_c["Histology"].fillna("").str.contains("GBM", case=False) | (cgga325_c["Grade"] == "WHO IV")]["CGGA_ID"] if x in cgga325_e.columns]

ctrl20 = pd.read_csv(os.path.join(HUMAN_DATA_PATH, "CGGA_RNAseq_Control_20.txt"), sep="\t", index_col=0)
ctrl20 = np.log2(ctrl20.groupby(ctrl20.index.str.upper()).mean() + 1.0)

# 7.3 Cross-Species Edge Conservation Evaluation
edge_summary_rows, edge_detail_rows = [], []
rng = np.random.default_rng(42)

for cohort_name, mat, ids in [
    ("TCGA-GBM", tcga_expr, tcga_prim),
    ("CGGA-693", cgga693_e, cgga693_gbm),
    ("CGGA-325", cgga325_e, cgga325_gbm),
]:
    sub = mat[ids]
    u500 = [g for g in mouse_hvg if g in sub.index]
    rand_abs = np.array([abs(stats.pearsonr(sub.loc[a], sub.loc[b])[0])
                         for a, b in (rng.choice(u500, size=2, replace=False) for _ in range(3000))])
    for r_val in rand_abs:
        edge_detail_rows.append({"Cohort": cohort_name, "Group": "Random Null", "abs_r": r_val})

    tier_arrays = {}
    for tier_name, df_edges in [("Tier 1 (CRISPR Direct)", t1_df), ("Tier 2 (Consensus DAG)", t2_df)]:
        pairs = [(str(r.iloc[0]).upper(), str(r.iloc[1]).upper()) for _, r in df_edges.iterrows()]
        pairs = [(s, t) for s, t in pairs if s in sub.index and t in sub.index and s != t]
        corrs = [stats.pearsonr(sub.loc[s], sub.loc[t]) for s, t in pairs]
        rs = np.array([abs(c[0]) for c in corrs])
        ps = np.array([c[1] for c in corrs])
        tier_arrays[tier_name] = rs
        for rv in rs:
            edge_detail_rows.append({"Cohort": cohort_name, "Group": tier_name, "abs_r": rv})
        _, p_vs_rand = stats.mannwhitneyu(rs, rand_abs, alternative="greater")
        edge_summary_rows.append({
            "Cohort": cohort_name,
            "Sample_N": len(ids),
            "Tier": tier_name,
            "Mapped_Edges": len(pairs),
            "Total_Murine_Edges": len(df_edges),
            "Mean_Abs_R": round(float(rs.mean()), 4),
            "Median_Abs_R": round(float(np.median(rs)), 4),
            "Pct_Significant_p05": round(float(np.mean(ps < 0.05) * 100), 2),
            "Pct_AbsR_gt_025": round(float(np.mean(rs > 0.25) * 100), 2),
            "Null_Mean_Abs_R": round(float(rand_abs.mean()), 4),
            "MWU_vs_Null_p": float(p_vs_rand),
        })
    _, p_t2_vs_t1 = stats.mannwhitneyu(tier_arrays["Tier 2 (Consensus DAG)"], tier_arrays["Tier 1 (CRISPR Direct)"], alternative="greater")
    edge_summary_rows.append({
        "Cohort": cohort_name,
        "Sample_N": len(ids),
        "Tier": "Tier 2 vs Tier 1 Comparison",
        "Mapped_Edges": len(tier_arrays["Tier 2 (Consensus DAG)"]),
        "Total_Murine_Edges": len(tier_arrays["Tier 1 (CRISPR Direct)"]),
        "Mean_Abs_R": round(float(tier_arrays["Tier 2 (Consensus DAG)"].mean() - tier_arrays["Tier 1 (CRISPR Direct)"].mean()), 4),
        "Median_Abs_R": round(float(np.median(tier_arrays["Tier 2 (Consensus DAG)"]) - np.median(tier_arrays["Tier 1 (CRISPR Direct)"])), 4),
        "Pct_Significant_p05": np.nan,
        "Pct_AbsR_gt_025": np.nan,
        "Null_Mean_Abs_R": np.nan,
        "MWU_vs_Null_p": float(p_t2_vs_t1),
    })

edge_sum_df = pd.DataFrame(edge_summary_rows)
edge_dist_df = pd.DataFrame(edge_detail_rows)
edge_sum_df.to_csv(os.path.join(PHASE7_PATH, "Table_Human_Edge_Conservation_Summary.csv"), index=False)
edge_dist_df.to_csv(os.path.join(PHASE7_PATH, "Human_Edge_Conservation_Distributions.csv"), index=False)

# 7.4 Differential Expression, WHO Grade Progression, Subtypes & Recurrence
de_rows = []
for cohort_name, gbm_mat, gbm_ids, norm_mat, norm_ids in [
    ("TCGA-GBM", tcga_expr, tcga_prim, tcga_expr, tcga_norm),
    ("CGGA-693", cgga693_e, cgga693_gbm, ctrl20, list(ctrl20.columns)),
    ("CGGA-325", cgga325_e, cgga325_gbm, ctrl20, list(ctrl20.columns)),
]:
    pvals, tmp = [], []
    for g in GENES:
        x_tum = gbm_mat.loc[g, gbm_ids].dropna().values
        x_nrm = norm_mat.loc[g, norm_ids].dropna().values
        _, p = stats.mannwhitneyu(x_tum, x_nrm)
        pvals.append(p)
        tmp.append({
            "Cohort": cohort_name, "Gene": g, "Role": ROLES[g],
            "N_GBM": len(x_tum), "N_Normal": len(x_nrm),
            "GBM_Mean": round(float(np.mean(x_tum)), 3),
            "Normal_Mean": round(float(np.mean(x_nrm)), 3),
            "Log2FC_Diff": round(float(np.mean(x_tum) - np.mean(x_nrm)), 3),
            "P_Value": float(p),
        })
    _, fdr, _, _ = multipletests(pvals, method="fdr_bh")
    for row, q in zip(tmp, fdr):
        row["FDR_BH"] = float(q)
        de_rows.append(row)
tvn_df = pd.DataFrame(de_rows)
tvn_df.to_csv(os.path.join(PHASE7_PATH, "Table_Human_Tumor_vs_Normal.csv"), index=False)

prog_rows = []
tcga_sub_df = tcga_expr.loc[GENES, tcga_prim].T
tcga_sub_df["sampleID"] = tcga_sub_df.index
tcga_sub_df = tcga_sub_df.merge(tcga_clin[["sampleID", "GeneExp_Subtype"]], on="sampleID").dropna(subset=["GeneExp_Subtype"])
p_sub = []
for g in GENES:
    grps = [grp[g].values for _, grp in tcga_sub_df.groupby("GeneExp_Subtype")]
    h, p = stats.kruskal(*grps)
    p_sub.append(p)
    prog_rows.append({
        "Analysis": "TCGA-GBM Subtype", "Gene": g, "Statistic_H_or_U": round(float(h), 2),
        "P_Value": float(p), "Detail": str(tcga_sub_df.groupby("GeneExp_Subtype")[g].mean().round(2).to_dict()),
    })
for i, q in enumerate(multipletests(p_sub, method="fdr_bh")[1]):
    prog_rows[i]["FDR_BH"] = float(q)

for cname, c_df, e_mat in [("CGGA-693 Grade II-IV", cgga693_c, cgga693_e), ("CGGA-325 Grade II-IV", cgga325_c, cgga325_e)]:
    valid = c_df[c_df["CGGA_ID"].isin(e_mat.columns) & c_df["Grade"].isin(["WHO II", "WHO III", "WHO IV"])]
    p_g, start_idx = [], len(prog_rows)
    for g in GENES:
        grps = [e_mat.loc[g, valid[valid["Grade"] == gr]["CGGA_ID"]].values for gr in ["WHO II", "WHO III", "WHO IV"]]
        h, p = stats.kruskal(*grps)
        p_g.append(p)
        prog_rows.append({
            "Analysis": cname, "Gene": g, "Statistic_H_or_U": round(float(h), 2),
            "P_Value": float(p), "Detail": str({gr: round(float(e_mat.loc[g, valid[valid["Grade"] == gr]["CGGA_ID"]].mean()), 2) for gr in ["WHO II", "WHO III", "WHO IV"]}),
        })
    for i, q in enumerate(multipletests(p_g, method="fdr_bh")[1]):
        prog_rows[start_idx + i]["FDR_BH"] = float(q)

p_ids = [x for x in cgga693_c[cgga693_c["Histology"] == "GBM"]["CGGA_ID"] if x in cgga693_e.columns]
r_ids = [x for x in cgga693_c[cgga693_c["Histology"] == "rGBM"]["CGGA_ID"] if x in cgga693_e.columns]
p_rec, start_idx = [], len(prog_rows)
for g in GENES:
    x1, x2 = cgga693_e.loc[g, p_ids].values, cgga693_e.loc[g, r_ids].values
    _, p = stats.mannwhitneyu(x1, x2)
    p_rec.append(p)
    prog_rows.append({
        "Analysis": "CGGA-693 Primary vs Recurrent GBM", "Gene": g,
        "Statistic_H_or_U": round(float(x2.mean() - x1.mean()), 3), "P_Value": float(p),
        "Detail": f"Prim={x1.mean():.3f} (n={len(x1)}) vs Rec={x2.mean():.3f} (n={len(x2)})",
    })
for i, q in enumerate(multipletests(p_rec, method="fdr_bh")[1]):
    prog_rows[start_idx + i]["FDR_BH"] = float(q)

prog_df = pd.DataFrame(prog_rows)
prog_df.to_csv(os.path.join(PHASE7_PATH, "Table_Human_Progression_and_Recurrence.csv"), index=False)

# 7.5 Generate Figure 13 (Cross-Species Conservation, Expression, Grade & Subtype)
fig = plt.figure(figsize=(15.5, 10.2), dpi=300)
gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.05], width_ratios=[1.15, 1.0], wspace=0.28, hspace=0.34)

ax_a = fig.add_subplot(gs[0, 0])
cohorts = ["TCGA-GBM\n(n = 154)", "CGGA-693\n(n = 249)", "CGGA-325\n(n = 139)"]
cohort_keys = ["TCGA-GBM", "CGGA-693", "CGGA-325"]
groups = ["Random Null", "Tier 1 (CRISPR Direct)", "Tier 2 (Consensus DAG)"]
colors = ["#999999", "#0072B2", "#1B9E77"]
positions, box_data, box_colors = [], [], []
for ci, ck in enumerate(cohort_keys):
    for gi, grp in enumerate(groups):
        positions.append(ci * 4.0 + gi * 0.95)
        box_data.append(edge_dist_df[(edge_dist_df["Cohort"] == ck) & (edge_dist_df["Group"] == grp)]["abs_r"].values)
        box_colors.append(colors[gi])

vp = ax_a.violinplot(box_data, positions=positions, widths=0.78, showmeans=False, showmedians=False, showextrema=False)
for body, col in zip(vp["bodies"], box_colors):
    body.set_facecolor(col); body.set_alpha(0.32); body.set_edgecolor(col); body.set_linewidth(0.9)
bp = ax_a.boxplot(box_data, positions=positions, widths=0.34, patch_artist=True, showfliers=False,
                  medianprops=dict(color="black", linewidth=1.6))
for patch, col in zip(bp["boxes"], box_colors):
    patch.set_facecolor(col); patch.set_alpha(0.85); patch.set_edgecolor("black")
for ci, ck in enumerate(cohort_keys):
    base = ci * 4.0
    p_t2 = edge_sum_df[(edge_sum_df["Cohort"] == ck) & (edge_sum_df["Tier"] == "Tier 2 (Consensus DAG)")]["MWU_vs_Null_p"].values[0]
    m_t2 = edge_sum_df[(edge_sum_df["Cohort"] == ck) & (edge_sum_df["Tier"] == "Tier 2 (Consensus DAG)")]["Mean_Abs_R"].values[0]
    ax_a.plot([base, base, base + 1.9, base + 1.9], [1.02, 1.04, 1.04, 1.02], color="black", lw=1.0)
    ax_a.text(base + 0.95, 1.055, f"*** (P={p_t2:.1e})", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax_a.text(base + 1.9, 1.005, f"μ={m_t2:.2f}", ha="center", va="top", fontsize=7.4, color="#11664C", fontweight="bold")
ax_a.set_xticks([ci * 4.0 + 0.95 for ci in range(3)]); ax_a.set_xticklabels(cohorts, fontsize=10, fontweight="bold")
ax_a.set_ylabel("Human Co-expression Strength |r|", fontsize=10.5, fontweight="bold")
ax_a.set_ylim(-0.04, 1.18); ax_a.axhline(0.25, color="#666666", linestyle="--", lw=0.9, alpha=0.7)
ax_a.legend([plt.Rectangle((0, 0), 1, 1, facecolor=c, alpha=0.85, edgecolor="black") for c in colors],
            ["Random Null (n=3,000)", "Tier 1 CRISPR Direct", "Tier 2 Consensus DAG"], loc="lower right", frameon=True, fontsize=8.1)
ax_a.set_title("Cross-Species Regulatory Edge Conservation", fontsize=11.5, fontweight="bold", pad=10)
ax_a.text(-0.11, 1.08, "A", transform=ax_a.transAxes, fontsize=15, fontweight="bold")

ax_b = fig.add_subplot(gs[0, 1])
for xi, co in enumerate(cohort_keys):
    for yi, g in enumerate(GENES[::-1]):
        row = tvn_df[(tvn_df["Cohort"] == co) & (tvn_df["Gene"] == g)].iloc[0]
        fc, fdr = float(row["Log2FC_Diff"]), max(float(row["FDR_BH"]), 1e-12)
        sig = fdr < 0.05
        ax_b.scatter(xi, yi, s=55 + min(-np.log10(fdr), 10.0) * 36, c=[fc], cmap="RdBu_r", vmin=-3.5, vmax=3.5,
                     edgecolors="black" if sig else "#BBBBBB", linewidths=1.5 if sig else 0.7)
        if sig:
            ax_b.text(xi, yi, "*", ha="center", va="center", color="black" if abs(fc) < 2.2 else "white", fontsize=11, fontweight="bold")
sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(vmin=-3.5, vmax=3.5)); sm.set_array([])
fig.colorbar(sm, ax=ax_b, fraction=0.045, pad=0.03).set_label(r"$\Delta \log_2$ Expr (GBM - Normal)", fontsize=9, fontweight="bold")
ax_b.set_xticks(range(3)); ax_b.set_xticklabels(["TCGA-GBM\n(154 vs 5)", "CGGA-693\n(249 vs 20)", "CGGA-325\n(139 vs 20)"], fontsize=9.5, fontweight="bold")
ax_b.set_yticks(range(len(GENES))); ax_b.set_yticklabels(GENES[::-1], fontsize=9.5, fontweight="bold", fontstyle="italic")
ax_b.set_xlim(-0.55, 2.95); ax_b.set_ylim(-0.6, len(GENES) - 0.35); ax_b.axhline(4.5, color="#888888", ls=":", lw=1.1)
ax_b.set_title("Human GBM vs. Non-Tumor Brain (* FDR < 0.05)", fontsize=11.5, fontweight="bold", pad=10)
ax_b.text(-0.16, 1.08, "B", transform=ax_b.transAxes, fontsize=15, fontweight="bold")

ax_c = fig.add_subplot(gs[1, 0])
valid693 = cgga693_c[cgga693_c["CGGA_ID"].isin(cgga693_e.columns) & cgga693_c["Grade"].isin(["WHO II", "WHO III", "WHO IV"])]
g_cols = ["#56B4E9", "#E69F00", "#D55E00"]
pos_c, data_c, col_c = [], [], []
for gi, gene in enumerate(["VIM", "CENPA", "PSMB8", "JUNB"]):
    for ki, gr in enumerate(["WHO II", "WHO III", "WHO IV"]):
        pos_c.append(gi * 3.8 + ki * 0.95)
        data_c.append(cgga693_e.loc[gene, valid693[valid693["Grade"] == gr]["CGGA_ID"]].dropna().values)
        col_c.append(g_cols[ki])
bpc = ax_c.boxplot(data_c, positions=pos_c, widths=0.72, patch_artist=True, showfliers=False, medianprops=dict(color="black", lw=1.5))
for patch, col in zip(bpc["boxes"], col_c):
    patch.set_facecolor(col); patch.set_alpha(0.85); patch.set_edgecolor("black")
ax_c.set_xticks([gi * 3.8 + 0.95 for gi in range(4)]); ax_c.set_xticklabels(["VIM", "CENPA", "PSMB8", "JUNB"], fontsize=10.5, fontweight="bold", fontstyle="italic")
ax_c.set_ylabel(r"Expression ($\log_2$[RSEM + 1])", fontsize=10.5, fontweight="bold"); ax_c.set_ylim(-0.4, 14.5)
ax_c.set_title("WHO Grade Escalation in CGGA-693 (n = 692)", fontsize=11.5, fontweight="bold", pad=10)
ax_c.text(-0.11, 1.06, "C", transform=ax_c.transAxes, fontsize=15, fontweight="bold")

ax_d = fig.add_subplot(gs[1, 1])
tcga_typed = tcga_clin[(tcga_clin["sample_type"] == "Primary Tumor") & (tcga_clin["sampleID"].isin(tcga_expr.columns))].dropna(subset=["GeneExp_Subtype"])
s_cols = ["#009E73", "#56B4E9", "#CC79A7", "#D55E00"]
pos_d, data_d, col_d = [], [], []
for gi, gene in enumerate(["VIM", "PSMB8", "JUNB", "SP110"]):
    for ki, st in enumerate(["Proneural", "Neural", "Classical", "Mesenchymal"]):
        pos_d.append(gi * 4.8 + ki * 0.95)
        data_d.append(tcga_expr.loc[gene, tcga_typed[tcga_typed["GeneExp_Subtype"] == st]["sampleID"]].dropna().values)
        col_d.append(s_cols[ki])
bpd = ax_d.boxplot(data_d, positions=pos_d, widths=0.72, patch_artist=True, showfliers=False, medianprops=dict(color="black", lw=1.5))
for patch, col in zip(bpd["boxes"], col_d):
    patch.set_facecolor(col); patch.set_alpha(0.85); patch.set_edgecolor("black")
ax_d.set_xticks([gi * 4.8 + 1.425 for gi in range(4)]); ax_d.set_xticklabels(["VIM", "PSMB8", "JUNB", "SP110"], fontsize=10.5, fontweight="bold", fontstyle="italic")
ax_d.set_ylabel(r"TCGA-GBM Expression ($\log_2$ Norm)", fontsize=10.5, fontweight="bold"); ax_d.set_ylim(6.0, 19.2)
ax_d.set_title("TCGA-GBM Transcriptional Subtype Stratification", fontsize=11.5, fontweight="bold", pad=10)
ax_d.text(-0.16, 1.06, "D", transform=ax_d.transAxes, fontsize=15, fontweight="bold")

fig.savefig(os.path.join(FIGURE_PATH, "Figure_13_Human_Conservation.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(FIGURE_PATH, "Figure_13_Human_Conservation.pdf"), bbox_inches="tight")
plt.close(fig)

# 7.6 Generate Figure 14 (Survival Forest, KM & Recurrence) if Phase VII-B Outputs Exist
surv_csv = os.path.join(PHASE7_PATH, "Table_Human_Survival_Summary.csv")
km_csv = os.path.join(PHASE7_PATH, "Human_KM_Curves_Data.csv")
if os.path.exists(surv_csv) and os.path.exists(km_csv):
    surv_df = pd.read_csv(surv_csv)
    km_df = pd.read_csv(km_csv)

    fig14 = plt.figure(figsize=(15.5, 10.6), dpi=300)
    gs14 = gridspec.GridSpec(2, 2, figure=fig14, height_ratios=[1.05, 1.0], width_ratios=[1.15, 1.0], wspace=0.28, hspace=0.36)

    ax14_a = fig14.add_subplot(gs14[0, 0])
    forest_items = [
        ("TCGA-GBM", "All Primary GBM", "EEF1A1", "TCGA-GBM All (n=153) | EEF1A1"),
        ("TCGA-GBM", "Radiotherapy-Treated GBM", "HSPH1", "TCGA-GBM RT+ (n=124) | HSPH1"),
        ("CGGA-693", "All GBM", "VIM", "CGGA-693 All (n=237) | VIM"),
        ("CGGA-693", "Radiotherapy-Treated GBM", "VIM", "CGGA-693 RT+ (n=193) | VIM"),
        ("CGGA-325", "All GBM", "VIM", "CGGA-325 All (n=137) | VIM"),
        ("CGGA-325", "Radiotherapy-Treated GBM", "VIM", "CGGA-325 RT+ (n=100) | VIM"),
        ("CGGA-325", "All GBM", "CENPA", "CGGA-325 All (n=137) | CENPA"),
        ("CGGA-325", "Radiotherapy-Treated GBM", "CENPA", "CGGA-325 RT+ (n=100) | CENPA"),
        ("CGGA-325", "All GBM", "HSPH1", "CGGA-325 All (n=137) | HSPH1"),
        ("CGGA-325", "Radiotherapy-Treated GBM", "AKR1B1", "CGGA-325 RT+ (n=100) | AKR1B1"),
    ][::-1]
    ax14_a.axvline(1.0, color="#666666", linestyle="--", lw=1.1)
    for idx_f, (co, st, gene, lbl) in enumerate(forest_items):
        row = surv_df[(surv_df["Cohort"] == co) & (surv_df["Stratum"] == st) & (surv_df["Gene"] == gene)].iloc[0]
        hr, lo, hi, pv = float(row["HR"]), float(row["CI_Lower"]), float(row["CI_Upper"]), float(row["Cox_P"])
        col = "#D55E00" if hr > 1.0 else "#0072B2"
        ax14_a.errorbar(hr, idx_f, xerr=[[hr - lo], [hi - hr]], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=4, markersize=6.5)
        ax14_a.text(3.38, idx_f, f"{hr:.2f} ({lo:.2f}-{hi:.2f}), P={pv:.3f}", va="center", ha="left", fontsize=8.2)
    ax14_a.set_yticks(np.arange(len(forest_items)))
    ax14_a.set_yticklabels([x[3] for x in forest_items], fontsize=8.8, fontweight="bold")
    ax14_a.set_xlabel("Univariate Cox Hazard Ratio (95% CI)", fontsize=10.5, fontweight="bold")
    ax14_a.set_xlim(0.35, 5.25); ax14_a.set_ylim(-0.6, len(forest_items) + 0.35)
    ax14_a.text(3.38, len(forest_items) - 0.15, "HR (95% CI), Cox P", fontsize=8.5, fontweight="bold", ha="left")
    ax14_a.set_title("Human GBM Overall Survival Associations", fontsize=11.5, fontweight="bold", pad=10)
    ax14_a.text(-0.36, 1.06, "A", transform=ax14_a.transAxes, fontsize=15, fontweight="bold")

    def plot_km_panel(ax_p, label_key, title, p_lr, hr_txt, letter):
        sub_k = km_df[km_df["Label"] == label_key]
        for st_key, (lbl, col, ls) in {"Group=High": ("High (>= median)", "#D55E00", "-"), "Group=Low": ("Low (< median)", "#0072B2", "--")}.items():
            d_k = sub_k[sub_k["strata"] == st_key].sort_values("time")
            ax_p.step(d_k["time"], d_k["surv"], where="post", color=col, ls=ls, lw=2.1, label=f"{lbl} (n={int(d_k['n_risk'].iloc[0])})")
            ax_p.fill_between(d_k["time"], d_k["lower"], d_k["upper"], step="post", color=col, alpha=0.12)
        ax_p.set_xlabel("Overall Survival (Months)", fontsize=10.2, fontweight="bold")
        ax_p.set_ylabel("Survival Probability", fontsize=10.2, fontweight="bold")
        ax_p.set_ylim(-0.02, 1.04); ax_p.set_xlim(0, min(60, sub_k["time"].max() * 1.02))
        ax_p.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.8)
        ax_p.text(0.97, 0.76, f"Log-rank P = {p_lr:.4f}\n{hr_txt}", transform=ax_p.transAxes, ha="right", va="top",
                  fontsize=8.6, fontweight="bold", bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC"))
        ax_p.set_title(title, fontsize=11.2, fontweight="bold", pad=10)
        ax_p.text(-0.14, 1.06, letter, transform=ax_p.transAxes, fontsize=15, fontweight="bold")

    row_h = surv_df[(surv_df["Cohort"] == "TCGA-GBM") & (surv_df["Stratum"] == "Radiotherapy-Treated GBM") & (surv_df["Gene"] == "HSPH1")].iloc[0]
    plot_km_panel(fig14.add_subplot(gs14[0, 1]), "TCGA_RT_HSPH1", "TCGA-GBM Radiotherapy-Treated Cohort: HSPH1 (n = 124)",
                  float(row_h["KM_LogRank_P"]), f"Cox HR = {row_h['HR']:.2f} (P = {row_h['Cox_P']:.4f})\nAdj HR = {row_h['Adj_HR']:.2f} (P = {row_h['Adj_Cox_P']:.4f})", "B")
    row_a = surv_df[(surv_df["Cohort"] == "CGGA-325") & (surv_df["Stratum"] == "Radiotherapy-Treated GBM") & (surv_df["Gene"] == "AKR1B1")].iloc[0]
    plot_km_panel(fig14.add_subplot(gs14[1, 0]), "CGGA325_RT_AKR1B1", "CGGA-325 Radiotherapy-Treated Cohort: AKR1B1 (n = 100)",
                  float(row_a["KM_LogRank_P"]), f"Cox HR = {row_a['HR']:.2f} (P = {row_a['Cox_P']:.4f})\nAdj HR = {row_a['Adj_HR']:.2f} (P = {row_a['Adj_Cox_P']:.4f})", "C")

    ax14_d = fig14.add_subplot(gs14[1, 1])
    rec = prog_df[prog_df["Analysis"] == "CGGA-693 Primary vs Recurrent GBM"].set_index("Gene").loc[
        ["VIM", "NR4A1", "SP110", "JUNB", "AKR1B1", "PSMB8", "HSPH1", "EEF1A1", "FLT1", "CENPA"][::-1]
    ].reset_index()
    cols_d = ["#D55E00" if f < 0.05 else ("#E69F00" if p < 0.055 else "#999999") for f, p in zip(rec["FDR_BH"], rec["P_Value"])]
    ax14_d.barh(np.arange(len(rec)), rec["Statistic_H_or_U"], color=cols_d, edgecolor="black", lw=0.7, height=0.65)
    ax14_d.axvline(0, color="black", lw=0.9)
    for idx_r, r_row in rec.iterrows():
        val, fdr, pv = float(r_row["Statistic_H_or_U"]), float(r_row["FDR_BH"]), float(r_row["P_Value"])
        ax14_d.text(val + 0.018, idx_r, f"FDR={fdr:.3f}" if fdr < 0.05 else f"P={pv:.3f}", va="center", ha="left", fontsize=8.0)
    ax14_d.set_yticks(np.arange(len(rec))); ax14_d.set_yticklabels(rec["Gene"], fontsize=9.5, fontweight="bold", fontstyle="italic")
    ax14_d.set_xlabel(r"$\Delta \log_2$ Expression (Recurrent GBM vs. Primary GBM)", fontsize=10.2, fontweight="bold")
    ax14_d.set_xlim(-0.05, 1.02)
    ax14_d.set_title("CGGA-693 Primary (n=140) vs. Recurrent GBM (n=109)", fontsize=11.2, fontweight="bold", pad=10)
    ax14_d.text(-0.14, 1.06, "D", transform=ax14_d.transAxes, fontsize=15, fontweight="bold")

    fig14.savefig(os.path.join(FIGURE_PATH, "Figure_14_Human_Survival.png"), dpi=300, bbox_inches="tight")
    fig14.savefig(os.path.join(FIGURE_PATH, "Figure_14_Human_Survival.pdf"), bbox_inches="tight")
    plt.close(fig14)

print("[DONE] Phase VII cross-species validation completed cleanly.")
