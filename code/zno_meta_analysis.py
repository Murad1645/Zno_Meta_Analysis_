"""
Validation-aware meta-analysis of literature-derived, single-cation-doped ZnO
photocatalysts for hydrogen evolution  (analysis script, release v1.0.0).

ONE script reproduces every statistic, table and figure of the manuscript and
its Supplementary Information from data/ZnO_dataset_final.csv:

    python zno_meta_analysis.py            (run from the code/ directory)

Outputs
    ../results/results_numbers.json              all statistics quoted in the text
    ../results/effect_sizes.csv                  Table S2 (43 effect sizes)
    ../results/leakage_table.csv                 Table 2  (7 models x 3 schemes)
    ../results/foldwise_cv_table.csv             Table S4 (pooled vs fold-wise R2)
    ../results/baseline_by_reaction_type.csv     Table S5 (control rates per reaction type)
    ../results/study_controls.csv                per-study undoped-control summary
    ../results/loso_pooled_sensitivity.csv       Table S6 (pooled EF, one study removed)
    ../results/within_reaction_cv.csv            Table S7 (validation ladder inside one reaction type)
    ../figures/fig1 ... fig7 (main-text figures) and figS1_prisma.png

Terminology: a "study" is one primary publication. Because several studies share
authors, study identity is a proxy for (not identical to) laboratory identity.
"""
import os, json, warnings
import numpy as np, pandas as pd
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.stats import entropy
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor, HistGradientBoostingRegressor)
from sklearn.linear_model import RidgeCV
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import r2_score, mutual_info_score, normalized_mutual_info_score
warnings.filterwarnings("ignore")
RNG = np.random.default_rng(42); np.random.seed(42)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results"); FIG = os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
df = pd.read_csv(os.path.join(HERE, "..", "data", "ZnO_dataset_final.csv"))

TGT = "H2_Rate_umol_h_g"; CONC = "Doping_Conc_wt_pct"; PID = "Paper_ID"
PER = ["Radius_Mismatch", "Electronegativity_Mismatch", "Charge_Mismatch", "Atomic_Weight"]
EXPN = ["Doping_Conc_wt_pct", "Calcination_Annealing_Temp_C", "Reaction_Temp_C", "Avg_Wavelength_nm", "pH"]
EXPC = ["Reaction_Type", "Synthesis_Group"]
CORE = "Photocatalytic_H2"
R = {}
R["n_rows"] = len(df); R["n_studies"] = int(df[PID].nunique()); R["n_dopants"] = int(df["Dopant"].nunique())

# ------------------------------------------------------------- effect sizes --
# Control = mean undoped rate of the same study AND synthesis route; if the study
# has no synthesis-matched control, the mean undoped rate of the study is used.
undoped = df[df[CONC] == 0]
b1 = undoped.groupby([PID, "Synthesis_Group"])[TGT].mean().rename("b1")
b2 = undoped.groupby(PID)[TGT].mean().rename("b2")
d = df.merge(b1, on=[PID, "Synthesis_Group"], how="left").merge(b2, on=PID, how="left")
d["baseline"] = d["b1"].fillna(d["b2"])
E = d[(d["baseline"].notna()) & (d[CONC] > 0)].copy()
E["EF"] = E[TGT] / E["baseline"]; E["lnRR"] = np.log(E["EF"])
R.update(n_effects=len(E), n_studies_E=int(E[PID].nunique()), n_dopants_E=int(E["Dopant"].nunique()))

# --------------------------------------------------- two-level REML (profile) --
def reml(y, g):
    g = pd.factorize(g)[0]; J = g.max() + 1; n = len(y)
    def parts(lam):
        A = b = ld = 0.0
        for j in range(J):
            m = g == j; nj = m.sum(); w = 1 / (1 + nj * lam); A += nj * w; b += y[m].sum() * w; ld += np.log(1 + nj * lam)
        mu = b / A
        r = sum(((y[g == j] - mu) @ (y[g == j] - mu)) - (lam / (1 + (g == j).sum() * lam)) * ((y[g == j] - mu).sum() ** 2) for j in range(J))
        return A, ld, mu, r
    def nll(lam):
        A, ld, mu, r = parts(lam)
        return .5 * (ld + np.log(A) + (n - 1) * np.log(r / (n - 1)))
    lam = minimize_scalar(nll, bounds=(1e-9, 500), method="bounded").x
    A, ld, mu, r = parts(lam)
    s2 = r / (n - 1); t2 = lam * s2
    return dict(mu=mu, se=np.sqrt(s2 / A), tau2=t2, sigma2=s2, I2=100 * t2 / (t2 + s2))

def pooled(frame):
    M = reml(frame["lnRR"].values, frame[PID].values)
    M["EF"] = np.exp(M["mu"]); M["lo"] = np.exp(M["mu"] - 1.96 * M["se"]); M["hi"] = np.exp(M["mu"] + 1.96 * M["se"])
    M["z"] = M["mu"] / M["se"]; M["p"] = 2 * (1 - stats.norm.cdf(abs(M["z"])))
    return M
M = pooled(E); R["pooled"] = {k: float(v) for k, v in M.items()}

# Sensitivity: pooled estimate with each study removed in turn (Table S6)
rows = []
for s in sorted(E[PID].unique()):
    Ms = pooled(E[E[PID] != s]); dop = E.loc[E[PID] == s, "Dopant"].iloc[0]
    rows.append(dict(Removed_study=int(s), Removed_dopant=dop, k=int((E[PID] != s).sum()),
                     EF=Ms["EF"], lo=Ms["lo"], hi=Ms["hi"], I2=Ms["I2"]))
LOSO_POOL = pd.DataFrame(rows); LOSO_POOL.to_csv(f"{OUT}/loso_pooled_sensitivity.csv", index=False)
R["pooled_loso_range"] = [float(LOSO_POOL["EF"].min()), float(LOSO_POOL["EF"].max())]
R["pooled_loso_ci_lo_min"] = float(LOSO_POOL["lo"].min()); R["pooled_loso_ci_hi_max"] = float(LOSO_POOL["hi"].max())
R["pooled_loso_I2_range"] = [float(LOSO_POOL["I2"].min()), float(LOSO_POOL["I2"].max())]

# ----------------------------------------------- per-dopant cluster bootstrap --
def boot(sub, B=5000):
    ps = sub[PID].unique()
    if len(ps) == 1:
        v = sub["lnRR"].values; bs = [np.mean(RNG.choice(v, len(v), replace=True)) for _ in range(B)]
    else:
        bs = [np.mean([sub.loc[sub[PID] == p, "lnRR"].mean() for p in RNG.choice(ps, len(ps), replace=True)]) for _ in range(B)]
    return np.percentile(bs, [2.5, 97.5])
rows = []
for dop, sub in E.groupby("Dopant"):
    lo, hi = boot(sub)
    rows.append(dict(Dopant=dop, k=len(sub), studies=int(sub[PID].nunique()), EF=np.exp(sub["lnRR"].mean()),
                     lo=np.exp(lo), hi=np.exp(hi), maxEF=sub["EF"].max()))
FOREST = pd.DataFrame(rows).sort_values("EF", ascending=False).reset_index(drop=True)
R["forest"] = FOREST.to_dict("records")

# ---------------------------------------------------- design matrices (X, y) --
def design(frame):
    Xp = frame[PER].astype(float)
    Xe = pd.concat([frame[EXPN].astype(float), pd.get_dummies(frame[EXPC], drop_first=True).astype(float)], axis=1)
    return Xp.fillna(Xp.median()), Xe.fillna(Xe.median())
Xp_all, Xe_all = design(df); X_all = pd.concat([Xp_all, Xe_all], axis=1)
y_abs = np.log10(df[TGT] + 1).values

# ------------------------------------------------ confounding & study effects --
dopant_lab, study_lab = df["Dopant"].values, df[PID].astype(str).values
def H(x):
    _, c = np.unique(x, return_counts=True); return entropy(c / c.sum())
MI = mutual_info_score(dopant_lab, study_lab)
R["U_dopant_given_study"] = float(MI / H(dopant_lab))
R["NMI"] = float(normalized_mutual_info_score(dopant_lab, study_lab))
mat = pd.crosstab(df["Dopant"], df[PID])
R["n_single_study_dopants_all"] = int((mat > 0).sum(axis=1).eq(1).sum())
matE = pd.crosstab(E["Dopant"], E[PID])
R["n_single_study_dopants_E"] = int((matE > 0).sum(axis=1).eq(1).sum())
R["dopants_in_two_studies"] = sorted(mat.index[(mat > 0).sum(axis=1) == 2].tolist())
def eta2(y, g):
    y = np.asarray(y, float); gm = pd.Series(y).groupby(np.asarray(g)).transform("mean").values
    return float(1 - ((y - gm) ** 2).sum() / ((y - y.mean()) ** 2).sum())
R["study_identity_R2_lograte"] = eta2(y_abs, df[PID].values)
R["dopant_identity_R2_lograte"] = eta2(y_abs, df["Dopant"].values)

# --------------------------------------- validation ladder: 7 models x 3 schemes --
MODELS = {
 "Random Forest": RandomForestRegressor(n_estimators=800, random_state=42, n_jobs=-1),
 "Extra Trees": ExtraTreesRegressor(n_estimators=800, random_state=42, n_jobs=-1),
 "Gradient Boosting": GradientBoostingRegressor(random_state=42),
 "Hist. Gradient Boosting": HistGradientBoostingRegressor(random_state=42),
 "Ridge (linear)": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 30))),
 "SVR (RBF)": make_pipeline(StandardScaler(), SVR(C=10, epsilon=0.1)),
 "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)),
}
S_RAND, S_STUDY, S_DOP = "Random 5-fold", "Leave-one-study-out", "Leave-one-dopant-out"
SCH = {S_RAND: dict(cv=KFold(5, shuffle=True, random_state=42), groups=None),
       S_STUDY: dict(cv=LeaveOneGroupOut(), groups=df[PID].values),
       S_DOP: dict(cv=LeaveOneGroupOut(), groups=df["Dopant"].values)}
tab = []; PRED = {}
for mn, mdl in MODELS.items():
    rec = {"Model": mn}
    for sn, kw in SCH.items():
        p = cross_val_predict(mdl, X_all, y_abs, cv=kw["cv"], groups=kw["groups"], n_jobs=-1)
        rec[sn] = r2_score(y_abs, p)
        if mn == "Random Forest": PRED[sn] = p
    rec["Optimism gap (random - study)"] = rec[S_RAND] - rec[S_STUDY]; tab.append(rec)
T = pd.DataFrame(tab); T.to_csv(f"{OUT}/leakage_table.csv", index=False)
GAP = "Optimism gap (random - study)"
R["leakage_table"] = T.to_dict("records")
rf = T[T["Model"] == "Random Forest"].iloc[0]
R["leakage_rf"] = {"random": float(rf[S_RAND]), "study": float(rf[S_STUDY]), "dopant": float(rf[S_DOP])}
R["leakage_mean_gap"] = float(T[GAP].mean())
R["leakage_study_range"] = [float(T[S_STUDY].min()), float(T[S_STUDY].max())]
R["leakage_dopant_range"] = [float(T[S_DOP].min()), float(T[S_DOP].max())]
R["leakage_rand_range"] = [float(T[S_RAND].min()), float(T[S_RAND].max())]

# Fold-wise statistics for the random forest (Table S4)
def foldwise(model, scheme):
    kw = SCH[scheme]; r2s = []
    for tr, te in kw["cv"].split(X_all, y_abs, kw["groups"]):
        if len(te) < 2: continue
        m = type(model)(**model.get_params()); m.fit(X_all.iloc[tr], y_abs[tr])
        r2s.append(r2_score(y_abs[te], m.predict(X_all.iloc[te])))
    return np.array(r2s)
rows = []
for sn in SCH:
    f = foldwise(MODELS["Random Forest"], sn)
    rows.append({"Scheme": sn, "Pooled OOF R2": rf[sn], "Fold-wise mean R2": f.mean(), "Fold-wise median R2": np.median(f),
                 "Fold-wise SD": f.std(ddof=1), "Folds (>=2 points)": len(f)})
FW = pd.DataFrame(rows); FW.to_csv(f"{OUT}/foldwise_cv_table.csv", index=False); R["foldwise"] = FW.to_dict("records")

# Validation ladder inside ONE reaction type (does the optimism survive when every
# held-out study belongs to a reaction type that is also present in training?)
sub = df[df["Reaction_Type"] == CORE]; idx = sub.index.values
Xs, ys, gs = X_all.loc[idx], y_abs[idx], sub[PID].values
rows = []
for mn, mdl in MODELS.items():
    r_rand = r2_score(ys, cross_val_predict(mdl, Xs, ys, cv=KFold(5, shuffle=True, random_state=42), n_jobs=-1))
    r_study = r2_score(ys, cross_val_predict(mdl, Xs, ys, cv=LeaveOneGroupOut(), groups=gs, n_jobs=-1))
    rows.append({"Model": mn, "n": len(idx), "studies": int(len(np.unique(gs))), S_RAND: r_rand, S_STUDY: r_study, "Gap": r_rand - r_study})
WR = pd.DataFrame(rows); WR.to_csv(f"{OUT}/within_reaction_cv.csv", index=False); R["within_reaction_cv"] = WR.to_dict("records")

# ---------------------------------------------------------- commonality analysis --
def r2in(X, y):
    if X.shape[1] == 0: return 0.0
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 30))); m.fit(X, y); return r2_score(y, m.predict(X))
def comm(Xp, Xe, y):
    Rp, Re = r2in(Xp, y), r2in(Xe, y); Rpe = r2in(pd.concat([Xp, Xe], axis=1), y)
    return dict(unique_periodic=Rpe - Re, unique_experimental=Rpe - Rp, shared=Rp + Re - Rpe, total=Rpe)
Xp_E, Xe_E = design(E)
R["comm_abs"] = comm(Xp_all, Xe_all, y_abs); R["comm_ef"] = comm(Xp_E, Xe_E, E["lnRR"].values)

# ------------------------------------------------------------ moderator analysis --
desc = df.groupby("Dopant")[PER].first()
lvl = desc.join(E.groupby("Dopant")["lnRR"].mean().rename("lnRR"), how="inner").dropna()
MOD = []
for c in PER:
    rho, p = stats.spearmanr(lvl[c], lvl["lnRR"]); bs = []
    for _ in range(5000):
        i = RNG.choice(len(lvl), len(lvl), replace=True)
        if len(np.unique(lvl[c].values[i])) < 3: continue
        bs.append(stats.spearmanr(lvl[c].values[i], lvl["lnRR"].values[i])[0])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]); MOD.append(dict(feature=c, rho=rho, p=p, lo=lo, hi=hi))
MOD = pd.DataFrame(MOD).sort_values("rho", ascending=False); R["moderators"] = MOD.to_dict("records")

# ------------------------------------- undoped controls (descriptive, Table S5) --
ctrl = (undoped.groupby(PID).agg(control_mean=(TGT, "mean"), control_min=(TGT, "min"), control_max=(TGT, "max"),
        n_controls=(TGT, "size"), reaction_type=("Reaction_Type", "first"), dopant=("Dopant", "first"))
        .sort_values("control_mean"))
ctrl["doped_mean"] = E.groupby(PID)[TGT].mean()
ctrl.to_csv(f"{OUT}/study_controls.csv")
CE = ctrl.dropna(subset=["doped_mean"])           # the 10 studies with a control and >= 1 doped sample
R["control_min"] = float(CE["control_mean"].min()); R["control_max"] = float(CE["control_mean"].max())
R["control_spread"] = float(R["control_max"] / R["control_min"])
R["doped_min"] = float(CE["doped_mean"].min()); R["doped_max"] = float(CE["doped_mean"].max())
R["doped_spread"] = float(R["doped_max"] / R["doped_min"])
R["control_row_spread"] = float(undoped[TGT].max() / undoped[TGT].min())
rows = []
for rt, s in CE.groupby("reaction_type"):
    e = E[E["Reaction_Type"] == rt]
    rows.append({"Reaction type": rt, "Studies": len(s), "Control min": s["control_mean"].min(), "Control max": s["control_mean"].max(),
                 "Max/min control": s["control_mean"].max() / s["control_mean"].min(),
                 "Doped min": s["doped_mean"].min(), "Doped max": s["doped_mean"].max(),
                 "Effect sizes": len(e), "Geometric-mean EF": float(np.exp(e["lnRR"].mean()))})
BT = pd.DataFrame(rows).sort_values("Studies", ascending=False); BT.to_csv(f"{OUT}/baseline_by_reaction_type.csv", index=False)
R["baseline_by_type"] = BT.to_dict("records")
R["subgroup_EF"] = {r["Reaction type"]: float(r["Geometric-mean EF"]) for r in rows}
C = E[E["Reaction_Type"] == CORE]
rho, p = stats.spearmanr(np.log10(C["baseline"]), C["lnRR"]); R["photocat_control_vs_ef"] = [float(rho), float(p), int(len(C))]

# ---------------------------------------------------- ranking: absolute vs EF --
# Both rankings use the same nine dopants (Lu has no same-study control and is excluded from both).
common = sorted(E["Dopant"].unique())
abs_rank = df[df["Dopant"].isin(common)].groupby("Dopant")[TGT].mean().rank(ascending=False)
ef_rank = E.groupby("Dopant")["lnRR"].mean().rank(ascending=False)
R["ranks"] = {dop: {"absolute": float(abs_rank[dop]), "enhancement": float(ef_rank[dop])} for dop in common}

E.to_csv(f"{OUT}/effect_sizes.csv", index=False)
json.dump(R, open(f"{OUT}/results_numbers.json", "w"), indent=2, default=float)

# =============================================================== FIGURES ====
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"figure.dpi": 200, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11.5,
    "axes.titleweight": "normal", "axes.labelweight": "normal", "axes.labelsize": 10.5, "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5, "legend.fontsize": 9, "axes.edgecolor": "#444444", "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
def save_fig(fig, stem):
    """Write each figure as a 300-dpi PNG and as a vector PDF (fonts embedded) for journal submission."""
    fig.savefig(f"{FIG}/{stem}.png")
    fig.savefig(f"{FIG}/{stem}.pdf")

BLUE, ORANGE, GREEN, RED, GREY, NAVY = "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#9E9E9E", "#1F4E79"
RXN_COL = {"Photocatalytic_H2": "#0072B2", "Photoreforming": "#E69F00", "H2S splitting": "#D55E00",
           "Plasma-Assisted Water Splitting": "#009E73", "PEC Water Splitting": "#CC79A7"}
RXN_LABEL = {"Photocatalytic_H2": "Photocatalytic H$_2$", "Photoreforming": "Photoreforming", "H2S splitting": "H$_2$S splitting",
             "Plasma-Assisted Water Splitting": "Plasma-assisted", "PEC Water Splitting": "PEC water splitting"}
def ds(ax): ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# ---- Fig 1: workflow --------------------------------------------------------
steps = [("1. Literature curation", "single-cation-doped ZnO;\nsame-study undoped control required", BLUE),
         ("2. Within-study normalisation", "enhancement factor\nEF = doped rate ÷ same-study control", GREEN),
         ("3. Multilevel meta-analysis", "random-effects model;\npooled effect + heterogeneity (I²)", BLUE),
         ("4. Validation ladder", "random vs leave-one-study-out\nvs leave-one-dopant-out × 7 models", ORANGE),
         ("5. Confounding and variance partitioning", "study–dopant uncertainty coefficient;\ncommonality analysis", BLUE),
         ("6. Reporting recommendations", "study-level holdout, baselines and\nconfounding metrics for literature-mined data", GREEN)]
fig, ax = plt.subplots(figsize=(6.4, 9.0)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, len(steps) * 2 + 0.3)
for i, (t, s, c) in enumerate(steps):
    y = (len(steps) - 1 - i) * 2 + 0.45
    ax.add_patch(FancyBboxPatch((0.6, y), 8.8, 1.45, boxstyle="round,pad=0.06,rounding_size=0.12", linewidth=1.6, edgecolor=c, facecolor=c + "22"))
    ax.text(5.0, y + 1.03, t, ha="center", va="center", fontsize=12, color=NAVY)
    ax.text(5.0, y + 0.40, s, ha="center", va="center", fontsize=9.3, color="#333333")
    if i < len(steps) - 1:
        ax.add_patch(FancyArrowPatch((5.0, y), (5.0, y - 0.5), arrowstyle="-|>", mutation_scale=20, linewidth=2, color="#888888"))
fig.tight_layout(); save_fig(fig, "fig1_workflow"); plt.close(fig)

# ---- Fig 2: study-dopant network + reaction types ---------------------------
studies, dopants = list(mat.columns), list(mat.index)
fig = plt.figure(figsize=(13, 5.6)); gs_ = fig.add_gridspec(1, 2, width_ratios=[1.55, 1])
ax_n, ax_r = fig.add_subplot(gs_[0]), fig.add_subplot(gs_[1])
sy = dict(zip(studies, np.linspace(0, 1, len(studies)))); dy = dict(zip(dopants, np.linspace(0, 1, len(dopants))))
for dop in dopants:
    deg = int((mat.loc[dop] > 0).sum())
    for s in studies:
        if mat.loc[dop, s] > 0:
            ax_n.plot([0, 1], [sy[s], dy[dop]], color=GREY if deg == 1 else RED, lw=1.1 if deg == 1 else 2.2, alpha=0.55 if deg == 1 else 0.9, zorder=1)
for s in studies:
    ax_n.scatter(0, sy[s], s=120, color=NAVY, edgecolor="white", zorder=3)
    ax_n.text(-0.05, sy[s], f"S{s}", ha="right", va="center", fontsize=8.5, color=NAVY)
for dop in dopants:
    deg = int((mat.loc[dop] > 0).sum()); nm = int(mat.loc[dop].sum())
    ax_n.scatter(1, dy[dop], s=60 + 22 * nm, color=GREY if deg == 1 else GREEN, edgecolor="white", zorder=3)
    ax_n.text(1.05, dy[dop], dop, ha="left", va="center", fontsize=9.5, color="#333333")
ax_n.set_xlim(-0.35, 1.4); ax_n.set_ylim(-0.08, 1.08); ax_n.axis("off")
ax_n.text(0, 1.11, "Studies", ha="center", fontsize=11, color=NAVY); ax_n.text(1, 1.11, "Dopants", ha="center", fontsize=11, color="#333333")
ax_n.set_title("Study–dopant bipartite structure", fontsize=12)
ax_n.text(0.5, -0.05, f"Uncertainty coefficient U(dopant | study) = {R['U_dopant_given_study']:.2f}   (NMI = {R['NMI']:.2f})\n"
          f"{R['n_single_study_dopants_all']} of {len(dopants)} dopants link to a single study (grey); dopants studied twice are green",
          transform=ax_n.transAxes, ha="center", va="top", fontsize=9, style="italic", color="#555555")
cnt = df["Reaction_Type"].value_counts()
ax_r.barh(range(len(cnt)), cnt.values, color=[RXN_COL[c] for c in cnt.index])
ax_r.set_yticks(range(len(cnt))); ax_r.set_yticklabels([RXN_LABEL[c] for c in cnt.index], fontsize=9.5); ax_r.invert_yaxis()
for i, v in enumerate(cnt.values): ax_r.text(v + 0.3, i, str(v), va="center", fontsize=9)
ax_r.set_xlabel("Number of measurements"); ax_r.set_title("Five distinct H$_2$-producing reactions", fontsize=12); ds(ax_r)
fig.tight_layout(); save_fig(fig, "fig2_confounding_network"); plt.close(fig)

# ---- Fig 3: undoped control per study, coloured by reaction type -----------
CE2 = CE.copy(); x = np.arange(len(CE2))
fig, ax = plt.subplots(figsize=(10.2, 5.8))
ax.vlines(x, CE2["control_mean"], CE2["doped_mean"], color="#CCCCCC", lw=2, zorder=1)
for i, (pid, r) in enumerate(CE2.iterrows()):
    ax.scatter(i, r["control_mean"], s=105, color=RXN_COL[r["reaction_type"]], edgecolor="#333333", linewidth=0.8, zorder=3)
ax.scatter(x, CE2["doped_mean"], s=70, marker="D", facecolor="white", edgecolor="#333333", linewidth=1.3, zorder=3)
ax.set_yscale("log"); ax.set_xticks(x)
ax.set_xticklabels([f"S{p}\n{r.dopant}" for p, r in CE2.iterrows()], fontsize=8.5)
ax.set_ylabel("H$_2$ evolution rate  (µmol h$^{-1}$ g$^{-1}$, log scale)"); ax.set_xlabel("Study (sorted by undoped control rate)")
ax.set_title(f"Undoped-ZnO control rates span {R['control_spread']:,.0f}-fold across studies; the spread bundles reaction type,\nprotocol and laboratory", fontsize=11.5)
ax.set_xlim(-1.5, len(x) - 0.4)
ax.annotate("", xy=(-0.95, R["control_min"]), xytext=(-0.95, R["control_max"]), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.6))
ax.text(-1.2, np.sqrt(R["control_min"] * R["control_max"]), f"{R['control_spread']:,.0f}×", rotation=90, ha="center", va="center", color=RED, fontsize=11)
handles = [Line2D([0], [0], marker="o", ls="", color=RXN_COL[k], markeredgecolor="#333333", markersize=8, label=RXN_LABEL[k] + " control") for k in RXN_COL if k in set(CE2["reaction_type"])]
handles.append(Line2D([0], [0], marker="D", ls="", markerfacecolor="white", markeredgecolor="#333333", markersize=7, label="Doped (study mean)"))
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=8.8)
bt = {r["Reaction type"]: r for r in R["baseline_by_type"]}
ax.text(0.995, 0.02, f"Within one reaction type: photoreforming {bt['Photoreforming']['Max/min control']:.1f}× ({bt['Photoreforming']['Studies']} studies), "
        f"photocatalytic H$_2$ {bt[CORE]['Max/min control']:.0f}× ({bt[CORE]['Studies']} studies);\nthe other three reaction types are represented by one study each.",
        transform=ax.transAxes, ha="right", fontsize=8.8, style="italic", color="#555555")
ds(ax); fig.tight_layout(); save_fig(fig, "fig3_baseline_by_reaction_type"); plt.close(fig)

# ---- Fig 6a: one RF, three schemes ------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharex=True, sharey=True)
subt = ["rows from the same study\nappear in training and test", "entire study held out", "entire dopant held out"]
cols = [RED, ORANGE, BLUE]
lim = (min(y_abs.min(), min(v.min() for v in PRED.values())) - 0.3, max(y_abs.max(), max(v.max() for v in PRED.values())) + 0.3)
for a, s, st, c in zip(axes, SCH, subt, cols):
    a.plot(lim, lim, "--", color="#888", lw=1.2); a.scatter(y_abs, PRED[s], s=42, color=c, alpha=0.75, edgecolor="white", linewidth=0.6)
    a.set_xlim(lim); a.set_ylim(lim); a.set_title(f"{s}\nR² = {r2_score(y_abs, PRED[s]):+.2f}", fontsize=11.5)
    a.text(0.04, 0.93, st, transform=a.transAxes, fontsize=8.6, va="top", style="italic", color="#555555")
    a.set_xlabel("Observed  log$_{10}$(H$_2$ rate + 1)"); ds(a)
axes[0].set_ylabel("Predicted  log$_{10}$(H$_2$ rate + 1)")
fig.tight_layout(); save_fig(fig, "fig6a_validation_rf"); plt.close(fig)

# ---- Fig 6b: seven models ---------------------------------------------------
fig, ax = plt.subplots(figsize=(9.2, 6.0)); xpos = [0, 1, 2]; markers = ["o", "s", "^", "D", "v", "P", "X"]
for (_, r), mk in zip(T.iterrows(), markers):
    vals = [r[S_RAND], r[S_STUDY], r[S_DOP]]
    ax.plot(xpos, vals, "-", color="#9AA5B1", lw=1.4, alpha=0.85, zorder=1)
    ax.scatter(xpos, vals, marker=mk, s=70, zorder=3, label=r["Model"], edgecolor="white", linewidth=0.8)
ax.axhline(0, color="#666", ls="--", lw=1.1); ax.text(2.32, 0.015, "R² = 0\n(predicting the mean)", fontsize=8.4, color="#666", va="bottom")
mr, ml = T[S_RAND].mean(), T[S_STUDY].mean()
ax.annotate("", xy=(0.5, ml + 0.02), xytext=(0.5, mr - 0.02), arrowprops=dict(arrowstyle="->", color=RED, lw=2))
ax.text(0.55, (mr + ml) / 2, f"mean optimism gap\nΔR² = {T[GAP].mean():.2f}", color=RED, fontsize=10, va="center")
ax.set_xticks(xpos); ax.set_xticklabels(["Random\n5-fold CV", "Leave-one-\nstudy-out", "Leave-one-\ndopant-out"], fontsize=10.5)
ax.set_xlim(-0.35, 3.0); ax.set_ylabel("Cross-validated R²  (log$_{10}$(H$_2$ rate + 1))")
ax.set_title("All seven model families lose accuracy when whole studies are held out", fontsize=11.5)
ax.legend(loc="upper right", frameon=True, fontsize=8.6, title="Model", title_fontsize=9); ds(ax)
fig.tight_layout(); save_fig(fig, "fig6b_validation_models"); plt.close(fig)

# ---- Fig 4: forest ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.5, 6.2)); F = FOREST.iloc[::-1].reset_index(drop=True); yy = np.arange(len(F))
for i, r in F.iterrows():
    c = BLUE if r["studies"] > 1 else GREY
    ax.plot([r["lo"], r["hi"]], [i, i], color=c, lw=2.2, zorder=2)
    ax.scatter(r["EF"], i, s=40 + 14 * r["k"], color=c, edgecolor="white", linewidth=0.8, zorder=3)
ax.axvline(1, color="#888", ls="--", lw=1.2); ax.axvline(M["EF"], color=RED, lw=1.6, alpha=0.85); ax.axvspan(M["lo"], M["hi"], color=RED, alpha=0.10)
ax.set_xscale("log"); ax.set_yticks(yy)
ax.set_yticklabels([f"{r.Dopant}   (k={r.k}, {r.studies} stud" + ("y" if r.studies == 1 else "ies") + ")" for r in F.itertuples()], fontsize=9.5)
ax.set_xlabel("Enhancement factor   (doped ÷ undoped, same study; log scale)")
ax.set_title(f"Pooled enhancement = {M['EF']:.1f}×  [95% CI {M['lo']:.1f}–{M['hi']:.1f}],  I² = {M['I2']:.0f}%", fontsize=11.5)
ax.text(0.99, 0.02, "grey = single study (dopant effect confounded with study)\nred line and band = pooled random-effects estimate", transform=ax.transAxes, ha="right", fontsize=8.8, style="italic", color="#555555")
ds(ax); fig.tight_layout(); save_fig(fig, "fig4_forest"); plt.close(fig)

# ---- Fig 5: ranking ----------------------------------------------------
fig, ax = plt.subplots(figsize=(7.6, 6.4))
for dop in common:
    a, b = abs_rank[dop], ef_rank[dop]; mv = b - a
    c = GREEN if mv < -0.5 else (RED if mv > 0.5 else GREY)
    ax.plot([0, 1], [a, b], "-o", color=c, lw=2.1, ms=7, alpha=0.9)
    ax.text(-0.045, a, dop, ha="right", va="center", fontsize=10, color=c); ax.text(1.045, b, dop, ha="left", va="center", fontsize=10, color=c)
ax.set_xlim(-0.28, 1.28); ax.invert_yaxis(); ax.set_xticks([0, 1]); ax.set_xticklabels(["Ranked by\nabsolute rate", "Ranked by\nenhancement factor"], fontsize=10.5)
ax.set_ylabel("Rank  (1 = best)"); ax.set_title("Correcting for the same-study control reorders the dopants", fontsize=11.5)
ax.legend(handles=[Patch(color=GREEN, label="promoted"), Patch(color=RED, label="demoted")], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.17))
ax.grid(axis="x", visible=False); ds(ax); fig.tight_layout(); save_fig(fig, "fig5_ranking"); plt.close(fig)

# ---- Fig 7: moderator + commonality ----------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), gridspec_kw={"width_ratios": [1.1, 1]})
best = MOD.iloc[0]; xcol = best["feature"]
axes[0].scatter(lvl[xcol], np.exp(lvl["lnRR"]), s=140, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
for dop, r in lvl.iterrows(): axes[0].annotate(dop, (r[xcol], np.exp(r["lnRR"])), textcoords="offset points", xytext=(7, 5), fontsize=10, color="#333333")
sl, ic = np.polyfit(lvl[xcol], lvl["lnRR"], 1); xs = np.linspace(lvl[xcol].min(), lvl[xcol].max(), 60)
axes[0].plot(xs, np.exp(ic + sl * xs), "-", color=RED, lw=1.8, alpha=0.85); axes[0].set_yscale("log")
axes[0].set_xlabel("Ionic-radius mismatch  |r$_{dopant}$ − r$_{Zn^{2+}}$|  (Å)"); axes[0].set_ylabel("Mean enhancement factor (log scale)")
axes[0].set_title(f"(a) Exploratory dopant-level association\nSpearman ρ = {best['rho']:+.2f} (p = {best['p']:.3f}), 95% CI [{best['lo']:+.2f}, {best['hi']:+.2f}]", fontsize=11); ds(axes[0])
labels = ["Unique to\nelemental\n(periodic)", "Unique to\nexperimental\nconditions", "Shared\n(cannot be\nattributed)"]
va = [R["comm_abs"][k] for k in ("unique_periodic", "unique_experimental", "shared")]; ve = [R["comm_ef"][k] for k in ("unique_periodic", "unique_experimental", "shared")]
xp = np.arange(3); w = 0.38
axes[1].bar(xp - w / 2, va, w, label="Target: absolute rate", color=BLUE); axes[1].bar(xp + w / 2, ve, w, label="Target: enhancement factor", color=ORANGE)
for xx, v in zip(xp - w / 2, va): axes[1].text(xx, v + 0.012, f"{v:.2f}", ha="center", fontsize=9)
for xx, v in zip(xp + w / 2, ve): axes[1].text(xx, v + 0.012, f"{v:.2f}", ha="center", fontsize=9)
axes[1].set_xticks(xp); axes[1].set_xticklabels(labels, fontsize=9.5); axes[1].set_ylabel("Share of explained variance (R²)")
axes[1].set_title("(b) Most explained variance cannot be attributed\nto chemistry or to conditions separately", fontsize=11); axes[1].legend(frameon=True, loc="upper left"); ds(axes[1])
fig.tight_layout(); save_fig(fig, "fig7_moderator_commonality"); plt.close(fig)

# ---- Fig S1: simplified PRISMA ---------------------------------------------
LIGHT, EXC = "#EAF0F7", "#F2F2F2"
fig, ax = plt.subplots(figsize=(9.6, 7.8)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0.0, 9.7)
def phase(y, h, txt, color=NAVY):
    ax.add_patch(FancyBboxPatch((0.05, y - h / 2), 0.72, h, boxstyle="round,pad=0.02,rounding_size=0.05", facecolor=color, edgecolor="none"))
    ax.text(0.41, y, txt, rotation=90, ha="center", va="center", fontsize=11, color="white")
def box(x, y, w, h, txt, fill=LIGHT, edge=BLUE, fs=10.2):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.08", facecolor=fill, edgecolor=edge, linewidth=1.5))
    lines = txt.split("\n"); n = len(lines); step = (h - 0.28) / max(n, 1); y0 = y + (n - 1) * step / 2
    for i, ln in enumerate(lines): ax.text(x + w / 2, y0 - i * step, ln, ha="center", va="center", fontsize=fs, color="#222")
def arrow(x1, y1, x2, y2): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=18, lw=1.8, color="#666666"))
phase(8.6, 1.7, "Identification", BLUE); box(1.4, 8.6, 6.4, 1.5, "Records identified through a single combined\nliterature and citation search\n(n ≈ 60)", fs=10.5)
phase(6.3, 2.0, "Eligibility", NAVY); box(1.4, 6.3, 6.4, 1.6, "Full-text articles downloaded\nand assessed for eligibility\n(n = 60)", fs=10.5); arrow(4.6, 7.75, 4.6, 7.15)
box(8.6, 6.3, 3.2, 2.1, "Full-text articles excluded:\n• no single-cation ZnO\n• no H₂ rate in µmol h⁻¹ g⁻¹\n• no same-study undoped control\n(n = 49)", fill=EXC, edge="#666666", fs=8.7); arrow(7.8, 6.3, 8.6, 6.3)
phase(3.4, 3.4, "Included", GREEN); box(1.4, 4.0, 6.4, 1.3, "Studies included in\nqualitative synthesis\n(n = 11)", fill="#E4EFE4", edge=GREEN, fs=10.5); arrow(4.6, 5.5, 4.6, 4.65)
box(1.4, 1.9, 6.4, 1.7, "Studies included in\nquantitative meta-analysis\n(n = 10; 43 effect sizes,\n9 dopants)", fill="#E4EFE4", edge=GREEN, fs=10); arrow(4.6, 3.35, 4.6, 2.75)
box(8.6, 1.9, 3.2, 1.5, "Excluded from meta-analysis:\nno undoped control\n(n = 1; Lu study)", fill=EXC, edge="#666666", fs=9); arrow(7.8, 1.9, 8.6, 1.9)
ax.text(6.0, 0.15, "Title/abstract screening and full-text assessment were performed together as a single pass over the combined\nsearch results and are reported as one stage; duplicates were not tracked separately.",
        ha="center", va="center", fontsize=8.5, style="italic", color="#555555")
fig.tight_layout(); save_fig(fig, "figS1_prisma"); plt.close(fig)

# ================================================================== REPORT ====
print("=== NUMBERS ===")
print(f"rows {R['n_rows']} | studies {R['n_studies']} | dopants {R['n_dopants']} | effects {R['n_effects']} ({R['n_studies_E']} studies, {R['n_dopants_E']} dopants)")
print(f"pooled EF {M['EF']:.2f} [{M['lo']:.2f},{M['hi']:.2f}] z={M['z']:.2f} p={M['p']:.2e} tau2={M['tau2']:.3f} sigma2={M['sigma2']:.3f} I2={M['I2']:.1f}%")
print(f"LOSO-pooled EF range {R['pooled_loso_range']} | CI lo min {R['pooled_loso_ci_lo_min']:.2f} hi max {R['pooled_loso_ci_hi_max']:.2f} | I2 {R['pooled_loso_I2_range']}")
print(f"U={R['U_dopant_given_study']:.3f} NMI={R['NMI']:.3f} | single-study dopants all {R['n_single_study_dopants_all']}/{R['n_dopants']}, E {R['n_single_study_dopants_E']}/{R['n_dopants_E']} | two-study {R['dopants_in_two_studies']}")
print(f"study identity R2 {R['study_identity_R2_lograte']:.3f} | dopant identity R2 {R['dopant_identity_R2_lograte']:.3f}")
print(f"control spread {R['control_spread']:.1f}x ({R['control_min']:.2f}-{R['control_max']:.1f}) | doped spread {R['doped_spread']:.1f}x ({R['doped_min']:.1f}-{R['doped_max']:.1f}) | all-row control spread {R['control_row_spread']:.0f}x")
print("\nBASELINE BY TYPE:"); print(BT.round(2).to_string(index=False))
print(f"photocat control vs EF: {R['photocat_control_vs_ef']}")
print("\nLEAKAGE:"); print(T.round(3).to_string(index=False)); print(f"mean gap {R['leakage_mean_gap']:.3f}")
print("\nFOLDWISE:"); print(FW.round(2).to_string(index=False))
print("\nWITHIN-REACTION (photocatalytic H2 only):"); print(WR.round(3).to_string(index=False))
print("\nCOMMONALITY abs", {k: round(v, 3) for k, v in R["comm_abs"].items()}, "ef", {k: round(v, 3) for k, v in R["comm_ef"].items()})
print("\nMODERATORS:"); print(MOD.round(3).to_string(index=False))
print("\nFOREST:"); print(FOREST.round(2).to_string(index=False))
print("\nRANKS:", R["ranks"])
print("\nLOSO-POOLED:"); print(LOSO_POOL.round(2).to_string(index=False))
