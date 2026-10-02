"""FEMA NFHL flood-zone comparison for Horseshoe Beach (Hurricane Milton).

Joins the 2,556 street-view sampling points to FEMA NFHL flood hazard zones,
reproduces the AlphaEarth / non-street pre-event models under the same
five-fold street-segment-grouped CV, and compares FEMA-based risk
prioritization with model-based prioritization at point and segment level.
"""
import json, os, numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import Point
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
from scipy.stats import spearmanr, kendalltau

R = "data/reference"
loc = pd.read_csv(f"{R}/bi_temporal_hurricane/Location.csv", encoding="utf-8-sig")
loc["sample_id"] = loc["root"].str.split("/").str[-1]
lab_map = {"mild": 0, "Moderate": 1, "Severe": 2}
loc["y"] = loc["human_damage_perception"].map(lab_map)
assert loc.y.notna().all(), loc.human_damage_perception.unique()
spl = pd.read_csv(f"{R}/spatial_context/spatial_splits.csv")
df = loc[["sample_id", "lon", "lat", "y", "score"]].merge(spl[["sample_id", "nearest_street_segment_id"]], on="sample_id")
print("n", len(df))

# ---- FEMA join
fema = gpd.read_file("data/reference/fema_benchmark/nfhl_hsb.geojson").to_crs(4326)
pts = gpd.GeoDataFrame(df, geometry=[Point(xy) for xy in zip(df.lon, df.lat)], crs=4326)
j = gpd.sjoin(pts, fema[["FLD_ZONE", "ZONE_SUBTY", "SFHA_TF", "STATIC_BFE", "geometry"]], how="left", predicate="within")
j = j[~j.index.duplicated(keep="first")]
def zone_class(r):
    z, s = r.FLD_ZONE, r.ZONE_SUBTY
    if z == "VE": return "VE"
    if z in ("AE", "A", "AO", "AH"): return "AE"
    if z == "X" and isinstance(s, str) and "0.2" in s: return "X500"
    if z == "X": return "Xmin"
    if z == "OPEN WATER": return "WATER"
    return "NA"
j["fema_zone"] = j.apply(zone_class, axis=1)
ordinal = {"Xmin": 0, "X500": 1, "AE": 2, "VE": 3, "WATER": np.nan, "NA": np.nan}
j["fema_ord"] = j.fema_zone.map(ordinal)
j["sfha"] = (j.SFHA_TF == "T").astype(float)
print("\nZone counts:\n", j.fema_zone.value_counts(dropna=False))
print("\nObserved severity by zone (share mild/mod/sev, mean):")
tab = j.groupby("fema_zone").y.agg(n="size", mean="mean", mild=lambda s: (s == 0).mean(), mod=lambda s: (s == 1).mean(), sev=lambda s: (s == 2).mean())
print(tab.round(3))
ok = j.fema_ord.notna()
print("\nPoint-level association FEMA ordinal vs severity: spearman", spearmanr(j.fema_ord[ok], j.y[ok]))
print("AUC(Severe vs rest) FEMA ordinal:", roc_auc_score((j.y[ok] == 2), j.fema_ord[ok]), " AUC(SFHA flag):", roc_auc_score((j.y[ok] == 2), j.sfha[ok]))
print("macro-F1 of FEMA 3-tier rule (Xmin/X500->mild, AE->mod, VE->sev):",
      f1_score(j.y[ok], j.fema_ord[ok].clip(0, 3).map({0: 0, 1: 0, 2: 1, 3: 2}), average="macro"),
      "balanced acc", balanced_accuracy_score(j.y[ok], j.fema_ord[ok].map({0: 0, 1: 0, 2: 1, 3: 2})))

# ---- features
ae = pd.read_csv(f"{R}/spatial_context/sample_alphaearth_embeddings.csv")
aecols = [c for c in ae.columns if c.startswith("ae") and ae[c].dtype != object]
print("\nAE cols", len(aecols))
env = pd.read_csv(f"{R}/spatial_context/sample_environmental_features.csv")
haz = pd.read_csv(f"{R}/modeling_features/sample_hazard_features.csv")
spa = pd.read_csv(f"{R}/spatial_context/sample_spatial_features.csv")
def numcols(d, drop=("lon", "lat")):
    return [c for c in d.columns if c not in ("sample_id","nearest_street_segment_id","spatial_group_id","score","trees","trash","building","water","year") and "damage" not in c.lower() and "human" not in c.lower() and c not in drop and pd.api.types.is_numeric_dtype(d[c]) and not c.lower().startswith(("best_track", "bt_", "besttrack"))]
envc, hazc, spac = numcols(env), numcols(haz), numcols(spa)
print("env", envc, "\nhaz", hazc, "\nspatial", spac)
X = j[["sample_id", "y", "nearest_street_segment_id", "fema_ord", "sfha"]].merge(ae[["sample_id"] + aecols], on="sample_id", how="left") \
    .merge(env[["sample_id"] + envc], on="sample_id", how="left").merge(haz[["sample_id"] + hazc], on="sample_id", how="left") \
    .merge(spa[["sample_id"] + spac], on="sample_id", how="left")
X["fema_ord_f"] = X.fema_ord.fillna(X.fema_ord.median())
femac = ["fema_ord_f", "sfha"]
groups = X.nearest_street_segment_id.values
y = X.y.values
sets = {
    "FEMA zone only": femac,
    "Environment + hazard (tabular)": envc + hazc + spac,
    "Environment + hazard + FEMA": envc + hazc + spac + femac,
    "AlphaEarth only": aecols,
    "AlphaEarth + FEMA": aecols + femac,
    "AlphaEarth + environment + hazard": aecols + envc + hazc + spac,
    "AlphaEarth + environment + hazard + FEMA": aecols + envc + hazc + spac + femac,
}
gkf = GroupKFold(n_splits=5)
oof = {}
res = []
for name, cols in sets.items():
    A = X[cols].values.astype(float)
    best = None
    for mname, mk in [("RF", lambda: RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=0, n_jobs=-1, min_samples_leaf=2)),
                      ("LR", lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000, C=0.5)))]:
        P = np.zeros((len(y), 3)); f1s = []
        for tr, te in gkf.split(A, y, groups):
            m = mk()
            Atr = np.nan_to_num(A[tr], nan=np.nanmedian(A[tr], axis=0) if mname == "RF" else 0) if mname == "RF" else A[tr]
            Ate = np.nan_to_num(A[te], nan=np.nanmedian(A[tr], axis=0)) if mname == "RF" else A[te]
            m.fit(Atr, y[tr]); P[te] = m.predict_proba(Ate)
            f1s.append(f1_score(y[te], P[te].argmax(1), average="macro"))
        rec = dict(feature_set=name, model=mname, macro_f1_mean=np.mean(f1s), macro_f1_sd=np.std(f1s), oof_macro_f1=f1_score(y, P.argmax(1), average="macro"), bal_acc=balanced_accuracy_score(y, P.argmax(1)))
        res.append(rec)
        if best is None or rec["macro_f1_mean"] > best[0]: best = (rec["macro_f1_mean"], mname, P)
    oof[name] = best[2]; print(name, "best", best[1], round(best[0], 3), flush=True)
res = pd.DataFrame(res); print(res.round(3).to_string()); res.to_csv("data/reference/fema_benchmark/fema_milton_cv.csv", index=False)

# ---- segment ranking
X["exp_sev_fema_rule"] = X.fema_ord_f.map({0: 0, 1: 0, 2: 1, 3: 2})
seg = X.groupby("nearest_street_segment_id").agg(n=("y", "size"), obs=("y", "mean"), fema_sfha_share=("sfha", "mean"), fema_ord=("fema_ord_f", "mean"), fema_rule=("exp_sev_fema_rule", "mean"))
for name, P in oof.items():
    X[f"es_{name}"] = P @ np.array([0, 1, 2]); seg[f"model_{name}"] = X.groupby("nearest_street_segment_id")[f"es_{name}"].mean()
seg = seg[seg.n >= 5]; print("\nsegments", len(seg))
def rank_eval(pred, obs):
    k = len(obs); top = lambda kk: len(set(obs.nlargest(kk).index) & set(pred.nlargest(kk).index)) / kk
    nh = max(1, int(round(0.2 * k))); a, b = set(obs.nlargest(nh).index), set(pred.nlargest(nh).index)
    return dict(spearman=spearmanr(pred, obs)[0], kendall=kendalltau(pred, obs)[0], top5=top(5), top10=top(10), jaccard20=len(a & b) / len(a | b))
rows = []
for c in [c for c in seg.columns if c not in ("n", "obs")]:
    rows.append(dict(method=c, **rank_eval(seg[c], seg.obs)))
rk = pd.DataFrame(rows); print(rk.round(3).to_string()); rk.to_csv("data/reference/fema_benchmark/fema_milton_segment_ranking.csv", index=False)
print("\nFEMA segment share SFHA distribution:", seg.fema_sfha_share.describe().round(2).to_dict(), " unique ord values", seg.fema_ord.nunique())
j[["sample_id", "lon", "lat", "y", "fema_zone", "FLD_ZONE", "ZONE_SUBTY", "SFHA_TF", "STATIC_BFE"]].to_csv("data/reference/fema_benchmark/milton_fema_zones.csv", index=False)
