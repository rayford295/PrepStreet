"""FEMA NFHL flood-zone comparison for Hurricane Ian (CVIAN, southwest Florida)."""
import glob, numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import Point
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
from scipy.stats import spearmanr, kendalltau

R = "data/reference/external_validation"
loc = pd.read_csv(f"{R}/ian_alphaearth_locations.csv", dtype={"sample_id": str})
loc["y"] = loc["label"].astype(int)
ae = pd.read_csv(f"{R}/ian_alphaearth_2021.csv", dtype={"sample_id": str})
aecols = [c for c in ae.columns if c.startswith("ae") and pd.api.types.is_numeric_dtype(ae[c])]
hz = pd.concat([pd.read_csv(f, dtype={"sample_id": str}) for f in glob.glob(f"{R}/ian_full_stack/hazard_features/*.csv")], axis=0) if glob.glob(f"{R}/ian_full_stack/hazard_features/*.csv") else None
print("hazard files", glob.glob(f"{R}/ian_full_stack/hazard_features/*"))
hazc = []
if hz is not None:
    hz = hz.drop_duplicates("sample_id")
    hazc = [c for c in hz.columns if c != "sample_id" and pd.api.types.is_numeric_dtype(hz[c]) and not c.lower().startswith(("best", "bt_")) and c not in ("lon", "lat", "label")]
print("AE", len(aecols), "haz", len(hazc))

fema = gpd.read_file("data/reference/fema_benchmark/nfhl_ian.geojson").to_crs(4326)
pts = gpd.GeoDataFrame(loc, geometry=[Point(xy) for xy in zip(loc.lon, loc.lat)], crs=4326)
j = gpd.sjoin(pts, fema[["FLD_ZONE", "ZONE_SUBTY", "SFHA_TF", "STATIC_BFE", "geometry"]], how="left", predicate="within")
j = j[~j.index.duplicated(keep="first")]
def zone_class(r):
    z, s = r.FLD_ZONE, r.ZONE_SUBTY
    if z == "VE": return "VE"
    if z in ("AE", "A", "AO", "AH"): return "AE"
    if z == "X" and isinstance(s, str) and "0.2" in s: return "X500"
    if z == "X": return "Xmin"
    if z == "OPEN WATER": return "WATER"
    if z == "D": return "D"
    return "NA"
j["fema_zone"] = j.apply(zone_class, axis=1)
ordinal = {"Xmin": 0, "X500": 1, "AE": 2, "VE": 3}
j["fema_ord"] = j.fema_zone.map(ordinal)
j["sfha"] = (j.SFHA_TF == "T").astype(float)
print("\nZone counts:\n", j.fema_zone.value_counts(dropna=False))
print(pd.crosstab(j.fema_zone, j.y, normalize="index").round(3)); print(j.groupby("fema_zone").y.agg(["size", "mean"]).round(3))
ok = j.fema_ord.notna()
print("point spearman", spearmanr(j.fema_ord[ok], j.y[ok]), "\nAUC severe FEMA ord", roc_auc_score(j.y[ok] == 2, j.fema_ord[ok]), "AUC severe SFHA", roc_auc_score(j.y[ok] == 2, j.sfha[ok]))
rule = j.fema_ord[ok].map({0: 0, 1: 0, 2: 1, 3: 2})
print("FEMA 3-tier rule macroF1", f1_score(j.y[ok], rule, average="macro"), "balacc", balanced_accuracy_score(j.y[ok], rule))

X = j[["sample_id", "y", "spatial_block_id", "fema_ord", "sfha", "split"]].merge(ae[["sample_id"] + aecols], on="sample_id", how="left")
if hazc: X = X.merge(hz[["sample_id"] + hazc], on="sample_id", how="left")
X["fema_ord_f"] = X.fema_ord.fillna(X.fema_ord.median()); femac = ["fema_ord_f", "sfha"]
y = X.y.values; groups = X.spatial_block_id.values
sets = {"FEMA zone only": femac, "AlphaEarth only": aecols, "AlphaEarth + FEMA": aecols + femac}
if hazc: sets.update({"Hazard (forecast) only": hazc, "Hazard + FEMA": hazc + femac, "Hazard + AlphaEarth": hazc + aecols, "Hazard + AlphaEarth + FEMA": hazc + aecols + femac})
gkf = GroupKFold(n_splits=5); oof = {}; res = []
for name, cols in sets.items():
    A = X[cols].values.astype(float); best = None
    for mname, mk in [("LR", lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000, C=0.5))),
                      ("RF", lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=0, n_jobs=-1, min_samples_leaf=2)))]:
        P = np.zeros((len(y), 3)); f1s = []
        for tr, te in gkf.split(A, y, groups):
            m = mk(); m.fit(A[tr], y[tr]); P[te] = m.predict_proba(A[te]); f1s.append(f1_score(y[te], P[te].argmax(1), average="macro"))
        rec = dict(feature_set=name, model=mname, macro_f1_mean=np.mean(f1s), macro_f1_sd=np.std(f1s), oof_macro_f1=f1_score(y, P.argmax(1), average="macro"), bal_acc=balanced_accuracy_score(y, P.argmax(1)))
        res.append(rec)
        if best is None or rec["macro_f1_mean"] > best[0]: best = (rec["macro_f1_mean"], mname, P)
    oof[name] = best[2]; print(name, best[1], round(best[0], 3), flush=True)
res = pd.DataFrame(res); print(res.round(3).to_string()); res.to_csv("data/reference/fema_benchmark/fema_ian_cv.csv", index=False)

X["fema_rule"] = X.fema_ord_f.map({0: 0, 1: 0, 2: 1, 3: 2})
blk = X.groupby("spatial_block_id").agg(n=("y", "size"), obs=("y", "mean"), fema_sfha_share=("sfha", "mean"), fema_ord=("fema_ord_f", "mean"), fema_rule=("fema_rule", "mean"))
for name, P in oof.items():
    X[f"es_{name}"] = P @ np.array([0, 1, 2]); blk[f"model_{name}"] = X.groupby("spatial_block_id")[f"es_{name}"].mean()
blk = blk[blk.n >= 5]; print("\nblocks >=5:", len(blk))
def rank_eval(pred, obs):
    k = len(obs); top = lambda kk: len(set(obs.nlargest(kk).index) & set(pred.nlargest(kk).index)) / kk
    nh = max(1, int(round(0.2 * k))); a, b = set(obs.nlargest(nh).index), set(pred.nlargest(nh).index)
    return dict(spearman=spearmanr(pred, obs)[0], kendall=kendalltau(pred, obs)[0], top5=top(5), top10=top(10), jaccard20=len(a & b) / len(a | b))
rk = pd.DataFrame([dict(method=c, **rank_eval(blk[c], blk.obs)) for c in blk.columns if c not in ("n", "obs")]); print(rk.round(3).to_string()); rk.to_csv("data/reference/fema_benchmark/fema_ian_block_ranking.csv", index=False)
print("SFHA share per block:", blk.fema_sfha_share.describe().round(2).to_dict())

# matched-CV subset (886) with same-fold oracle, from repo OOF
m = pd.read_csv(f"{R}/ian_pre_mapillary/matched_cv/matched_oof_predictions.csv", dtype={"sample_id": str})
m = m.merge(j[["sample_id", "y", "fema_ord", "sfha"]], on="sample_id")
m["es"] = m.oof_prob_mild * 0 + m.oof_prob_Moderate * 1 + m.oof_prob_Severe * 2
m["fema_ord_f"] = m.fema_ord.fillna(m.fema_ord.median())
rows = []
for (fs, mo), g in m.groupby(["feature_set", "model"]):
    b = g.groupby("spatial_block_id").agg(n=("y", "size"), obs=("y", "mean"), es=("es", "mean"), fo=("fema_ord_f", "mean"), sf=("sfha", "mean")); b = b[b.n >= 5]
    rows.append(dict(feature_set=fs, model=mo, blocks=len(b), **{f"model_{k}": v for k, v in rank_eval(b.es, b.obs).items()}, fema_ord_spearman=spearmanr(b.fo, b.obs)[0], fema_sfha_spearman=spearmanr(b.sf, b.obs)[0]))
mm = pd.DataFrame(rows); print("\nMatched subset (n=886) block ranking:\n", mm.round(3).to_string()); mm.to_csv("data/reference/fema_benchmark/fema_ian_matched_block_ranking.csv", index=False)
j[["sample_id", "lon", "lat", "y", "split", "spatial_block_id", "fema_zone", "FLD_ZONE", "ZONE_SUBTY", "SFHA_TF", "STATIC_BFE"]].to_csv("data/reference/fema_benchmark/ian_fema_zones.csv", index=False)
