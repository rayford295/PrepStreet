"""Recompute Ian block-level expected severity (hazard + AlphaEarth, grouped 5-fold CV as in scripts/fema_benchmark/fema_ian.py)."""
import glob, sys, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score
from scipy.stats import spearmanr
R = sys.argv[1] + "/data/reference/external_validation"; FB = sys.argv[1] + "/data/reference/fema_benchmark"; OUT = sys.argv[2]
j = pd.read_csv(f"{FB}/ian_fema_zones.csv", dtype={"sample_id": str})
ae = pd.read_csv(f"{R}/ian_alphaearth_2021.csv", dtype={"sample_id": str})
aecols = [c for c in ae.columns if c.startswith("ae") and pd.api.types.is_numeric_dtype(ae[c])]
hz = pd.concat([pd.read_csv(f, dtype={"sample_id": str}) for f in glob.glob(f"{R}/ian_full_stack/hazard_features/*.csv")]).drop_duplicates("sample_id")
hazc = [c for c in hz.columns if c != "sample_id" and pd.api.types.is_numeric_dtype(hz[c]) and not c.lower().startswith(("best", "bt_")) and c not in ("lon", "lat", "label")]
j["sfha"] = (j.SFHA_TF == "T").astype(float)
X = j.merge(ae[["sample_id"] + aecols], on="sample_id", how="left").merge(hz[["sample_id"] + hazc], on="sample_id", how="left")
y = X.y.values; groups = X.spatial_block_id.values; gkf = GroupKFold(n_splits=5)
out = {}
for name, cols in {"AlphaEarth": aecols, "Hazard + AlphaEarth": hazc + aecols}.items():
    A = X[cols].values.astype(float); best = None
    for mname, mk in [("LR", lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000, C=0.5))),
                      ("RF", lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=0, n_jobs=-1, min_samples_leaf=2)))]:
        P = np.zeros((len(y), 3)); f1s = []
        for tr, te in gkf.split(A, y, groups):
            m = mk(); m.fit(A[tr], y[tr]); P[te] = m.predict_proba(A[te]); f1s.append(f1_score(y[te], P[te].argmax(1), average="macro"))
        if best is None or np.mean(f1s) > best[0]: best = (np.mean(f1s), mname, P)
    print(name, best[1], round(best[0], 3), flush=True); X[f"es_{name}"] = best[2] @ np.array([0, 1, 2])
blk = X.groupby("spatial_block_id").agg(n=("y", "size"), obs=("y", "mean"), lon=("lon", "mean"), lat=("lat", "mean"), sfha=("sfha", "mean"),
                                        model_ae=("es_AlphaEarth", "mean"), model_hz_ae=("es_Hazard + AlphaEarth", "mean"))
blk = blk[blk.n >= 5]; print("blocks", len(blk))
for c in ["sfha", "model_ae", "model_hz_ae"]: print(c, round(spearmanr(blk[c], blk.obs)[0], 3))
blk.to_csv(OUT, index=True)
