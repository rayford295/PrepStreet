"""Embedding-year sensitivity for the Milton case (added 2026-12-09).

The 2023 AlphaEarth composite includes observations made after Hurricane Idalia
(2023-08-30). This script samples the 2022 composite, which predates Idalia, Helene
and Milton, and repeats the unit-grouped AlphaEarth-only model of Table 8.

The embeddings are read from the public Cloud-Optimized GeoTIFF mirror
(Source Cooperative, tge-labs/aef), so no Earth Engine account is needed. The
2023 composite is sampled the same way and compared with the tracked Earth Engine
features to validate the extraction.

Run from the repository root (needs rasterio, pyproj, scikit-learn):
    python scripts/alphaearth_year_sensitivity.py
"""
import os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
import rasterio
from rasterio.windows import Window
from pyproj import Transformer
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
CACHE = os.path.join(REPO, "outputs", "alphaearth_cog"); os.makedirs(CACHE, exist_ok=True)
BASE = "/vsicurl/https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/tge-labs/aef/v1/annual"
TILES = {2022: "2022/17N/xkd9zzfzc6tychluv-0000008192-0000008192.tiff",
         2023: "2023/17N/x84w5jroo66mo57nk-0000008192-0000008192.tiff"}

def fetch(year):
    """Read the Horseshoe Beach window of one annual tile (rows run south to north)."""
    path = f"{CACHE}/hsb_{year}.npz"
    if not os.path.exists(path):
        with rasterio.open(f"{BASE}/{TILES[year]}") as ds:
            T = ds.transform; tr = Transformer.from_crs(4326, ds.crs, always_xy=True)
            xa, ya = tr.transform(-83.302, 29.430); xb, yb = tr.transform(-83.272, 29.454)
            c0 = int((min(xa, xb) - T.c) / T.a) - 10; c1 = int((max(xa, xb) - T.c) / T.a) + 10
            r0 = int((min(ya, yb) - T.f) / T.e) - 10; r1 = int((max(ya, yb) - T.f) / T.e) + 10
            np.savez_compressed(path, a=ds.read(window=Window(c0, r0, c1 - c0, r1 - r0)), x0=T.c + c0 * T.a, y0=T.f + r0 * T.e, res=T.a)
    return path
R = REPO + "/data/reference"
z = pd.read_csv(f"{R}/fema_benchmark/milton_fema_zones.csv"); spl = pd.read_csv(f"{R}/spatial_context/spatial_splits.csv")
ae = pd.read_csv(f"{R}/spatial_context/sample_alphaearth_embeddings.csv"); aec = [c for c in ae.columns if c.startswith("ae") and ae[c].dtype != object]
M = z[["sample_id", "lon", "lat", "y"]].merge(spl[["sample_id", "nearest_street_segment_id"]], on="sample_id").merge(ae[["sample_id"] + aec], on="sample_id").rename(columns={"nearest_street_segment_id": "unit"})
tr = Transformer.from_crs(4326, 32617, always_xy=True); X, Y = tr.transform(M.lon.values, M.lat.values)

def sample(npz, sub=10, radius=30.0):
    d = np.load(npz); a = d["a"].astype(float); x0, y0, res = float(d["x0"]), float(d["y0"]), float(d["res"])
    a = np.sign(a) * (np.abs(a) / 127.5) ** 2          # de-quantize int8 -> [-1, 1]
    col = np.floor((X - x0) / res).astype(int); row = np.floor((Y - y0) / res).astype(int)
    pt = a[:, row, col].T
    off = (np.arange(sub) + 0.5) / sub * res; nb = np.zeros_like(pt); k = int(radius // res) + 1
    for i in range(len(X)):
        acc = np.zeros(64); wsum = 0.0
        for dr in range(-k, k + 1):
            for dc in range(-k, k + 1):
                r, c = row[i] + dr, col[i] + dc
                xs = x0 + c * res + off; ys = y0 + r * res + off
                w = ((xs[None, :] - X[i]) ** 2 + (ys[:, None] - Y[i]) ** 2 <= radius ** 2).mean()
                if w > 0: acc += w * a[:, r, c]; wsum += w
        nb[i] = acc / wsum
    return np.hstack([pt, nb])

def run(A, folds, seed=0):
    y = M.y.values; P = np.zeros((len(y), 3)); f = []
    for k in sorted(set(folds)):
        te = folds == k
        m = RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=seed, n_jobs=-1, min_samples_leaf=2).fit(A[~te], y[~te])
        P[te] = m.predict_proba(A[te]); f.append(f1_score(y[te], P[te].argmax(1), average="macro"))
    es = P @ np.array([0, 1, 2]); u = pd.DataFrame({"u": M.unit.values, "y": y, "es": es}).groupby("u").agg(n=("y", "size"), obs=("y", "mean"), es=("es", "mean")); u = u[u.n >= 5]
    return "macro-F1 %.3f ± %.3f | segment rho %.3f (n=%d)" % (np.mean(f), np.std(f), spearmanr(u.es, u.obs)[0], len(u))

gk = np.zeros(len(M), int)
for k, (a_, te) in enumerate(GroupKFold(5).split(M, M.y, M.unit)): gk[te] = k
km = KMeans(5, n_init=10, random_state=0).fit_predict(M[["lon", "lat"]].values * np.array([np.cos(np.deg2rad(M.lat.mean())), 1]))
feats = {"repo 2023 (Earth Engine)": M[aec].values.astype(float)}
for yr in (2023, 2022): feats[f"COG {yr}"] = sample(fetch(yr))
ref = feats["repo 2023 (Earth Engine)"]
for nm, A in feats.items():
    if nm != "repo 2023 (Earth Engine)":
        print(nm, "vs repo 2023: point corr %.4f, max|diff| %.4f; nbhd corr %.4f, max|diff| %.4f" % (
            np.corrcoef(A[:, :64].ravel(), ref[:, :64].ravel())[0, 1], np.abs(A[:, :64] - ref[:, :64]).max(),
            np.corrcoef(A[:, 64:].ravel(), ref[:, 64:].ravel())[0, 1], np.abs(A[:, 64:] - ref[:, 64:]).max()))
    print("  ", nm, "| unit-grouped  |", run(A, gk)); print("  ", nm, "| region-blocked, no buffer |", run(A, km))
