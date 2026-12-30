"""Cross-event transfer with zero or a few labeled units of the target hurricane.

For each repeat, k units (street segments or 0.005-degree blocks) of the target
event are drawn at random and treated as inspected. Test samples are all other
units, minus samples within 60 m of an inspected one. Four uses of the labels:
  source only      trained on the other hurricane, no target label
  rank + shares    source-only score, classes cut by rank at the class shares of the k units
  source + target  trained on both events, each event given equal total weight
  target only      trained on the k units alone
AlphaEarth features, random forest; 20 repeats; design fixed before any run.
Usage: python scripts/few_label_transfer.py {milton,ian} [n_jobs]   (the target event)
"""
import os, re, sys, warnings
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")
R = "data/reference"
target, jobs = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
KS, REPS = (2, 5, 10, 20), 20
key = lambda c: re.sub(r"^ae\d{4}_", "", c)


def load(event):
    if event == "milton":
        z = pd.read_csv(f"{R}/fema_benchmark/milton_fema_zones.csv")[["sample_id", "lon", "lat", "y"]]
        s = pd.read_csv(f"{R}/spatial_context/spatial_splits.csv")[["sample_id", "nearest_street_segment_id"]]
        D, ae = z.merge(s, on="sample_id"), pd.read_csv(f"{R}/spatial_context/sample_alphaearth_embeddings.csv")
        D = D.rename(columns={"nearest_street_segment_id": "unit"})
    else:
        D = pd.read_csv(f"{R}/fema_benchmark/ian_fema_zones.csv", dtype={"sample_id": str})[["sample_id", "lon", "lat", "y", "spatial_block_id"]].rename(columns={"spatial_block_id": "unit"})
        ae = pd.read_csv(f"{R}/external_validation/ian_alphaearth_2021.csv", dtype={"sample_id": str})
    cols = sorted([c for c in ae if c.startswith("ae") and pd.api.types.is_numeric_dtype(ae[c])], key=key)
    D = D.merge(ae[["sample_id"] + cols], on="sample_id").dropna(subset=cols).reset_index(drop=True)
    lat0 = np.radians(D.lat.mean())
    return D, D[cols].values, D.y.values, np.c_[D.lon * 111320 * np.cos(lat0), D.lat * 110540]


def prob(X, y, w, Xt, seed):
    m = RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2, random_state=seed, n_jobs=jobs).fit(X, y, sample_weight=w)
    p = np.zeros((len(Xt), 3)); p[:, m.classes_] = m.predict_proba(Xt)
    return p


S, Xs, ys, _ = load("ian" if target == "milton" else "milton")
T, Xt, yt, xy = load(target)
size = T.groupby("unit").size(); pool = size[size >= 5].index.values
base = prob(Xs, ys, None, Xt, 0)


def score(p, te, cls=None):
    cls = p.argmax(1) if cls is None else cls
    b = pd.DataFrame({"u": T.unit.values[te], "y": yt[te], "s": p @ [0, 1, 2]}).groupby("u").agg(n=("y", "size"), y=("y", "mean"), s=("s", "mean")); b = b[b.n >= 5]
    return f1_score(yt[te], cls, average="macro"), spearmanr(b.s, b.y)[0]


rows = []
for k in KS:
    for rep in range(REPS):
        rng = np.random.default_rng(1000 * k + rep)
        lab = T.unit.isin(rng.choice(pool, k, replace=False)).values
        far = cKDTree(xy[lab]).query(xy)[0] >= 60
        te = np.where(~lab & far)[0]; li = np.where(lab)[0]
        sh = np.bincount(yt[li], minlength=3) / len(li)
        rk = pd.Series(base[te] @ [0, 1, 2]).rank(method="first").values / len(te)
        cls = (rk > sh[0]).astype(int) + (rk > sh[0] + sh[1])
        w = np.r_[np.full(len(ys), 1 / len(ys)), np.full(len(li), 1 / len(li))] * len(ys)
        out = {
            "source only": score(base[te], te),
            "rank + shares": score(base[te], te, cls),
            "source + target": score(prob(np.r_[Xs, Xt[li]], np.r_[ys, yt[li]], w, Xt[te], rep), te),
            "target only": score(prob(Xt[li], yt[li], None, Xt[te], rep), te),
        }
        const = max(f1_score(yt[te], np.full(len(te), c), average="macro") for c in range(3))
        rows += [dict(target=target, k=k, rep=rep, labeled=len(li), test=len(te), const=const, method=m, macro_f1=f, rho=r) for m, (f, r) in out.items()]
df = pd.DataFrame(rows)
os.makedirs(f"{R}/few_label_transfer", exist_ok=True)
df.round(4).to_csv(f"{R}/few_label_transfer/{target}.csv", index=False)
g = df.groupby(["k", "method"], sort=False).agg(labeled=("labeled", "median"), test=("test", "median"), const=("const", "mean"), f1=("macro_f1", "mean"), f1_sd=("macro_f1", "std"), rho=("rho", "mean"), rho_sd=("rho", "std"))
print(target, "units", len(pool)); print(g.round(3).to_string())
