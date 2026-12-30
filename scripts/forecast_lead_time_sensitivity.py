"""Forecast lead-time sensitivity of the NHC hazard features.

Hazard features are rebuilt from the advisories issued at least L hours before
landfall (L = 0, 24, 48, 72, 96) and compared with the full archive, under the
five-fold unit-grouped protocol of scripts/fema_benchmark. An advisory counts by
its issue time, not by the valid time of the forecast it contains; wind-speed
probability cycles are released about three hours after their synoptic time.

Usage (from the repository root):
  python scripts/forecast_lead_time_sensitivity.py milton
  python scripts/forecast_lead_time_sensitivity.py ian --track DIR --wsp DIR
For Ian, DIR are the `processed` folders written by prepstreet.nhc
(`fetch_nhc_products` + `export_nhc_shapefiles`, storm AL092022; WSP cycles
2022092300 to 2022093000); the raw archive is not committed.
"""
import argparse, glob, json, os, re, warnings
import numpy as np, pandas as pd, shapely
from shapely.geometry import shape
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
R = "data/reference"
LANDFALL = {"milton": "2024-10-10 00:30", "ian": "2022-09-28 19:05"}  # UTC, NHC tropical cyclone reports
LEADS = [None, 0, 24, 48, 72, 96]

ap = argparse.ArgumentParser()
ap.add_argument("storm", choices=["milton", "ian"])
ap.add_argument("--track"), ap.add_argument("--wsp"), ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--matched", action="store_true", help="Ian only: repeat on the 886 Mapillary-matched samples (matched-CV protocol)")
a = ap.parse_args()
if a.storm == "milton":
    a.track = a.track or f"{R}/nhc/AL142024/processed"
    a.wsp = a.wsp or f"{R}/nhc/AL142024/extended/processed"
T0 = pd.Timestamp(LANDFALL[a.storm])


def feats(pattern):
    for p in sorted(glob.glob(pattern)):
        for f in json.load(open(p))["features"]:
            if f.get("geometry"):
                yield p, f["properties"], f["geometry"]


def adv_key(x):
    m = re.match(r"0*(\d+)([A-Z]?)", str(x).upper())
    return m.group(1) + m.group(2)


radii = [(p, q, g) for p, q, g in feats(f"{a.track}/geojson/forecast-radii_*_forecastradii.geojson")]
# file name carries the issue hour: ..._al142024_2024100706_forecastradii
issue = {adv_key(re.search(r"_fcst_(\w+?)_al", p).group(1)): pd.to_datetime(re.search(r"_(\d{10})_forecastradii", p).group(1), format="%Y%m%d%H") for p, _, _ in radii}

if a.storm == "milton":
    z = pd.read_csv(f"{R}/fema_benchmark/milton_fema_zones.csv")
    spl = pd.read_csv(f"{R}/spatial_context/spatial_splits.csv")
    D = z[["sample_id", "lon", "lat", "y"]].merge(spl[["sample_id", "nearest_street_segment_id"]], on="sample_id").rename(columns={"nearest_street_segment_id": "unit"})
    ae = pd.read_csv(f"{R}/spatial_context/sample_alphaearth_embeddings.csv")
    old = pd.read_csv(f"{R}/modeling_features/sample_hazard_features.csv")
else:
    z = pd.read_csv(f"{R}/fema_benchmark/ian_fema_zones.csv", dtype={"sample_id": str})
    D = z[["sample_id", "lon", "lat", "y", "spatial_block_id"]].rename(columns={"spatial_block_id": "unit"})
    ae = pd.read_csv(f"{R}/external_validation/ian_alphaearth_2021.csv", dtype={"sample_id": str})
    old = pd.read_csv(f"{R}/external_validation/ian_full_stack/hazard_features/sample_hazard_features.csv", dtype={"sample_id": str})
aec = [c for c in ae.columns if c.startswith("ae") and pd.api.types.is_numeric_dtype(ae[c])]
D = D.merge(ae[["sample_id"] + aec], on="sample_id", how="left")
P = shapely.points(D.lon.values, D.lat.values)


def cover(geom):
    g = shape(geom)
    g = g if g.is_valid else g.buffer(0)
    shapely.prepare(g)
    return shapely.contains(g, P)


cone = [(issue.get(adv_key(q["ADVISNUM"])), cover(g)) for _, q, g in feats(f"{a.track}/geojson/forecast-5day_*_pgn.geojson")]
rad = [(issue[adv_key(q["ADVNUM"])], int(q["RADII"]), int(q["TAU"]), cover(g)) for _, q, g in radii]
wsp = []
for p, q, g in feats(f"{a.wsp}/geojson/*wsp??knt*.geojson"):
    kt = int(re.search(r"wsp(\d\d)knt", p).group(1))
    cyc = pd.to_datetime(re.search(r"_(\d{10})_wsp", p).group(1), format="%Y%m%d%H")
    lab = str(q.get("PERCENTAGE", ""))
    up = 100 if lab.startswith(">") else max([int(v) for v in re.findall(r"\d+", lab)] or [0])
    wsp.append((cyc + pd.Timedelta(hours=3), kt, up, cover(g)))
lo, la = np.radians(D.lon.values), np.radians(D.lat.values)
trk = []
for _, q, g in feats(f"{a.track}/geojson/forecast-5day_*_5day_pts.geojson"):
    x, y = np.radians(g["coordinates"][:2])
    h = np.sin((la - y) / 2) ** 2 + np.cos(la) * np.cos(y) * np.sin((lo - x) / 2) ** 2
    trk.append((issue.get(adv_key(q["ADVISNUM"])), float(q["TAU"]), float(q["MAXWIND"]), 2 * 6371.0088 * np.arcsin(np.sqrt(h))))
print("advisories", len(issue), "first", min(issue.values()), "| cones", len(cone), "radii", len(rad), "wsp", len(wsp), "track points", len(trk), "| unmatched", sum(t[0] is None for t in cone + trk))


def hazard(lead):
    cut = None if lead is None else T0 - pd.Timedelta(hours=lead)
    ok = lambda t: cut is None or (t is not None and t <= cut)
    F = {}
    t = [r for r in trk if ok(r[0])]
    d = np.array([r[3] for r in t]); k = d.argmin(0)
    F["track_min_distance_km"] = d.min(0); F["track_closest_tau"] = np.array([r[1] for r in t])[k]; F["track_closest_wind"] = np.array([r[2] for r in t])[k]
    c = [r[1] for r in cone if ok(r[0])]
    F["cone_count"] = np.sum(c, 0) if c else np.zeros(len(D)); F["cone_covered"] = (F["cone_count"] > 0) * 1
    for kt in (34, 50, 64):
        r = [x for x in rad if x[1] == kt and ok(x[0])]
        n = np.sum([x[3] for x in r], 0) if r else np.zeros(len(D))
        F[f"radii{kt}_count"] = n; F[f"radii{kt}_covered"] = (n > 0) * 1
        F[f"radii{kt}_min_tau"] = np.min([np.where(x[3], x[2], 999) for x in r], 0) if r else np.full(len(D), 999)
        w = [x for x in wsp if x[1] == kt and ok(x[0])]
        F[f"wsp{kt}_max"] = np.max([np.where(x[3], x[2], 0) for x in w], 0) if w else np.zeros(len(D))
        F[f"wsp{kt}_count"] = np.sum([x[3] for x in w], 0) if w else np.zeros(len(D))
    return pd.DataFrame(F).astype(float), len(c)


full, _ = hazard(None)
o = D[["sample_id"]].merge(old, on="sample_id", how="left")
for new, prev in [("track_min_distance_km", "forecast_min_distance_km"), ("cone_count", "forecast_cone_covered_count"), ("radii34_count", "forecast_radii_34kt_covered_count"), ("radii64_count", "forecast_radii_64kt_covered_count"), ("wsp64_max", "wsp_64kt_max_probability_pct"), ("wsp64_count", "wsp_64kt_contour_match_count")]:
    print(f"  check {new}: share equal to committed feature = {np.mean(np.abs(full[new] - o[prev].fillna(0)) < 0.01):.3f}")

MODELS = {
    "LR": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000, C=0.5)),
    "RF": lambda: RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=0, n_jobs=a.jobs, min_samples_leaf=2),
}
y, u = D.y.values, D.unit.values


def evaluate(X):
    best = None
    for m, mk in MODELS.items():
        pr = np.zeros((len(y), 3)); f = []
        for tr, te in GroupKFold(5).split(X, y, u):
            pr[te] = mk().fit(X[tr], y[tr]).predict_proba(X[te]); f.append(f1_score(y[te], pr[te].argmax(1), average="macro"))
        b = pd.DataFrame({"u": u, "y": y, "s": pr @ [0, 1, 2]}).groupby("u").agg(n=("y", "size"), y=("y", "mean"), s=("s", "mean")); b = b[b.n >= 5]
        rec = dict(model=m, macro_f1=np.mean(f), sd=np.std(f), rho=spearmanr(b.s, b.y)[0])
        if best is None or rec["macro_f1"] > best["macro_f1"]: best = rec
    return best


if a.matched:  # matched-CV settings: 400 trees, leaf size three, balanced subsampling
    ids = pd.read_csv(f"{R}/external_validation/ian_pre_mapillary/matched_cv/matched_oof_predictions.csv", dtype={"sample_id": str}, usecols=["sample_id"]).sample_id.unique()
    keep = D.sample_id.isin(ids).values
    MODELS = {"RF": lambda: RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", random_state=42, n_jobs=a.jobs, min_samples_leaf=3)}
    y, u = y[keep], u[keep]
    for lead in (None, 0, 24, 48):
        X = np.c_[hazard(lead)[0].values, D[aec].values][keep]
        print("matched", len(y), "lead", lead, evaluate(X))
    raise SystemExit
rows = []
A = D[aec].values.astype(float)
for lead in LEADS:
    H, n = hazard(lead)
    vary = [c for c in H if H[c].nunique() > 1]
    for name, X in {"hazard": H.values, "hazard + AlphaEarth": np.c_[H.values, A]}.items():
        rows.append(dict(storm=a.storm, lead="full archive" if lead is None else f">= {lead} h", advisories=n, varying_features=len(vary), features=name, **evaluate(X)))
        print(rows[-1], flush=True)
rows.append(dict(storm=a.storm, lead="none", advisories=0, varying_features=0, features="AlphaEarth", **evaluate(A))); print(rows[-1])
os.makedirs(f"{R}/lead_time", exist_ok=True)
pd.DataFrame(rows).round(4).to_csv(f"{R}/lead_time/{a.storm}_lead_time.csv", index=False)
