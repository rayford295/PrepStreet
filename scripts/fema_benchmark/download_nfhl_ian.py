"""Download FEMA NFHL flood-hazard polygons over the Hurricane Ian (CVIAN) sample extent."""
import json, time, requests, pandas as pd
URL = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28/query"
ian = pd.read_csv("data/reference/external_validation/ian_alphaearth_locations.csv")
bbox = f"{ian.lon.min()-0.01},{ian.lat.min()-0.01},{ian.lon.max()+0.01},{ian.lat.max()+0.01}"
feats, off, N = [], 0, 250
while True:
    p = dict(geometry=bbox, geometryType="esriGeometryEnvelope", inSR=4326, spatialRel="esriSpatialRelIntersects",
             outFields="FLD_ZONE,ZONE_SUBTY,SFHA_TF,STATIC_BFE", returnGeometry="true", outSR=4326, geometryPrecision=6,
             f="geojson", resultOffset=off, resultRecordCount=N, orderByFields="OBJECTID")
    for attempt in range(5):
        try:
            j = requests.get(URL, params=p, timeout=300).json(); break
        except Exception as e:
            print("retry", off, attempt, str(e)[:80]); time.sleep(5 * (attempt + 1)); j = None
    if j is None: raise SystemExit(f"gave up at offset {off}")
    fs = j.get("features", []); feats += fs; print(off, len(fs), flush=True)
    if len(fs) < N: break
    off += N
json.dump({"type": "FeatureCollection", "features": feats}, open("data/reference/fema_benchmark/nfhl_ian.geojson", "w"))
print("total", len(feats))
