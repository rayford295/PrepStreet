import sys, re, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score
R=(sys.argv[1] if len(sys.argv)>1 else ".")+"/data/reference"
z=pd.read_csv(f"{R}/fema_benchmark/milton_fema_zones.csv"); spl=pd.read_csv(f"{R}/spatial_context/spatial_splits.csv")
ae=pd.read_csv(f"{R}/spatial_context/sample_alphaearth_embeddings.csv"); aec=[c for c in ae.columns if c.startswith("ae") and ae[c].dtype!=object]
M=z[["sample_id","lon","lat","y"]].merge(spl[["sample_id","nearest_street_segment_id"]],on="sample_id").merge(ae[["sample_id"]+aec],on="sample_id").rename(columns={"nearest_street_segment_id":"unit"})
ia=pd.read_csv(f"{R}/external_validation/ian_alphaearth_2021.csv",dtype={"sample_id":str}); iz=pd.read_csv(f"{R}/fema_benchmark/ian_fema_zones.csv",dtype={"sample_id":str})
iac=[c for c in ia.columns if c.startswith("ae") and ia[c].dtype!=object]
I=iz[["sample_id","lon","lat","y","spatial_block_id"]].merge(ia[["sample_id"]+iac],on="sample_id").dropna(subset=iac).rename(columns={"spatial_block_id":"unit"})
def run(D,cols,folds,seed=0):
    A=D[cols].values.astype(float); y=D.y.values; P=np.zeros((len(y),3)); f=[]
    for k in sorted(set(folds)):
        te=folds==k; tr=~te
        m=RandomForestClassifier(n_estimators=500,class_weight="balanced",random_state=seed,n_jobs=-1,min_samples_leaf=2).fit(A[tr],y[tr]); P[te]=m.predict_proba(A[te]); f.append(f1_score(y[te],P[te].argmax(1),average="macro"))
    es=P@np.array([0,1,2]); u=pd.DataFrame({"u":D.unit.values,"y":y,"es":es}).groupby("u").agg(n=("y","size"),obs=("y","mean"),es=("es","mean")); u=u[u.n>=5]
    return "macroF1 %.3f±%.3f | unit rho %.3f (n=%d)"%(np.mean(f),np.std(f),spearmanr(u.es,u.obs)[0],len(u))
for nm,D,c in [("Milton",M,aec),("Ian",I,iac)]:
    gk=np.zeros(len(D),int)
    for k,(tr,te) in enumerate(GroupKFold(5).split(D,D.y,D.unit)): gk[te]=k
    km=KMeans(5,n_init=10,random_state=0).fit_predict(D[["lon","lat"]].values*np.array([np.cos(np.deg2rad(D.lat.mean())),1]))
    print(nm,"region sizes",np.bincount(km), "units split across regions:", (pd.Series(km).groupby(D.unit.values).nunique()>1).sum())
    for fn,fo in [("unit-grouped",gk),("5 contiguous regions",km)]:
        for sn,cols in [("coords",["lon","lat"]),("AlphaEarth",c),("AlphaEarth+coords",c+["lon","lat"])]:
            print("  ",nm,fn,sn,run(D,cols,fo))
