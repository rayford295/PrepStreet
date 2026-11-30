import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score
R=(sys.argv[1] if len(sys.argv)>1 else ".")+"/data/reference"; rng=np.random.default_rng(0)
def boot(a,b,B=5000):
    a=np.asarray(a);b=np.asarray(b);n=len(a);v=[]
    for _ in range(B):
        i=rng.integers(0,n,n); v.append(spearmanr(a[i],b[i])[0])
    return np.nanpercentile(v,[2.5,97.5])
def bootdiff(m,f,o,B=5000):
    m,f,o=map(np.asarray,(m,f,o));n=len(o);v=[]
    for _ in range(B):
        i=rng.integers(0,n,n); v.append(spearmanr(m[i],o[i])[0]-spearmanr(f[i],o[i])[0])
    return np.nanpercentile(v,[2.5,97.5])
print("== 1. rank CIs")
s=pd.read_csv(f"{R}/fema_benchmark/segment_table_v6.csv"); print(len(s), s.columns.tolist())
for c in ["pred","tier","elev"]:
    x=s[c] if c!="elev" else -s[c]; r,p=spearmanr(x,s.obs); print("Milton",c,round(r,3),"p=%.4f"%p,boot(x,s.obs).round(2))
print("Milton diff pred-tier", bootdiff(s.pred,s.tier,s.obs).round(2), "tier unique", s.tier.nunique(), s.tier.describe().round(2).to_dict())
b=pd.read_csv(f"{R}/fema_benchmark/ian_block_table.csv")
for c in ["sfha","model_ae","model_hz_ae"]:
    r,p=spearmanr(b[c],b.obs); print("Ian",c,round(r,3),"p=%.2g"%p,boot(b[c],b.obs).round(2))
print("Ian diff hz_ae-sfha", bootdiff(b.model_hz_ae,b.sfha,b.obs).round(2))
print("== 2. Milton coordinate baseline")
z=pd.read_csv(f"{R}/fema_benchmark/milton_fema_zones.csv"); spl=pd.read_csv(f"{R}/spatial_context/spatial_splits.csv")
ae=pd.read_csv(f"{R}/spatial_context/sample_alphaearth_embeddings.csv")
aec=[c for c in ae.columns if c.startswith("ae") and ae[c].dtype!=object]; print("AE cols",len(aec),aec[:2],aec[-2:])
M=z[["sample_id","lon","lat","y"]].merge(spl[["sample_id","nearest_street_segment_id"]],on="sample_id").merge(ae[["sample_id"]+aec],on="sample_id")
y=M.y.values; g=M.nearest_street_segment_id.values; print(len(M), len(set(g)))
def cv(cols,seed=0):
    A=M[cols].values.astype(float); P=np.zeros((len(y),3)); f=[]
    for tr,te in GroupKFold(5).split(A,y,g):
        m=RandomForestClassifier(n_estimators=500,class_weight="balanced",random_state=seed,n_jobs=-1,min_samples_leaf=2).fit(A[tr],y[tr]); P[te]=m.predict_proba(A[te]); f.append(f1_score(y[te],P[te].argmax(1),average="macro"))
    M["es"]=P@np.array([0,1,2]); sg=M.groupby("nearest_street_segment_id").agg(n=("y","size"),obs=("y","mean"),es=("es","mean")); sg=sg[sg.n>=5]
    return round(np.mean(f),3),round(np.std(f),3),round(f1_score(y,P.argmax(1),average="macro"),3),round(spearmanr(sg.es,sg.obs)[0],3),len(sg)
for name,cols in [("coords only",["lon","lat"]),("AlphaEarth only",aec),("AlphaEarth + coords",aec+["lon","lat"])]:
    print(name, cv(cols))
print("== 3. cross-event AlphaEarth transfer")
ia=pd.read_csv(f"{R}/external_validation/ian_alphaearth_2021.csv",dtype={"sample_id":str}); iz=pd.read_csv(f"{R}/fema_benchmark/ian_fema_zones.csv",dtype={"sample_id":str})
iac=[c for c in ia.columns if c.startswith("ae") and ia[c].dtype!=object]; print("Ian AE cols",len(iac),iac[:2],iac[-2:])
I=iz[["sample_id","y","spatial_block_id"]].merge(ia[["sample_id"]+iac],on="sample_id").dropna(subset=iac)
import re
def key(c): return re.sub(r"^ae\d{4}_","",c)
common=sorted(set(map(key,aec))&set(map(key,iac))); print("common dims",len(common),common[:3],common[-3:])
mc={key(c):c for c in aec}; ic={key(c):c for c in iac}
Xm=M[[mc[k] for k in common]].values; Xi=I[[ic[k] for k in common]].values; yi=I.y.values
def models(): return {"LR":make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=3000)),"RF":RandomForestClassifier(n_estimators=500,class_weight="balanced",random_state=0,n_jobs=-1,min_samples_leaf=2)}
for nm,m in models().items():
    m.fit(Xi,yi); P=m.predict_proba(Xm); M["es"]=P@np.array([0,1,2]); sg=M.groupby("nearest_street_segment_id").agg(n=("y","size"),obs=("y","mean"),es=("es","mean")); sg=sg[sg.n>=5]
    print("Ian->Milton",nm,"macroF1",round(f1_score(y,P.argmax(1),average="macro"),3),"pred dist",np.bincount(P.argmax(1),minlength=3),"segment rho",round(spearmanr(sg.es,sg.obs)[0],3),boot(sg.es,sg.obs,2000).round(2))
for nm,m in models().items():
    m.fit(Xm,y); P=m.predict_proba(Xi); I["es"]=P@np.array([0,1,2]); bg=I.groupby("spatial_block_id").agg(n=("y","size"),obs=("y","mean"),es=("es","mean")); bg=bg[bg.n>=5]
    print("Milton->Ian",nm,"macroF1",round(f1_score(yi,P.argmax(1),average="macro"),3),"pred dist",np.bincount(P.argmax(1),minlength=3),"block rho",round(spearmanr(bg.es,bg.obs)[0],3),len(bg),boot(bg.es,bg.obs,2000).round(2))
