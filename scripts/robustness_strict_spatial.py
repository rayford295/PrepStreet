"""Stricter robustness checks (2026-12).

1. Region-blocked CV with whole units: k-means on unit centroids, so no segment or
   block is split across regions; training samples within 60 m of any test sample
   are dropped (the AlphaEarth neighborhood mean has a 30 m radius).
2. Per-region results and a spatial block bootstrap for unit-level Spearman rho.
3. Cross-event transfer with constant-class baselines, predicted-class counts, and a
   prevalence-matched diagnostic (classes assigned by rank to match the target
   class shares; uses target prevalence only).
Reads tracked data only. Usage: python scripts/robustness_strict_spatial.py [repo_root]
"""
import sys, re, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy.stats import spearmanr
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
R=(sys.argv[1] if len(sys.argv)>1 else ".")+"/data/reference"; rng=np.random.default_rng(0)
z=pd.read_csv(f"{R}/fema_benchmark/milton_fema_zones.csv"); spl=pd.read_csv(f"{R}/spatial_context/spatial_splits.csv")
ae=pd.read_csv(f"{R}/spatial_context/sample_alphaearth_embeddings.csv"); aec=[c for c in ae.columns if c.startswith("ae") and ae[c].dtype!=object]
M=z[["sample_id","lon","lat","y"]].merge(spl[["sample_id","nearest_street_segment_id"]],on="sample_id").merge(ae[["sample_id"]+aec],on="sample_id").rename(columns={"nearest_street_segment_id":"unit"})
ia=pd.read_csv(f"{R}/external_validation/ian_alphaearth_2021.csv",dtype={"sample_id":str}); iz=pd.read_csv(f"{R}/fema_benchmark/ian_fema_zones.csv",dtype={"sample_id":str})
iac=[c for c in ia.columns if c.startswith("ae") and ia[c].dtype!=object]
I=iz[["sample_id","lon","lat","y","spatial_block_id"]].merge(ia[["sample_id"]+iac],on="sample_id").dropna(subset=iac).rename(columns={"spatial_block_id":"unit"}).reset_index(drop=True)
def xy(D):
    lat0=np.deg2rad(D.lat.mean()); return np.c_[(D.lon.values-D.lon.mean())*111320*np.cos(lat0),(D.lat.values-D.lat.mean())*110540]
def rf(seed=0): return RandomForestClassifier(n_estimators=500,class_weight="balanced",random_state=seed,n_jobs=-1,min_samples_leaf=2)
def units(D,es):
    u=pd.DataFrame({"u":D.unit.values,"y":D.y.values,"es":es}).groupby("u").agg(n=("y","size"),obs=("y","mean"),es=("es","mean")); return u[u.n>=5]
def block_boot(u,blocks,B=4000,cols=("es",)):
    ids=np.unique(blocks); out={c:[] for c in cols}; out["diff"]=[]
    for _ in range(B):
        pick=rng.choice(ids,len(ids)); idx=np.concatenate([np.where(blocks==b)[0] for b in pick])
        if len(idx)<8: continue
        r=[spearmanr(u[c].values[idx],u.obs.values[idx])[0] for c in cols]
        for c,v in zip(cols,r): out[c].append(v)
        if len(cols)==2: out["diff"].append(r[0]-r[1])
    return {k:np.round(np.nanpercentile(v,[2.5,97.5]),2) for k,v in out.items() if v}
def strict(name,D,cols_ae,K=5,buffer_m=60):
    P=xy(D); cen=pd.DataFrame(P,columns=["x","y_"]).groupby(D.unit.values).mean()
    reg_u=pd.Series(KMeans(K,n_init=10,random_state=0).fit_predict(cen.values),index=cen.index); reg=reg_u.loc[D.unit.values].values
    print(f"\n== {name}: whole-unit regions, {buffer_m} m buffer; region sizes {np.bincount(reg)}; units split: {(pd.Series(reg).groupby(D.unit.values).nunique()>1).sum()}")
    res={}
    for fs,cols in [("coords",["lon","lat"]),("AlphaEarth",cols_ae)]:
        A=D[cols].values.astype(float); y=D.y.values; pr=np.zeros((len(y),3)); f=[]; dropped=0
        for k in range(K):
            te=reg==k; tr=~te; d,_=cKDTree(P[te]).query(P[tr]); keep=np.where(tr)[0][d>=buffer_m]; dropped+=tr.sum()-len(keep)
            pr[te]=rf().fit(A[keep],y[keep]).predict_proba(A[te]); f.append(f1_score(y[te],pr[te].argmax(1),average="macro"))
        es=pr@np.array([0,1,2]); u=units(D,es); res[fs]=u
        per=[]
        for k in range(K):
            uk=u[reg_u.loc[u.index].values==k]; per.append("%d:%.2f(n=%d)"%(k,spearmanr(uk.es,uk.obs)[0],len(uk)) if len(uk)>=5 else "%d:n/a(n=%d)"%(k,len(uk)))
        print(f"  {fs}: macroF1 {np.mean(f):.3f}±{np.std(f):.3f} per-region F1 {np.round(f,2)}; unit rho {spearmanr(u.es,u.obs)[0]:.3f} (n={len(u)}); within-region rho {per}; train samples dropped by buffer {dropped}")
    u=res["AlphaEarth"].copy(); u["co"]=res["coords"].es
    bl=KMeans(10,n_init=10,random_state=0).fit_predict(cen.loc[u.index].values)
    print("  spatial block bootstrap (10 blocks of units) 95% CI: ",block_boot(u.rename(columns={"es":"ae"}),bl,cols=("ae","co")))
    return cen
cm=strict("Horseshoe Beach",M,aec); ci=strict("Ian",I,iac)
print("\n== Block-bootstrap CIs for the Table 6/7 comparisons (10 spatial blocks of units)")
s=pd.read_csv(f"{R}/fema_benchmark/segment_table_v6.csv").set_index("nearest_street_segment_id"); bl=KMeans(10,n_init=10,random_state=0).fit_predict(cm.loc[s.index].values)
print("  HSB model vs FEMA tier:",block_boot(s.rename(columns={"pred":"model"}),bl,cols=("model","tier")))
b=pd.read_csv(f"{R}/fema_benchmark/ian_block_table.csv"); bl=KMeans(10,n_init=10,random_state=0).fit_predict(b[["lon","lat"]].values)
print("  Ian model vs SFHA share:",block_boot(b.rename(columns={"model_hz_ae":"model"}),bl,cols=("model","sfha")))
print("\n== Cross-event transfer diagnostics")
key=lambda c:re.sub(r"^ae\d{4}_","",c); mc={key(c):c for c in aec}; ic={key(c):c for c in iac}; common=sorted(mc)
def const_f1(y): return max(f1_score(y,np.full(len(y),c),average="macro") for c in (0,1,2))
def prev_match(es,y):
    order=np.argsort(es,kind="stable"); n=len(y); cuts=np.cumsum(np.bincount(y,minlength=3))[:2]; pred=np.zeros(n,int); pred[order[cuts[0]:cuts[1]]]=1; pred[order[cuts[1]:]]=2; return f1_score(y,pred,average="macro")
for nm,(S,T,sc,tc) in {"Ian->HSB":(I,M,ic,mc),"HSB->Ian":(M,I,mc,ic)}.items():
    Xs=S[[sc[k] for k in common]].values; Xt=T[[tc[k] for k in common]].values
    for mn,m in [("LR",make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=3000))),("RF",rf())]:
        P=m.fit(Xs,S.y.values).predict_proba(Xt); es=P@np.array([0,1,2]); u=units(T,es)
        print(f"  {nm} {mn}: macroF1 {f1_score(T.y.values,P.argmax(1),average='macro'):.3f} (best constant {const_f1(T.y.values):.3f}); predicted counts {np.bincount(P.argmax(1),minlength=3)}; prevalence-matched macroF1 {prev_match(es,T.y.values):.3f}; unit rho {spearmanr(u.es,u.obs)[0]:.3f}")
print("  label shares  HSB",np.round(np.bincount(M.y)/len(M),3)," Ian",np.round(np.bincount(I.y)/len(I),3))
