"""Download NOAA NGS emergency-response aerial tiles over Horseshoe Beach and build mosaics.
Layers: 20230831a (post-Idalia), 20241002c (post-Helene, pre-Milton). Public tiles, no key.
Usage: python noaa_mosaic.py OUT_DIR [zoom]
"""
import sys, math, io, os, urllib.request, concurrent.futures as cf
from PIL import Image
out=sys.argv[1]; z=int(sys.argv[2]) if len(sys.argv)>2 else 19; os.makedirs(out,exist_ok=True)
W,E,S_,N=-83.2960,-83.2810,29.4365,29.4462
def tx(lon): return int((lon+180)/360*2**z)
def ty(lat): return int((1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*2**z)
x0,x1,y0,y1=tx(W),tx(E),ty(N),ty(S_)
def get(a):
    layer,x,y=a
    try: b=urllib.request.urlopen(urllib.request.Request(f"https://stormscdn.ngs.noaa.gov/{layer}-rgb/{z}/{x}/{y}",headers={"User-Agent":"Mozilla/5.0"}),timeout=30).read()
    except Exception: b=b""
    return x,y,b
for layer in ("20230831a","20241002c"):
    jobs=[(layer,x,y) for x in range(x0,x1+1) for y in range(y0,y1+1)]
    with cf.ThreadPoolExecutor(12) as ex: res=list(ex.map(get,jobs))
    im=Image.new("RGB",((x1-x0+1)*256,(y1-y0+1)*256),"white"); n=0
    for x,y,b in res:
        if len(b)>200: im.paste(Image.open(io.BytesIO(b)).convert("RGB"),((x-x0)*256,(y-y0)*256)); n+=1
    im.save(f"{out}/hsb_{layer}_z{z}.jpg",quality=90); print(layer,"tiles",len(jobs),"with imagery",n,im.size)
open(f"{out}/georef_z{z}.txt","w").write(f"z={z} x0={x0} y0={y0} x1={x1} y1={y1} (XYZ web-mercator tiles, 256 px)\n")
