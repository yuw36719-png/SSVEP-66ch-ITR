"""Subject-private sufficient statistics for donor embedding, no selected labels or stopping events."""
from covtime600 import *
def pv(s):return Path(f'cache/contrast{s:02}.npz')
def bank(s):
 with np.load(REF/f'cache/bank{s:02}.npz') as f:return lng(f['g'])
def analyze(tr,q,nu,med,g):
 re,y,c,d=process(tr,q,nu,med)
 # Compare first-order contributions with and without state-dependent noise.
 U,ct,dr=forecast_templates(tr,18);orig=U[:,None]@q
 raw=evidence(orig[:,:,:15],g,ct[:,:,:15],dr[:,:,:,:15])
 root=variance_core(None,tr,q,nu,med,configurations()['root'],g,None)[15]
 out={'ref':raw,'root':root,'shift':root-raw}
 for k in [3,7]:
  out[f'sub{k}']=evidence(y[:,:,:k],g,c[:,:,:k],d[:,:,:,:k])
  out[f'contrast{k}']=out[f'sub{k}']-evidence(orig[:,:,:k],g,ct[:,:,:k],dr[:,:,:,:k])
 for p in [5,8]:
  settings=[(0,[13]),(13,[13,30]),(40,[13])]
  out.update(spectral(re,y,c,d,g,p,settings))
 return out
@t.inference_mode()
def prepare(s):
 assert s in ALL
 if pv(s).exists():return
 setup(42);tic=time.time()
 W,u,meta=data(s);g=bank(s);rows=[]
 for start in range(0,18,3):
  ix=list(range(start,start+3));tr,q=calibrated(u,meta['P24'][ix]@W[ix],ix)
  a=analyze(tr,q,meta['nu24'][ix],meta['med24'][ix],g[:,start*200:(start+3)*200])
  rows.append(a)
 out={k:t.cat([a[k] for a in rows],1).cpu().numpy() for k in rows[0]}
 assert all(z.shape==(25,3600,5) and np.isfinite(z).all() for z in out.values())
 save(pv(s),**out)
 print('contrast',s,round(time.time()-tic,2),flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:prepare(int(s))
