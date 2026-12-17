"""Single command interface for the 66-electrode, fixed 200-choice controller.
All current inputs are functions of the prefixes and the earlier fixed calibration. Only evaluate() gets query labels.
"""
from engine600 import *
from pathlib import Path
SEEDS=[928,1239,404]
def panel_names(s):
 return [j for j in ALL if (j-s)%5!=0]
def acquire(s,with_panel=True):
 a,c=assemble(s)
 if with_panel:
  pred=[load(f'cache/dual_{s:02}_{j}.npz') for j in SEEDS]
  assert all(w['donors'].tolist()==panel_names(s) for w in pred)
  for k,dest in [('adj','adj'),('win','win'),('duration','cost')]:
   q=np.mean([w[k] for w in pred],axis=0)
   a['panel_'+dest]=q if k=='adj' else q.mean(-1)
 return a,c
def forward(a,c,owner,**settings):
 z=passes(a,c,owner,**settings)
 if 'panel_adj' in a:
  vals=tuple(a['panel_'+j] for j in ['adj','win','cost'])
  other=expected(z['z0'],vals,.80)
  z['comparison']=other
  z['extra']=np.tanh(.50*other['ratio'])-np.tanh(.50*z['rec']['ratio'])
 return z
def total(z,*,panel=0.,**coeff):
 raw=weigh(z,**coeff)
 if panel:return raw+panel*z['extra']
 return raw
def current(z,cut,**coeff):
 t=len(z['h'])-1
 assert 0<=t<=24
 value=total(z,**coeff)[t]
 assert np.isfinite(value).all()
 return z['h'][t],value,((value<=cut)|(t==24))
def stop(z,cut,**coeff):
 v=total(z,**coeff)
 assert len(v)==25 and v.shape==z['h'].shape and np.isfinite(v).all()
 k=first(v,cut)
 return z['h'][k,np.arange(len(k))],k,v
def direct(s):
 scopes(s)
 with np.load(REF/f'direct/contrast_ext{s:02}.npz') as l:
  h=l['direct_grid'].astype(int)
  r=l['direct_r_ext']
  k=first(r)
  assert np.array_equal(k,l['direct_k_ext']) and np.array_equal(l['hier_grid'],old(s)[0])
  return h,r,k,h[k,A]
def verified_reference(s,a,b):
 from facts600 import read_direct,risk
 h,r,k,p=old(s)
 assert np.array_equal(h,b['z0']['ref']) and np.array_equal(r<=.70,b['z0']['oldrisk']<=.70)
 assert np.allclose(r,b['z0']['oldrisk'],rtol=0,atol=1.e-6)
 x=features(s)
 hdr,rd,kd,pd=direct(s)
 v,p0,_=update(x,read_direct(s))
 assert np.array_equal(hdr,choose(x,v))
 score,_=risk(x,v,p0)
 assert np.array_equal(kd,first(score)) and np.max(np.abs(score-rd))<1e-6
 hp,rp,kp,pp=old(s,'pool_ext')
 rv,_=risk(x,a['v'],a['q'])
 assert np.array_equal(hp,h) and np.array_equal(kp,first(rv)) and np.max(np.abs(rp-rv))<1e-6
 return h,r,k,p
