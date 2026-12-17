"""Multisubject spatial response prior. The person's query fold never contributes to its own templates."""
from raw600 import *
import functools
def center(x,i):return x-x.mean(i,keepdim=True)
def template(mu):
 y=mu.unflatten(1,(40,5));common=y.mean(2)
 dr=center(y,2)
 retinal=rf.regress(dr,'retinal',20)
 motion=src.regression(src.regressor(160,20,'many'),dr,.0062)
 _,tgt=src.axes_decomposition(motion,order='damped',strength=.61)
 return common,dr,.62*retinal+.38*tgt
def orient(tpl,dr,ct=None):
 if ct is None:ct=tpl[0]
 return ct[:,:,None]+dr
def evidence(q,g,ct,d,indices=None):
 return rf.evidence(q,g,ct,{'z':d},20,indices)['z']
def currentg(s):
 scopes(s)
 with np.load(REF/f'cache/bank{s:02}.npz') as a:return lng(a['g'])
def evalbank(s,signal,prefix):
 assert all(v.shape==(25,3600,5) and t.isfinite(v).all() for v in signal.values())
 save(f'cache/{prefix}{s:02}.npz',**{k:v.cpu().numpy() for k,v in signal.items()})
 print('saved',prefix,s,len(signal),flush=True)
def donor(s,r=9):
 # Only ever used by other people. First-fold transform is fixed. All 18 labelled repetitions available in donors.
 with np.load(cachepath(s)) as f:m=gpu((17*f['mu'][0,:,:r]+f['Q'][0,:,:r])/18.)
 return m
def axes():
 b=gpu([[1,0,-1,0,0],[0,1,0,-1,0],[1,-1,1,-1,0],[-1,-1,-1,-1,4],[1,1,1,1,1]])
 return b/b.norm(dim=1,keepdim=True)
def in_axis(x):
 # x n,40,5,r,t -> 5,g,t,n,r
 return t.einsum('ad,ngdrt->agtnr',axes(),x)
def un_axis(x):
 return t.einsum('ad,agtnr->ngdrt',axes(),x)
def shifts(x,lag=(-3,0,3)):
 if not lag:return x
 z=[]
 for q in lag:
  y=x.roll(q,2)
  if q>0:y[:,:,:q]=0.
  if q<0:y[:,:,q:]=0.
  z.append(y)
 return t.cat(z,-1)
def regularized(h,y,settings):
 # h = samples x atoms, y = samples x targets
 norm=(h.square().mean(0,keepdim=True)).clamp_min(1.e-7).sqrt()
 h=h/norm.pow(.5)
 cov=h.mT@h;scale=cov.diagonal().mean();A=h.mT@y
 I=t.eye(len(cov),device='cuda')
 for lam in settings:
  sol=t.linalg.cholesky(cov+I*(lam*scale))
  yield lam,h@t.cholesky_solve(A,sol)
def coupled(h,y,beta,lams,lag=(-3,0,3),groups=None):
 # The same spatial alignment can be shared for horizontal/vertical, centre and common responses.
 if groups is None:groups=[[0,1,2,3]]
 result={v:t.zeros_like(y) for v in lams}
 for grp in groups:
  ix=grp+([4] if beta else [])
  scale=gpu([1.]*len(grp)+([beta] if beta else []))[:,None,None,None,None]
  hh=shifts(h[ix]*scale,lag);target=y[ix]*scale
  flat=hh.flatten(0,2).flatten(1)
  for lam,p in regularized(flat,target.flatten(0,2).flatten(1),lams):
   u=p.reshape(target.shape)
   result[lam][grp]=u[:len(grp)]
 return result
@t.inference_mode()
def experiment(s,donor_mu,tag='couple',r=18,selected=None):
 scopes(s);tic=time.time()
 who=ids(s,ALL);assert s not in who and len(who)==14
 own=fetch(s,r);mu,q=own;g=currentg(s)
 ct,dr,z=template(mu)
 m=donor_mu[lng(np.array(who)-1)]
 center0,d0,z0=template(m)
 # common contraction with the same filter
 common0=rf.inn.from_core(dict(m=m,dt=20)).mean(2)
 fw=ct[:,:,None]+z
 H0=center(in_axis(m.unflatten(1,(40,5))),1)
 H1=center(in_axis(common0[:,:,None]+z0),1)
 Y=center(in_axis(mu.unflatten(1,(40,5))),1)
 FY=in_axis(fw)
 # Patch-independent ERP remains personal, even in the donor-only spatial alignment condition.
 base=evidence(q,g,ct,z)
 vals={'ref':base,'sp16':evidence(q[:,:,:9],g,ct[:,:,:9],z[:,:,:,:9])-base}
 for mode,H,beta,groups,lag in [
 ('shape',H1,0,None,(-3,0,3)),('common',H1,.35,None,(-3,0,3)),
 ('motor',H1,1.25,None,(-3,0,3)),('split',H1,0,[[0,1],[2],[3]],(-3,0,3)),
 ('raw',H0,0,None,(-2,0,2)),('mix',.35*H0+.65*H1,.28,None,(-3,0,3)),
 ('rawC',H0,.62,None,(-2,0,2)),('instant',H1,.35,None,(0,))]:
  if selected and mode not in selected:continue
  for j,(lam,p) in enumerate(coupled(H,Y,beta,[.24,2.5,16.],lag,groups).items()):
   pred=un_axis(p)
   # centered, preserving the individual's stimulus-independent direction effects
   prior=pred+z.mean(1,keepdim=True)
   vals[f'{mode}{j}']=evidence(q,g,ct,prior)-base
   if j==1:
    vals[mode+'avg']=evidence(q,g,ct,.52*z+.48*prior)-base
    vals[mode+'low']=evidence(q[:,:,:6],g,ct[:,:,:6],prior[:,:,:,:6])-evidence(q[:,:,:6],g,ct[:,:,:6],z[:,:,:,:6])
    # correction that does not ask donors to replace existing physiology
    az=rf.regress(pred,'retinal',20)
    vals[mode+'extra']=evidence(q,g,ct,z+.70*(pred-az))-base
 evalbank(s,vals,tag)
 print('timing',s,round(time.time()-tic,2),flush=True)
if __name__=='__main__':
 setup(3)
 names=[int(k) for k in sys.argv[1:]]
 assert set(names)<=set(DEV)
 bank=t.stack([donor(s) for s in ALL])
 for s in names:experiment(s,bank)

