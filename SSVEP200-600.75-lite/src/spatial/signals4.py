"""Features for the personal spatial specialist. No 14-person scores are used as training inputs."""
from retfield import *
import own5 as own
import lagfield as lag
def netpath(s):return Path(f'cache/bank{s:02}.npz')
def centered(x):return x-x.mean(-1,keepdims=True)
def norm(x,k=1.):return np.arcsinh(x/k)
def scene(full,g,layout='real'):
 # The scene has four possible radial translations. The fifth node is its origin.
 # For each query get only the predicted patch from its personal observer.
 F=full.reshape(*g.shape,40,5)
 ix=np.arange(len(g))[:,None];j=np.arange(g.shape[1])
 z=F.mean(-1);u=(z-z.mean(-1,keepdims=True))/(.2+z.std(-1,keepdims=True))
 dx=np.array([1,0,-1,0]);dy=np.array([0,1,0,-1])
 rows=[]
 for mirror,mask in [(0,0),(1,1),(2,2)]:
  if mirror==0:dc,dr=dx,dy
  if mirror==1:dc,dr=dx+np.roll(dx,-1),dy+np.roll(dy,-1)
  if mirror==2:dc,dr=2*dx,2*dy
  tx=g[...,None]%8+dc;ty=g[...,None]//8+dr
  valid=(tx>=0)&(tx<8)&(ty>=0)&(ty<5)
  nb=np.clip(ty*8+tx,0,39)
  f=F[ix[...,None],j[:,None],nb]
  v=u[ix[...,None],j[:,None],nb]
  w=norm(centered(f),4)
  idx=np.arange(4)
  a=w[...,idx,idx];b=w[...,idx,(idx+2)%4]
  vals=[v,a-b,w[...,4],a+b-2*w[...,4],valid*1.]
  for val in vals:
   r=val*valid
   if mirror==1:r=.5*(r+np.roll(r,1,-1))
   rows.append(np.concatenate([r,r.mean(-1,keepdims=True)],-1))
 return rows
def lag_features(s):
 v=dict(np.load(lag.p3(s)))
 out=[]
 for group in ['high','mid','all']:
  origin=v[group+'0']
  out.append(norm(origin,4))
  for k in ['1common','1post','1gain','1dir','2dir']:
   out.append(norm(v[group+k]-origin,1.5))
 with np.load(lag.p3(s,'lterms')) as u:
  st=u['x']
  for b in (slice(0,2),slice(2,4)):
   x=st[...,b,:].sum(-2)
   ac,cc,ad,cd,dd=np.moveaxis(x,-1,0)
   prob=ac-.5*cc
   prob=prob-prob.max(-1,keepdims=True)
   prob=np.exp(.45*prob-.125*np.array([-5,-3,-2,-1,0,1,2,3,5])**2)
   prob=prob/prob.sum(-1,keepdims=True)
   for val in [ac-cc,dd,cd,ad-cd]:
    out.append(norm((prob*val).sum(-1),5))
   out.extend([norm(cc[...,4],18),norm((prob*np.arange(-4,5)).sum(-1),1.5),prob[...,4]])
 return out
@t.inference_mode()
def make(s,allow=False):
 t.set_float32_matmul_precision('highest')
 assert s in groups['dev'] or allow and __import__('portable').approved(__file__)
 if netpath(s).exists():return
 st=time.time()
 u=own.data0(s)
 d,p,pb,v=own.own_post(u,own.Individual())
 g=u['o']['p'];b=u['b'];ref=centered(v)
 assert np.array_equal(g,np.load(f'cache/full{s:02}.npz')['g'])
 old=[norm(ref,3.),norm(centered(np.log(p.clip(1.e-9))),3.)]
 old+=[norm(z,w) for z,w in zip([b['z'],b['skip'],u['o']['ar'],u['prior'],u['local'],u['signal'],u['individual']],[9,9,4,.75,.75,.55,1.])]
 def common(z):return np.broadcast_to(z[...,None],ref.shape)
 i=np.arange(25)[:,None];j=np.arange(3600)//200
 old.extend([common(z) for z in [u['o']['qrel']-1,norm(u['o']['arblock'],4),b['c'][...,2]-1,np.log(b['q']+.001)+2,
              norm(np.log((b['risk']+.001)/b['q']),2),norm(np.log((1.-pb+.001)/.12),2),ms[:,None]/200.-1,
              (g%8-3.5)/3.5,(g//8-2.)/2.,np.sin(src.PH[g]),np.cos(src.PH[g]),np.vstack([np.ones((1,3600)),g[1:]!=g[:-1]])]])
 geom=u['o']['geom']
 idx=np.arange(5)
 for off in [0,3,10]:
  Z=geom[np.clip(i+off,0,24),j,g]
  old.extend([norm(Z.mean(-1),12),norm(Z[...,4],12),norm(Z[...,idx,[2,3,0,1,4]],15),norm(np.where(np.eye(5),np.inf,Z).min(-1),9)])
 full=0.
 for l in range(3):
  with np.load(own.path(s,l)) as a:
   full=full+a['full']*[.5,.27,.23][l]
   z=a['d']
   old+=[norm(z[...,h],w) for h,w in [(0,5),(1,5),(3,9),(9,1.2),(10,6),(11,1.5)]]
   old.extend([norm(z[...,h]-z[...,0],1.4) for h in [4,5,6,7]])
   c=a['c']
   old.extend([common(norm(c[...,h],w)) for h,w in [(0,1),(1,2),(3,.4),(4,10)]])
 with np.load(own.ROOT/f'cache/res{s:02}.npz') as a:other=a['full']
 # No shared-person features. Every field below is a fit of 17 blocks of this person only.
 scenes=scene(full,g)+scene(other,g)
 z=dict(np.load(f'cache/spatial{s:02}.npz'))
 retinal=[norm(z['retinal'],4.),norm(z['own'],4.),norm(z['graph'],2.),norm(z['retinal']-z['own'],2.)]+lag_features(s)
 data=np.stack(old+scenes+retinal,-1)
 assert data.shape[:3]==(25,3600,5) and np.isfinite(data).all()
 save(netpath(s),X=data.clip(-6,6).astype('f'),ref=ref.astype('f'),g=g.astype('int16'),parts=np.array([len(old),len(scenes),len(retinal)]))
 print('bank',s,data.shape,round(time.time()-st,2),flush=True)
if __name__=='__main__':
 for sid in groups['dev']:make(sid)
