"""All-candidate evidence, prior to symbolic exclusion. No cross-person posterior or true patch."""
from nonlin600 import *
MODES=['identity','rollsoft','rollwide','slicewide']
def dot_by_time(q,d):
 b,n,r,k=q.shape
 # Products within completed five-sample packets, accumulated in chronological order.
 def chunks(v):return v.unflatten(-1,(k//5,5)).permute(0,3,1,2,4).flatten(-2)
 a,y=chunks(q),chunks(d.flatten(1,2))
 z=a@y.transpose(-2,-1)
 z-=.5*y.square().sum(-1)[:,:,None]
 z=z.cumsum(1)[:,3:]
 return z.permute(1,0,2,3).flatten(1,2).unflatten(-1,(40,d.size(2)))
def pick(z,g):
 return z[t.arange(g.size(0),device='cuda')[:,None],t.arange(g.size(1),device='cuda'),g]
def products(q,ct,dr,g):
 # Return observed facts only, all time and frequency operations are causal for queries.
 b,n,r,k=q.shape
 g=g.to(t.int64)
 z=ct[:,:,None]+dr
 d=dot_by_time(q[:,:,:15],z[:,:,:,:15]);near=dot_by_time(q[:,:,:6],z[:,:,:,:6])
 far=dot_by_time(q[:,:,15:],z[:,:,:,15:])
 def centered(y):return y-y.mean(-1,keepdim=True)
 raw=pick(d,g);p=centered(raw)
 ls=t.arange(g.shape[0],device='cuda')*5+19
 h=t.arange(b*n,device='cuda')
 ix,rev=t.unique(g+40*h[None],return_inverse=True)
 who=ix//40;pg=ix%40;fold=who//n
 u=q.flatten(0,1)[who,None,:15];v=ct[fold,pg,None,:15];y=dr[fold,pg,:,:15]
 def lookup(a):return a.cumsum(-1)[rev,:,ls[:,None]]
 def dot(a,b):return lookup((a*b).sum(-2))
 def dif(x):return .5*(t.nn.functional.pad(x,(0,1))[...,1:]-t.nn.functional.pad(x,(1,0))[...,:-1])
 ll=centered(dot(u-v-.5*y,y))
 assert (p-ll).abs().max()<.017, (p-ll).abs().max()
 a,e,x,j=dot(u,v),dot(v,v),dot(v,y),dot(y,y)
 q0=u-v
 b0=dot(q0,q0)/(15.*(ls[None]+1).mT[:,None])
 amp=(a-e)/(e+6)
 w=v+y
 dv=dif(w)
 uu,uv,vv=dot(w,w),dot(w,dv),dot(dv,dv)
 ax,ay=dot(u-w,w),dot(u-w,dv)
 ux=uu+12.;vy=vv+.72
 det=(ux*vy-uv.square()).clamp_min(.04)
 correction=centered(.5*((ax.square()*vy+ay.square()*ux-2*uv*ax*ay)/det-det.log()))
 body=centered(dot(u-v,y)/(j+.3).sqrt())
 power=lookup(q0.square().mean(-2))
 units=dot(q0,y)
 inc=ll-t.cat([t.zeros_like(ll[:1]),ll[:-1]],0)
 inc=t.where(t.cat([t.ones_like(g[:1],dtype=t.bool),g[1:]!=g[:-1]],0)[...,None],0.,inc)
 feat=t.stack(t.broadcast_tensors(ll,centered(pick(near,g)),centered(pick(far,g)),body,centered(x*amp),correction,amp,
        b0,centered(j),centered(x/(e+1).sqrt()),inc,e.sqrt(),(a-e)/(e+1).sqrt(),j,units),-1)
 cprime=dot_by_time(q[:,:,:15],ct[:,:,None,:15])
 return d,cprime[...,0],feat
def path_gl(s):return Path(f'cache/global{s:02}.npz')
@t.inference_mode()
def generate(s):
 assert s in ALL
 if path_gl(s).exists():return
 if not rotor(s).exists():train(s)
 setup(113);tic=time.time()
 W,v,meta=data(s)
 # use the personal patch from each donor's own calibration observer
 with np.load(REF/f'cache/bank{s:02}.npz') as a:g=lng(a['g'])
 allv=[];allg=[];feat=[]
 for start in range(0,18,3):
  ix=list(range(start,start+3));j=slice(start*200,(start+3)*200);gi=g[:,j]
  R=meta['P24'][ix];nu=meta['nu24'][ix]
  y,q=calibrated(v,R@W[ix],ix)
  zz=[];xx=[];uu=[]
  for mode in MODES:
   U,ct,dr,b=features_subset(y,q,nu,mode,gi,native=True)
   h,gp,u=products(b,ct,dr,gi)
   zz.append(h);xx.append(gp);uu.append(u)
  allv.append(t.stack(zz,-1).cpu().numpy());allg.append(t.stack(xx,-1).cpu().numpy());feat.append(t.stack(uu,-1).cpu().numpy())
 out=dict(full=np.concatenate(allv,1),gp=np.concatenate(allg,1),aux=np.concatenate(feat,1))
 assert all(np.isfinite(z).all() for z in out.values())
 save(path_gl(s),**out)
 print('global',s,round(time.time()-tic,2),'s',flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:generate(int(s))

