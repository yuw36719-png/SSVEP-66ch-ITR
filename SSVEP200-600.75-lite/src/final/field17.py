"""Local recording-state tracking via calibration-only covariance and common-response transport."""
from drift17 import *
from covar600 import src
def state(tr,y,c,d,ix,g):
 # pre-whitened basis (sensors from 17 blocks), candidate mean and multi-pattern uncertainty
 b,n,h,r,k=tr.shape;dev=y.device
 tr=tr.unflatten(2,(40,5))
 resid=tr-tr.mean(1,keepdim=True)
 ids=lng(np.stack([np.delete(np.arange(18),j) for j in ix]))
 assert (ids!=lng(ix)[:,None]).all()
 dist=(ids-lng(ix)[:,None]).abs().float()
 # Measure actual slow changes of the shared response by fitting high-SNR response coordinates.
 m=tr.mean(1)
 z=c[:,:,None]+d
 a0=resid.mean(3)
 norm=t.eye(r,device=dev)
 def map_signal(x,h):
  u=x.flatten(1,2);w=h.flatten(1,2)
  return projection(u,w,.08).reshape_as(x)
 def kern(w,v):
  return (w[:,None]@v.flatten(2)).reshape(b,*v.shape[2:])
 def project(m,v,penalty):
  M=m.transpose(-2,-1).flatten(1,-2)
  Y=v.transpose(-2,-1).flatten(1,-2)
  mat=M.mT@M
  c=t.linalg.solve(mat+penalty*norm*mat.diagonal(dim1=1,dim2=2).mean(-1)[:,None,None],M.mT@Y)
  return c.mT
 q,a,tv,rev,who,j=match_data(y,c,d,g)
 err=q-a-tv
 def ll(z):return center(gather(packet(z.sum(-2)).cumsum(-1),rev),-1)
 out={}
 def apply(key,inc):
  if inc.size(2)==1:
   out[key]=ll(-tv*inc[who,j])
  else:
   h=inc[who,j]
   out[key]=ll((err-.15*h)*h)
 def noise(key,s,r=8):
  v=err[:,:,:r]
  a0=s[who,None,:r,:r]
  out[key]=ll(.5*(a0@v)*v)
 # Additional lag-dependent covariance residual corrections indexed by the expected recording state.
 for style,distance in [('near',dist),('drift',dist*.32),('sharp',dist*4.),('other',abs(ids-lng(ix)[:,None]+7.).float())]:
  w=(-distance*.8).softmax(1)-1/17.
  val=kern(w,resid)
  common=val.mean(2)
  side=val-common[:,:,None]
  D=project(c,common,.16)
  apply(style+'_mean',(D[:,None]@c)[:,:,None])
  apply(style+'_joint',D[:,None,None]@z)
  for l in [.07,1.,6.]:
   p=projection(c,common,l)
   apply(style+f'_vel{l}',p[:,:,None])
  v=common.mean(1,keepdim=True)
  apply(style+'_erp',v.expand_as(common)[:,:,None])
  # Nonparametric smoothing in stimulus space
  score=src.regression(src.regressor(160,20,'many'),val,.014)
  apply(style+'_harm',score.mean(2,keepdim=True))
  parts=project(d,side,.6)
  apply(style+'_same',parts[:,None,None]@d)
  for rank in [5,10,15]:
   V=(resid@resid.mT).mean((2,3))/k
   noise(style+'_cov'+str(rank),kern(w,V),rank)
  # Causal lag covariance, centred on the long-run value
  for cor in [6,12]:
   v=resid[...,:cor,:].transpose(-1,-2).flatten(-2)
   V=v.flatten(2,3).mT@v.flatten(2,3)/200
   S=kern(w,V)
   clock=t.arange(k,device=dev)//1
   for tau in [6,20]:
    sv=0
    for h in range(25):
     part=S.unflatten(-1,(k,cor)).unflatten(-3,(k,cor))
     line=part[:,clock[h:],:,clock[:k-h],:].mean(0)
     u=err[:,:,:cor,h:]
     val0=(line[who,None]@err[:,:,:cor,:k-h])*u
     sv=sv+t.nn.functional.pad(val0,(h,0))*(.5 if h==0 else float(np.exp(-.5*(h/tau)**2)))
    out[f'{style}_roll{cor}_{tau}']=ll(sv)
 return out
@t.inference_mode()
def run(s):
 check(s);setup(732);start=time.time()
 if path(s,'rs').exists():return
 W,u,m=data(s);gg=lng(get(s)['g']);a=[]
 for j in range(0,18,3):
  ix=list(range(j,j+3));x,q=calibrated(u,m['P24'][ix]@W[ix],ix)
  tr,y,c,d=observation(x,q,m['nu24'][ix],m['med24'][ix])
  a.append(state(tr,y,c,d,ix,gg[:,j*200:(j+3)*200]))
 z={k:t.cat([v[k] for v in a],1).cpu().numpy() for k in a[0]}
 assert all(np.isfinite(x).all() for x in z.values())
 save(path(s,'rs'),**z)
 print('state',s,len(z),round(time.time()-start,1),flush=True)
if __name__=='__main__':
 for s in DEV:run(s)
