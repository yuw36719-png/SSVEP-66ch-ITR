"""Personal calibration signals only. Labels from the held-out fold are not available in this module."""
from field17 import *
import gp17 as gp,cyclo600 as cy,private600 as priv
def extract(tr,y,c,d,ix,g):
 b,n,h,r,k=tr.shape
 ids=lng(np.stack([np.delete(np.arange(18),j) for j in ix]))
 assert (ids!=lng(ix)[:,None]).all()
 dist=(ids-lng(ix)[:,None]).abs().float()
 resid=tr-tr.mean(1,keepdim=True)
 out=gp.apply(resid,y,c,d,g,types=('linear','phase'))
 out.update(cy.products(resid,y,c,d,g,5,['harm']))
 q,a,v,rev,who,j=match_data(y,c,d,g)
 err=q-a-v
 def ll(z):return center(gather(packet(z.sum(-2)).cumsum(-1),rev),-1)
 for kind,rate in [('sharp',3.2),('near',.80),('drift',.256)]:
  w=(-rate*dist).softmax(1)-1/17.
  def avg(x):return (w[:,None]@x.flatten(2)).reshape(b,*x.shape[2:])
  delta=avg(resid).unflatten(1,(40,5))
  common=delta.mean(2)
  if kind in ('sharp','near'):
   pred=projection(c,common,.07)
   motion=src.regression(src.regressor(160,20,'many'),delta,.014).mean(2)
   out[kind+'_vel']=ll(-v*pred[who,j,None])
   out[kind+'_harm']=ll(-v*motion[who,j,None])
  if kind=='sharp':
   X=c.transpose(-2,-1).flatten(1,-2);Z=common.transpose(-2,-1).flatten(1,-2)
   S=X.mT@X
   mat=t.linalg.solve(S+.16*t.eye(r,device=y.device)*S.diagonal(dim1=1,dim2=2).mean(-1)[:,None,None],X.mT@Z)
   out['sharp_mean']=ll(-v*(mat.mT[:,None]@c)[who,j,None])
  if kind in ('near','drift'):
   for rank in [6,12]:
    z=resid[...,:rank,:].transpose(-1,-2).flatten(-2)
    R=avg(z.mT@z/h).unflatten(-1,(k,rank)).unflatten(-3,(k,rank))
    clock=t.arange(k,device=y.device)
    inc=0.
    for lag in range(25):
     mat=R[:,clock[lag:],:,clock[:k-lag],:].mean(0)
     m=(mat[who,None]@err[:,:,:rank,:k-lag])*err[:,:,:rank,lag:]
     inc=inc+t.nn.functional.pad(m,(lag,0))*(.5 if lag==0 else float(np.exp(-.5*(lag/20.)**2)))
    out[kind+'_roll'+str(rank)]=ll(inc)
 return out
@t.inference_mode()
def personal(s):
 assert s in ALL;setup(732);tic=time.time()
 if path(s,'sensor').exists():return
 W,u,m=data(s);gg=priv.bank(s);a=[]
 for j in range(0,18,3):
  ix=list(range(j,j+3));x,q=calibrated(u,m['P24'][ix]@W[ix],ix)
  tr,y,c,d=observation(x,q,m['nu24'][ix],m['med24'][ix])
  a.append(extract(tr,y,c,d,ix,gg[:,j*200:(j+3)*200]))
 z={k:t.cat([v[k] for v in a],1).cpu().numpy() for k in a[0]}
 assert all(np.isfinite(x).all() for x in z.values())
 save(path(s,'sensor'),**z)
 print('individual feature bank',s,len(z),round(time.time()-tic,2),flush=True)
if __name__=='__main__':
 for s in ALL:personal(s)
