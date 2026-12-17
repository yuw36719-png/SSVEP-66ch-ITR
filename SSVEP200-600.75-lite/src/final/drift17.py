"""Round-specific spatial alignment. Estimate drift purely from calibration residuals."""
from core17 import *
from covar600 import data,calibrated,latent,forecast_templates,t,setup,lng,gpu,center,template,axes,rf
from field600 import match_data,gather,packet
def observation(tr,q,nu,med,rank=15):
 b=len(tr)
 mu=tr.mean((1,2))[:,None]
 y=t.cat([tr.flatten(1,2),q],dim=1)
 z=latent(y-mu,nu,med,strength=1.4,power=.5)
 train=z[:,:3400].unflatten(1,(17,200));test=z[:,3400:]
 U,c,d=forecast_templates(train,rank)
 return U[:,None,None]@train,U[:,None]@test,c,d
def projection(m,z,ridge=.55,lag=True):
 # fit a spatial transport with delay on calibration averages
 b,n,r,k=m.shape
 x=m
 if lag:
  vel=t.diff(m,dim=-1,prepend=m[...,:1])
  x=t.cat((m,2.*vel),-2)
 def flat(v):return v.transpose(-2,-1).flatten(1,2)
 h=flat(x);y=flat(z)
 S=h.mT@h
 size=S.diagonal(dim1=1,dim2=2).mean(-1)
 L=t.linalg.cholesky(S+t.eye(h.size(-1),device='cuda')*(size[:,None,None]*ridge+.03))
 return (h@t.cholesky_solve(h.mT@y,L)).reshape(b,n,k,r).transpose(-1,-2)
def innovations(tr,c,d,ix,style):
 b,n,h,r,k=tr.shape
 i=lng(ix)
 idx=lng(np.array([np.delete(np.arange(18),j) for j in ix]))
 assert not (idx==i[:,None]).any()
 dist=(idx-i[:,None]).abs().float()
 if style=='random':
  pi=lng(np.random.default_rng(411).permutation(18))
  dist=(pi[idx]-pi[i[:,None]]).abs().float()
 if style=='smooth':dist=dist*.40
 w=(-dist*.54).softmax(1)-1/17.
 u=(w[:,None]@tr.flatten(2)).reshape(b,40,5,r,k)
 a=u.mean(2);v=u-a[:,:,None]
 # express symmetries in the known contrast basis
 z=axes()[:4]
 def transform(x):return (z@x.flatten(-2)).reshape(b,40,4,r,k).transpose(1,2).flatten(0,1)
 def back(q):return (z.T@q.reshape(b,4,40,r*k).transpose(1,2)).reshape(b,40,5,r,k)
 s=projection(c,a)
 al=back(projection(transform(d),transform(v)))
 both=projection((c[:,:,None]+d).flatten(1,2),u.flatten(1,2)).reshape(b,40,5,r,k)
 same=projection(d.flatten(1,2),v.flatten(1,2)).reshape(b,40,5,r,k)
 h=rf.regress(v,'retinal',20)
 return dict(shared=s[:,:,None].expand_as(d),ind=al,joint=both,common=same,globalerp=v.mean(1,keepdim=True).expand_as(d),field=h,offset=a.mean(1,keepdim=True)[:,:,None].expand_as(d))
def probes(tr,y,c,d,ix,g):
 q,a,v,rev,b,j=match_data(y,c,d,g)
 diff=q-a-v
 out={}
 def ll(z):return center(gather(packet(z.sum(-2)).cumsum(-1),rev),-1)
 for key in ['close','smooth','random']:
  for label,w in innovations(tr,c,d,ix,key).items():
   name=key+'_'+label
   dv=w[b,j]
   out[name]=ll(diff*dv)
   out[name+'_bias']=ll(-.5*dv.square())
 return out
@t.inference_mode()
def run(s):
 check(s);setup(32);start=time.time()
 if path(s,'round').exists():return
 W,u,m=data(s);gg=lng(get(s)['g']);a=[]
 for j in range(0,18,3):
  ix=list(range(j,j+3));x,q=calibrated(u,m['P24'][ix]@W[ix],ix)
  tr,y,c,d=observation(x,q,m['nu24'][ix],m['med24'][ix])
  a.append(probes(tr,y,c,d,ix,gg[:,j*200:(j+3)*200]))
 z={k:t.cat([v[k] for v in a],1).cpu().numpy() for k in a[0]}
 assert all(np.isfinite(x).all() for x in z.values())
 save(path(s,'round'),**z)
 print('drift',s,len(z),round(time.time()-start,1),flush=True)
if __name__=='__main__':
 for s in DEV:run(s)
