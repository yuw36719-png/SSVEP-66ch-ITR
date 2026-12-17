"""Case-based counterfactual proof. Similar earlier observations are drawn only from a person's nested calibration.
At a test instant neither the latent true patch nor the future EEG is an input.
"""
from train600 import *
from calib600 import history,file_stats
import personal5
def kernelpath(s):return Path(f'cache/neighbor{s:02}.npz')
def current(s):
 def part(j):
  v,c=personal5.outer(s,j)
  return .36*v[...,0]+.24*v[...,1]+.24*v[...,4]+.16*v[...,3]
 with np.load(REF/f'cache/bank{s:02}.npz') as f:g=lng(f['g'])
 return gpu(.62*part(0)+.38*part(1)).unflatten(1,(18,200)),g.unflatten(1,(18,200))
def labelled(s):
 # Exactly 3,400 calibration trajectories per outer fold, leaving that outer fold out again in every fit.
 # Entry i is never a query label; calibration trials alone have known positions and directions.
 z=gpu(history(s)).reshape(18,3400,25,5).permute(2,0,1,3).contiguous()
 with np.load(file_stats(s)) as f:temp=gpu(f['temperature'])[:,:,None,None]
 return z,temp
def enrich(z,g=None):
 # Test and calibration share the same representation. For a changed patch prior scores are incompatible.
 def prior(h):
  j=(t.arange(len(z),device=device)-h).clip(min=0)
  if g is None:return z[j]
  return t.where((g==g[j])[...,None],z[j],z)
 def unit(x):
  return t.asinh((x-x.amax(-1,keepdim=True))/1.8)
 def prob(x):return x.softmax(-1)
 a=unit(z)
 return t.cat((1.25*a,1.6*prob(z),.63*unit(prior(3)),.42*unit(prior(7)),.5*prob(prior(1))),-1)
def training(z):
 # Factual answers for a continuation, always at least one more step unless at the forced final look.
 v=z.softmax(-1);n,b,m=z.shape[:3]
 k=t.arange(n,device=device)[:,None,None]
 d=t.arange(m,device=device)%5
 true=t.eye(5,device=device)[d].expand(n,b,m,5)
 hit=z.argmax(-1)==d
 win=picked(z,d.expand(n,b,m))
 paths=[(k+a).clip(max=n-1).expand_as(hit) for a in (1,4,14)]
 gap=z.amax(-1)-t.logsumexp(z.masked_fill(F.one_hot(z.argmax(-1),5).bool(),-1.e5),-1)
 for q in (1.2,2.1,3.0):
  cut=t.where(gap>=q,k,n-1)
  t0=t.cummin(cut.flip(0),0)[0].flip(0)
  paths.append(t.cat((t0[1:],t0[-1:]),0))
 def take(z,indices):return z.gather(0,indices)
 success=t.stack([take(hit,x) for x in paths],-1).float()
 duration=t.stack([x-k for x in paths],-1).clip(min=1.).float()
 # Aggregate fields only within each hypothesized true direction.
 info=[true,v,true*hit[...,None]]
 for y in [success,duration,success.square()*duration,success*(1-hit.float())[...,None]]:
  info.append((true[...,None]*y.unsqueeze(-2)).flatten(-2))
 return t.cat(info,-1)
def lookup(z,g,trial,temp,width=.85,boost=0.):
 # Trial has shape [25,18,3400,5] and comprises *known calibration* prefixes and outcomes.
 train=trial*temp
 query=z*temp[:len(z)]
 u=enrich(train);h=enrich(query,g);y=training(train)
 output=[]
 loc=t.arange(3400,device=device)[None,None]//5%40
 for j in range(len(query)):
  # Gaussian kernel over prefix evidence and direction evolution. Fixed prior for neighbouring and identical locations.
  f=h[j];v=u[j];b=g[j]
  dist=f@v.mT-.5*v.square().sum(-1)[:,None]
  delta=((loc%8-b[...,None]%8).float()**2+(loc//8-b[...,None]//8).float()**2)
  w=t.softmax(dist/(width**2)+boost*(.6*(delta==0)+.4*t.exp(-delta/3.)), -1)
  x=w@y[j]
  eff=w.square().sum(-1,keepdim=True).reciprocal()
  output.append(t.cat((x,eff),-1))
 return t.stack(output,0)
def split(x):
 n=x[...,-1:]
 self0,cal,good=x[...,:15].split(5,-1)
 future,delay, joint,later=x[...,15:-1].split(30,-1)
 mass=self0* n
 def conditional(z):return z.unflatten(-1,(5,6))/self0[...,None].clip(min=1.e-7)
 return dict(n=n,mass=mass,observed=self0,model=cal,good=good/(self0.clip(min=1.e-7)),chance=conditional(future),length=conditional(delay),joint=conditional(joint),recovery=conditional(later))
@t.inference_mode()
def run(s):
 assert s in ALL
 if kernelpath(s).exists():return
 setup(106);tic=time.time()
 z,g=current(s);v,h=labelled(s)
 out={}
 for key,w,b in [('wide',1.15,.0),('mid',.77,.5),('site',.80,2.5)]:
  x=lookup(z,g,v,h,w,b)
  assert x.shape==(25,18,200,136) and t.isfinite(x).all()
  out[key]=x.flatten(1,2).cpu().numpy()
 save(kernelpath(s),**out)
 print('empirical',s,round(time.time()-tic,2),flush=True)
if __name__=='__main__':
 for i in sys.argv[1:]:run(int(i))
