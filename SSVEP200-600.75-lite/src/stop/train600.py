"""Private-input, leave-subject-out neural forecasts. Never train from an upstream transfer network."""
from foundation import *
import torch as t
from torch import nn
import torch.nn.functional as F
import argparse,math
device='cuda'
def gpu(x,dtype=t.float32):return t.as_tensor(x,device=device,dtype=dtype)
def lng(x):return gpu(x,t.int64)
def setup(seed):
 t.set_num_threads(1);np.random.seed(seed);t.manual_seed(seed);t.set_float32_matmul_precision('highest')
 t.backends.cudnn.allow_tf32=False
def pairbank(s):
 a=load(REF/f'cache/edges{s:02}.npz')
 x=a['shared'];y=a['specific']
 E=np.stack([x/5.,y/5.,(y-x)/2.,(a['temporal']-y)/2.,(a['symbolic']-y)/2.,(a['concentrated']-y)/2.,
     (a['flexible']-y)/2.,(a['selfspecific']-y)/2.,(a['centers']-y)/2.,(a['graph']-a['flexible'])/2.,(a['selfshared']-x)/2.],-1)
 z=np.zeros((25,3600,5,5,11),np.float32);i,j=np.triu_indices(5,1)
 z[:,:,i,j]=np.arcsinh(E);z[:,:,j,i]=-np.arcsinh(E)
 return z.reshape(25,3600,5,55)
def personal(s,kind='edge'):
 # This routine is also used for donors. No historical predictions generated here.
 a=load(REF/f'cache/bank{s:02}.npz')
 X,V,G=a['X'],a['ref'],a['g'].astype(int)
 assert X.shape[:3]==(25,3600,5) and V.shape==X.shape[:3]
 if kind=='edge':X=np.concatenate((X,pairbank(s)),-1)
 elif kind!='plain':
  from addition import extra
  X=np.concatenate((X,extra(s,G,kind)),-1)
 return gpu(X).transpose(0,1).contiguous(),gpu(V).transpose(0,1).contiguous(),lng(G.T.copy())
def donors(hold,grp):
 assert grp in ['all','dev']
 return ids(hold,ALL if grp=='all' else DEV)
def bank(people,kind):
 tic=time.time();D0={}
 for s in people:D0[s]=personal(s,kind)
 print('personal data loaded',people,kind,round(time.time()-tic,2),round(t.cuda.memory_allocated()/1e9,2),'GB',flush=True)
 return D0
def picked(x,k):return x.gather(-1,k[...,None]).squeeze(-1)
def mcdir(v):
 b=v.amax(-1,keepdim=True)
 return v-t.log((t.exp(v-b).sum(-1,keepdim=True)-t.exp(v-b)).clamp_min(1e-7))-b
def labels(H,V,G):
 n=V.shape[0];y=lng(Y).repeat(n//3600);d=y%5
 valid=(G==y[:,None]//5)
 # The observation path is the private observer of a donor. Lookahead is used only on training labels.
 k=t.arange(25,device=device)[None].expand(n,-1); ix=t.arange(n,device=device)[:,None]
 pred=V.argmax(-1);hit=valid&(pred==d[:,None])
 # directional margin for private policy forecasts
 logit=mcdir(V).amax(-1)
 pb=(1.001-.12*t.exp(2*t.sinh(H[:,:,0,14]))).clamp(0,1)
 assert t.isfinite(pb).all()
 wt=valid.float()*(260./(120.+gpu(M)[None]))**.58
 yl=[];tl=[]
 for delay in [1,3,7,13,24]:
  future=(k+delay).clamp_max(24)
  yl.append(hit[ix,future]);tl.append(future-k)
 for q in [.75,1.3,1.85]:
  stops=(logit>=q)&(pb>=.953);stops[:,-1]=True
  ixstop=t.cummin(t.where(stops,k,24).flip(1),dim=1)[0].flip(1)
  future=t.cat((ixstop[:,1:],ixstop[:,-1:]),1)
  yl.append(hit[ix,future]);tl.append(future-k)
 return d,wt,t.stack(yl,-1).float(),t.stack(tl,-1).float(),valid.float()
def roles():
 i=t.arange(5,device=device)[:,None];j=i.T
 return t.stack([(i==j),((i==4)&(j!=4)),((i!=4)&(j==4)),((i!=4)&(j!=4)&((i-j).abs()==2)),
      ((i!=4)&(j!=4)&((i-j)%2==1))],dim=-1).float()
class Scenario(nn.Module):
 def __init__(self,dim,width=48):
  super().__init__();self.register_buffer('I',t.eye(5))
  self.register_buffer('rels',roles())
  self.encode=nn.Sequential(nn.Linear(dim+5,96),nn.SiLU(),nn.Dropout(.14),nn.Linear(96,48),nn.SiLU())
  self.ctx=nn.Linear(48,16)
  self.gru=nn.GRU(64,width,batch_first=True)
  self.embed=nn.Sequential(nn.Linear(64+width,64),nn.SiLU(),nn.Dropout(.10),nn.Linear(64,35))
  self.value=nn.Sequential(nn.Linear(35+16+5+4,48),nn.SiLU(),nn.Dropout(.09),nn.Linear(48,11))
 def forward(self,X,V):
  b,k=X.shape[:2]
  z=self.encode(t.cat([X,self.I.expand(b,k,5,5)],-1))
  c=self.ctx(z.mean(2,keepdim=True)).expand(-1,-1,5,-1)
  z=t.cat((z,c),-1)
  h=self.gru(z.transpose(1,2).reshape(b*5,k,-1))[0].view(b,5,k,-1).transpose(1,2)
  e=self.embed(t.cat((z,h),-1));l,r,a=e.split([16,16,3],-1)
  m=V.unsqueeze(-1)-V.unsqueeze(-2)
  votes=(l@r.transpose(-1,-2))*.18+a[...,0:1]
  edge=m+votes-votes.transpose(-1,-2)
  # exactly one central key, or one of four mutually exclusive peripheral keys
  cent=t.logsumexp(-edge[...,4,:4],-1,keepdim=True)
  out=F.log_softmax(-t.logsumexp(-edge[...,:4,:4],-1),dim=-1)
  logits=t.cat((cent+out,t.zeros_like(cent)),-1)
  # For a stated hypothesis pool its opponents according to the causal individual scores.
  odds=F.softmax(-m-1.e4*self.I,-1)
  comp=odds@r
  rel=(odds[...,None]*self.rels).sum(-2)
  margin=mcdir(V);gap=(m+1.e4*self.I).amin(-1)
  extra=t.stack((margin/3,gap/3,(odds*m).sum(-1)/4,odds.amax(-1)),dim=-1)
  raw=self.value(t.cat([e,comp,rel,extra],-1))
  decay=V.new_tensor([.79,.56,.36,.23,.12,.66,.57,.50])
  future=raw[...,:8]+decay*margin.clamp(-7,7).unsqueeze(-1)
  return logits,future,raw[...,8:]
def netpath(tag,hold,seed):return Path(f'models/{tag}_{hold:02}_{seed}.pt')
def predpath(tag,hold,seed):return Path(f'cache/{tag}_{hold:02}_{seed}.npz')
def fit(D0,names,s,seed,tag,epochs=11,batch=384):
 assert s not in names and len(names)==len(set(names))
 path=netpath(tag,s,seed)
 if path.exists():return
 setup(seed);tic=time.time()
 X,V,G=(t.cat([D0[j][i] for j in names]) for i in range(3))
 d,wt,Yw,Tw,valid=labels(X,V,G)
 sd,mu=t.std_mean(X,dim=(0,1,2),keepdim=True);sd.clamp_min_(.11)
 X.sub_(mu).div_(sd).clamp_(-5.,5.)
 net=Scenario(X.size(-1)).to(device)
 opt=t.optim.AdamW(net.parameters(),lr=.0038,weight_decay=.022,fused=True)
 scheduler=t.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0004)
 fore=gpu([1.3,1.1,.86,.65,.55,1.,1.,1.])
 validt=(t.arange(25,device=device)<24)[None].float()
 logs=[]
 for ep in range(epochs):
  net.train();tot=t.zeros(4,device=device)
  for j in t.randperm(len(X),device=device).split(batch):
   logit,fut,dur=net(X[j],V[j])
   idx=d[j,None].expand(-1,25);truth=picked(logit,idx)
   j1=idx[...,None,None]
   future=t.gather(fut,2,j1.expand(-1,-1,1,8)).squeeze(2)
   duration=t.gather(dur,2,j1.expand(-1,-1,1,3)).squeeze(2)
   nll=t.logsumexp(logit,-1)-truth
   pp=F.softplus(logit-truth[...,None]).mean(-1)
   future_nll=(F.binary_cross_entropy_with_logits(future,Yw[j],reduction='none')*fore).mean(-1)
   cost=Tw[j,:,-3:]
   # quasi-Poisson deviance for the mean extra number of steps from a forced continuation
   err=(F.softplus(duration)+1).clamp_max(25.)
   dev=(err-cost+cost*(cost.clamp_min(1.).log()-err.log())).mean(-1)
   w=wt[j];loss=((nll+.15*pp+validt*(.82*future_nll+.048*dev))*w).sum()/w.sum()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.6);opt.step()
   tot+=t.stack([a.detach().sum() for a in [nll*w,future_nll*w,dev*w,w]])
  scheduler.step()
  logs.append((tot[:3]/tot[3]).cpu().tolist())
  if ep in [0,4,epochs-1]:print('fit',tag,s,seed,ep+1,np.round(logs[-1],5),round(time.time()-tic,2),'s',flush=True)
 assert np.isfinite(logs).all()
 tmp=path.with_suffix('.tmp');t.save(dict(state=net.state_dict(),mu=mu,sd=sd,dim=X.shape[-1],donors=names,logs=logs,hold=s,seed=seed),tmp);tmp.replace(path)
@t.inference_mode()
def predict(data,path,hold,names=None):
 pkg=t.load(path,map_location=device,weights_only=True)
 if names is not None:assert names==pkg['donors']
 assert hold==pkg['hold'] and hold not in pkg['donors']
 net=Scenario(pkg['dim']).to(device);net.load_state_dict(pkg['state']);net.eval()
 X,V,G=data;u=[];f=[];d=[]
 for a,b in zip(X.split(512),V.split(512)):
  z,y,r=net(((a-pkg['mu'])/pkg['sd']).clamp(-5.,5.),b)
  u.append(z-z.mean(-1,keepdim=True));f.append(y);d.append(F.softplus(r)+1)
 return {k:t.cat(w).transpose(0,1).cpu().numpy() for k,w in zip(['logit','outcome','delay'],[u,f,d])}
def train(args):
 setup(720)
 people=ALL if args.grp=='all' else list(set(DEV+args.hold))
 for s in args.hold:scopes(s)
 assert set(people)<=set(ALL)
 D0=bank(people,args.kind)
 for seed in args.seed:
  for s in args.hold:
   names=donors(s,args.grp)
   if predpath(args.tag,s,seed).exists():continue
   fit(D0,names,s,seed,args.tag,args.epochs,args.batch)
   out=predict(D0[s],netpath(args.tag,s,seed),s,names)
   save(predpath(args.tag,s,seed),donors=np.array(names),**out)
   print('done',args.tag,s,seed,flush=True)
def parser():
 p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--kind',default='edge')
 p.add_argument('--grp',choices=['dev','all'],default='all');p.add_argument('--epochs',type=int,default=11)
 p.add_argument('--seed',type=int,nargs='+',default=[457,812,1539]);p.add_argument('--batch',type=int,default=384)
 p.add_argument('--hold',type=int,nargs='+',default=DEV)
 return p
if __name__=='__main__':train(parser().parse_args())

