"""Subject-held-out spatial inference. The calibration observer supplies the patch, not the true target."""
from signals4 import *
from torch import nn
from torch.nn import functional as F
import argparse
Path('weights').mkdir(exist_ok=True)
def partition():
 idx=t.arange(5,device=device)
 i=idx[:,None];j=idx[None,:]
 outer=(i!=4)&(j!=4)
 rel=t.where(i==j,0,t.where(outer,t.where((i-j).abs()==2,1,2),3))
 return rel
class Compare(nn.Module):
 def __init__(self,n,style,hidden=32):
  super().__init__()
  self.style=style
  self.register_buffer('rel',F.one_hot(partition(),4).float())
  self.register_buffer('ident',t.eye(5,device=device))
  self.layer=nn.Sequential(nn.Linear(n+5,80),nn.SiLU(),nn.Dropout(.12),nn.Linear(80,48),nn.SiLU())
  self.context=nn.Linear(48,24)
  self.gru=nn.GRU(72,hidden,batch_first=True)
  self.read=nn.Sequential(nn.Linear(72+hidden,48),nn.SiLU(),nn.Dropout(.1),nn.Linear(48,21))
 def forward(self,x,v):
  # x=B,T,5,F. No across-query normalization at inference.
  b,k=x.shape[:2]
  z=self.layer(t.cat([x,self.ident.expand(b,k,5,5)],-1))
  c=self.context(z.mean(2,keepdim=True)).expand(-1,-1,5,-1)
  z=t.cat([z,c],-1)
  r=self.gru(z.transpose(1,2).reshape(b*5,k,-1))[0].reshape(b,5,k,-1).transpose(1,2)
  scores=self.read(t.cat([z,r],-1))
  a,b0,rel,bias=scores.split([8,8,4,1],dim=-1)
  # Directed learned votes. A shared constant handles symmetric pairs.
  p=(a@b0.transpose(-1,-2))*.28+bias+(rel.unsqueeze(-2)*self.rel).sum(-1)
  # Keep the same learned inputs and parameter count for the direct readout.
  if self.style=='direct':
   return v+p.mean(-1)
  edge=v.unsqueeze(-1)-v.unsqueeze(-2)+p-p.transpose(-1,-2)
  if self.style=='mean':return edge.mean(-1)
  if self.style=='joint':return -t.logsumexp(-edge,-1)
  # Exactly one centre, or one of four mutually exclusive peripheral locations.
  # Summing the four reverse odds avoids pretending four binary events are independent.
  odds=t.logsumexp(-edge[...,4,:4],-1,keepdim=True)
  conditional=-t.logsumexp(-edge[...,:4,:4],-1)
  log_out=F.log_softmax(conditional,dim=-1)
  return t.cat([log_out+odds,t.zeros_like(odds)],-1)
def weightpath(target,style,seed,tag):return Path(f'weights/{tag}_{style}_{target:02}_{seed}.pt')
def collate(ids,abl='none'):
 xx=[];vv=[];gg=[];yy=[]
 for s in ids:
  with np.load(netpath(s)) as a:
   z=gpu(a['X']).transpose(0,1).contiguous()
   g=longs(a['g']).T.contiguous()
   v=gpu(a['ref']).transpose(0,1).contiguous()
   sizes=a['parts'].tolist()
  if abl=='old':z[...,sizes[0]:]=0
  if abl=='noscene':z[...,sizes[0]:sum(sizes[:2])]=0
  if abl=='nofield':z[...,sum(sizes[:2]):]=0
  if abl=='swap':
   p=longs(np.stack([np.random.default_rng(400+i).permutation(5) for i in range(40)]))
   x=z[...,sizes[0]:]
   x.copy_(x.gather(2,p[g][...,None].expand_as(x)))
  xx.append(z);vv.append(v);gg.append(g);yy.append(longs(y))
 return tuple(t.cat(z) for z in [xx,vv,gg,yy])
def setup(s):
 t.manual_seed(s);np.random.seed(s)
 t.set_float32_matmul_precision('highest')
 t.backends.cudnn.allow_tf32=False
def fitnet(data,ids,hold,style,seed,tag,epochs=14):
 assert hold not in ids
 dest=weightpath(hold,style,seed,tag)
 if dest.exists():return
 setup(seed)
 X,V,G,Y=data
 tick=time.time()
 mu=X.mean(dim=(0,1,2),keepdim=True)
 sd=X.std(dim=(0,1,2),keepdim=True).clamp_min(.13)
 # Statistics use only the independent training subjects selected above.
 H=((X-mu)/sd).clamp_(-5,5)
 net=Compare(H.shape[-1],style).to(device)
 opt=t.optim.AdamW(net.parameters(),lr=.003,weight_decay=.012,fused=True)
 sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.0003)
 truth=Y%5
 mask=(Y[:,None]//5==G).float()
 wt=mask*(245./(115.+gpu(ms)[None]))**.68
 logs=[]
 for ep in range(epochs):
  net.train()
  cum=t.zeros(3,device=device)
  for sl in t.randperm(len(H),device=device).split(256):
   z=net(H[sl],V[sl])
   lab=truth[sl,None,None].expand(-1,25,1)
   gold=z.gather(-1,lab)
   neg=F.softplus(z-gold).mean(-1)
   nll=t.logsumexp(z,dim=-1)-gold[...,0]
   w=wt[sl]
   loss=((nll+.19*neg)*w).sum()/w.sum()
   opt.zero_grad(set_to_none=True);loss.backward()
   nn.utils.clip_grad_norm_(net.parameters(),1.5)
   opt.step()
   cum+=t.stack([(nll.detach()*w).sum(),w.sum(),((z.detach().argmax(-1)==lab[...,0])*w).sum()])
  sched.step()
  logs.append([float(cum[0]/cum[1]),float(cum[2]/cum[1])])
  if ep in (0,epochs-1):print('fit',hold,style,seed,ep+1,round(logs[-1][0],5),round(logs[-1][1],5),round(time.time()-tick,1),'s',flush=True)
 assert np.isfinite(logs).all()
 tmp=dest.with_suffix('.part')
 t.save(dict(state=net.state_dict(),mu=mu,sd=sd,ids=ids,seed=seed,style=style,tag=tag,logs=logs),tmp)
 tmp.replace(dest)
@t.inference_mode()
def predict(data,hold,style,seed,tag):
 setup(seed)
 X,V,G,_=data
 d=t.load(weightpath(hold,style,seed,tag),map_location=device,weights_only=True)
 assert hold not in d['ids']
 net=Compare(X.shape[-1],style).to(device)
 net.load_state_dict(d['state']);net.eval()
 z=t.cat([net(((X[i]-d['mu'])/d['sd']).clamp_(-5,5),V[i]) for i in t.arange(len(V),device=device).split(300)])
 return ctr(z).transpose(0,1).cpu().numpy()
def develop(style,seeds,tag='neuro',abl='none',folds=None,epochs=14):
 setup(123)
 for s in (folds or groups['dev']):
  assert s in groups['dev']
  ids=[j for j in groups['dev'] if s!=j]
  data=collate(ids,abl)
  for seed in seeds:fitnet(data,ids,s,style,seed,tag,epochs)
  del data
  q=collate([s],abl)
  vals=[predict(q,s,style,seed,tag) for seed in seeds]
  save(f'cache/{tag}{style}{s:02}.npz',**{tag+style:np.mean(vals,0),tag+'ref':q[1].transpose(0,1).cpu().numpy()})
  del q
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--style',default='hier');ap.add_argument('--seeds',type=int,nargs='+',default=[1603])
 ap.add_argument('--tag',default='neuro');ap.add_argument('--abl',default='none')
 ap.add_argument('--folds',type=int,nargs='+');ap.add_argument('--epochs',type=int,default=14)
 develop(**vars(ap.parse_args()))
