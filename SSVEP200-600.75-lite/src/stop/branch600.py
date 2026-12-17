"""Counterfactual direction contests under observed precision and time-varying covariance.
Variable look-ahead targets exist only in other people's supervised calibration labels.
"""
from train600 import *
from calib600 import file_stats
from private600 import pv
STEPS=[1,4,14,24]
CUTS=[1.15,1.85,2.55,3.25]
N=len(STEPS)+len(CUTS)
def context(s,g,sel=A):
 # Only summaries from the 17 in-sample calibration blocks are broadcast to each recording.
 n,k=g.shape
 ix=(t.arange(k,device=device)[None],lng(sel//200)[:,None],g)
 a=load(file_stats(s));out=[]
 for u in ['speed1','speed4','speed14','strength','corr4','bias4','late_bias']:
  m=gpu(a[u])[ix].asinh()
  out.extend([m.mean(-1),m[...,4],m[...,t.arange(5,device=device),lng([2,3,0,1,4])]])
 for key in ['temperature','repair4','damage4','curve','gap']:
  out.append(gpu(a[key])[ix[0],ix[1]][...,None])
 for key in ['cut0','acc0','win0']:
  out.append(gpu(a[key])[ix[1]][...,None])
 return out
def sensory(raw,g):
 t0=list(raw.values())[0]
 z=raw['shift']
 source=.5*raw['r5_t13_l13']+.5*raw['r8_t13_l13']
 add=[]
 for k,feat in raw.items():
  value=feat/(4. if k in ['ref','root','sub3','sub7'] else 1.5 if k in ['shift','contrast3','contrast7'] else .35)
  add.append(value.asinh())
  delta=t.cat([t.zeros_like(value[:,:1]),value[:,1:]-value[:,:-1]],1)
  same=t.cat([t.ones_like(g[:,:1],dtype=t.bool),g[:,1:]==g[:,:-1]],1)
  add.append((delta*same[...,None]).asinh())
 return add,.14*z+.27*source
def personal_plus(s,kind):
 X,V,G=personal(s,kind)
 raw={k:gpu(u).transpose(0,1) for k,u in load(pv(s)).items()}
 feats,shift=sensory(raw,G)
 extras=feats+context(s,G)
 more=t.stack(t.broadcast_tensors(*extras),-1)
 return t.cat((X,more),-1),V+shift,G
def scenarios(X,V,G):
 # Construct 8 possible continuation outcomes on TRAINING donors. At inference only the neural outputs are available.
 n,k=G.shape
 y=lng(Y).repeat(n//3600);d=y%5
 within=G==y[:,None]//5
 h=V.argmax(-1)
 hit=(d[:,None]==h)&within
 margin=mcdir(V).amax(-1)
 confidence=(1.001-.12*t.exp(2*t.sinh(X[:,:,0,14]))).clip(0.,1.)
 step=t.arange(k,device=device)[None].expand(n,-1)
 refs=[(step+a).clip(max=24) for a in STEPS]
 for q in CUTS:
  ready=(margin>=q)&(confidence>=.945)
  ready[:,-1]=True
  stop=t.cummin(t.where(ready,step,24).flip(1),1)[0].flip(1)
  refs.append(t.cat([stop[:,1:],stop[:,-1:]],1))
 indices=t.stack(refs,-1)
 rows=t.arange(n,device=device)[:,None,None]
 outcome=hit[rows,indices]
 delay=(indices-step[...,None]).float()
 # Oversample observations near the decision boundary without using a correctness flag.
 panel=t.exp(-.5*((margin-1.8)/1.28).square())
 weight=(.65+.75*panel)*(245./(110.+gpu(M)[None]))**.67
 return d,within.float()*weight,outcome.float(),delay
class Branch(nn.Module):
 def __init__(self,m,style='explicit'):
  super().__init__()
  self.style=style
  self.register_buffer('eye',t.eye(5))
  self.register_buffer('type5',roles())
  self.a=nn.Sequential(nn.Linear(m+5,96),nn.SiLU(),nn.Dropout(.13),nn.Linear(96,64),nn.SiLU())
  self.m=nn.Linear(64,24)
  self.gru=nn.GRU(88,48,batch_first=True)
  self.h=nn.Sequential(nn.Linear(136,64),nn.SiLU(),nn.Dropout(.09),nn.Linear(64,53))
  self.pair=nn.Sequential(nn.Linear(39,32),nn.SiLU(),nn.Linear(32,21))
  self.forwarding=nn.Sequential(nn.Linear(21+40+6,56),nn.SiLU(),nn.Dropout(.08),nn.Linear(56,N+len(CUTS)))
 def forward(self,x,v):
  n,k=x.shape[:2]
  a=self.a(t.cat((x,self.eye.expand(n,k,5,5)),-1))
  h=t.cat((a,self.m(a.mean(2,keepdim=True)).expand(-1,-1,5,-1)),-1)
  u=self.gru(h.transpose(1,2).reshape(n*5,k,88))[0].reshape(n,5,k,48).transpose(1,2)
  l,r,z=self.h(t.cat([h,u],-1)).split([16,16,21],-1)
  gap=v[...,None]-v.unsqueeze(-2)
  z0=t.cat([l.unsqueeze(-2).expand(-1,-1,-1,5,-1),r.unsqueeze(-3).expand(-1,-1,5,-1,-1),self.type5.expand(n,k,5,5,5),t.asinh(gap/3.)[...,None],(gap/(2.+gap.abs()))[...,None]],-1)
  ctx=self.pair(z0)
  vote=z[...,0,None]+(l@r.transpose(-1,-2))*.21+ctx[...,0]
  edge=gap+vote-vote.transpose(-1,-2)
  if self.style=='explicit':
   c=t.logsumexp(-edge[...,4,:4],-1,keepdim=True)
   rem=F.log_softmax(-t.logsumexp(-edge[...,:4,:4],-1),-1)
   w=t.cat((c+rem,t.zeros_like(c)),-1)
  elif self.style=='free':w=v+vote.mean(-1)
  else:raise ValueError(self.style)
  w=w-w.mean(-1,keepdim=True)
  q=t.where(self.eye.bool(),t.ones_like(edge)*1000.,edge)
  cond=ctx[...,1:]
  pool=(cond*F.softmax(-q,-1)[...,None]).sum(-2)
  eps=t.stack([t.asinh(mcdir(v)/3.),t.asinh(mcdir(w)/3.),q.amin(-1).asinh(),q[...,4].clip(-10.,10.).asinh(),F.softmax(v,-1),F.softmax(w,-1)],-1)
  pred=self.forwarding(t.cat((z,pool,cond.mean(-2),eps),-1))
  success,cost=pred.split([N,len(CUTS)],-1)
  delay=1.+F.softplus(cost)
  return w,success,delay
def fit(data,train,s,seed,args):
 assert s not in train
 path=netpath(args.tag,s,seed)
 if path.exists():return
 setup(seed);tic=time.time()
 x,v,g=[t.cat([data[j][i] for j in train]) for i in range(3)]
 truth,mask,future,cost=scenarios(x,v,g)
 sd,mu=t.std_mean(x,dim=(0,1,2),keepdim=True)
 sd.clamp_min_(.055)
 x.sub_(mu).div_(sd).clamp_(-6.,6.)
 net=Branch(x.size(-1),args.style).cuda()
 opt=t.optim.AdamW(net.parameters(),lr=.0032,weight_decay=.022,fused=True)
 sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.0003)
 logs=[];valid=(t.arange(25,device=device)<24).float()
 for ep in range(args.epochs):
  tot=t.zeros(5,device=device);net.train()
  for j in t.randperm(len(x),device=device).split(args.batch):
   z,a,b=net(x[j],v[j])
   d=truth[j,None].expand(-1,25);w=mask[j]
   h=picked(z,d);nll=t.logsumexp(z,-1)-h
   pair=F.softplus(z-h[...,None]).mean(-1)
   def given(u):return u.gather(2,d[...,None,None].expand(-1,25,1,u.size(-1))).squeeze(2)
   futureloss=F.binary_cross_entropy_with_logits(given(a),future[j],reduction='none').mean(-1)
   # For policy comparisons we need the conditional mean delay, not a median.
   delay=given(b)
   waitloss=(delay-cost[j,:,-len(CUTS):]*delay.log()).mean(-1)
   loss=((nll+.15*pair+valid*(.9*futureloss+.07*waitloss))*w).sum()/w.sum()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.6);opt.step()
   tot+=t.stack([u.detach().sum() for u in (nll*w,w*futureloss,w*(delay-cost[j,:,-len(CUTS):]).abs().mean(-1),w*(z.argmax(-1)==d).float(),w)])
  sched.step()
  logs.append((tot[:4]/tot[4]).cpu().tolist())
  if ep in [0,5,args.epochs-1]:print('fit',args.tag,s,seed,ep+1,np.round(logs[-1],4),round(time.time()-tic,2),flush=True)
 assert np.isfinite(logs).all()
 tmp=path.with_suffix('.tmp')
 t.save(dict(state=net.state_dict(),mu=mu,sd=sd,dim=x.size(-1),donors=train,style=args.style,logs=logs,hold=s,seed=seed),tmp);tmp.replace(path)
@t.inference_mode()
def predict(data,path,hold,names):
 pkg=t.load(path,map_location=device,weights_only=True)
 assert hold==pkg['hold'] and hold not in names and names==pkg['donors']
 net=Branch(pkg['dim'],pkg['style']).cuda();net.load_state_dict(pkg['state']);net.eval()
 x,v,g=data;out=[]
 for a,b in zip(x.split(384),v.split(384)):
  out.append(net(((a-pkg['mu'])/pkg['sd']).clip(-6.,6.),b))
 return {k:t.cat(y).transpose(0,1).to(t.float32 if i==0 else t.float16).cpu().numpy() for i,(k,y) in enumerate(zip(['logit','win','delay'],zip(*out)))}
def run(args):
 setup(1949);tic=time.time()
 for s in args.hold:scopes(s)
 data={j:personal_plus(j,args.kind) for j in ALL}
 print('loaded',args.tag,data[1][0].shape,round(time.time()-tic,2),t.cuda.memory_allocated()/1e9,flush=True)
 for seed in args.seed:
  for s in args.hold:
   other=ids(s,ALL)
   if predpath(args.tag,s,seed).exists():continue
   fit(data,other,s,seed,args)
   out=predict(data[s],netpath(args.tag,s,seed),s,other)
   save(predpath(args.tag,s,seed),donors=other,**out)
   print('complete',args.tag,s,seed,flush=True)
if __name__=='__main__':
 p=parser();p.add_argument('--style',default='explicit');run(p.parse_args())

