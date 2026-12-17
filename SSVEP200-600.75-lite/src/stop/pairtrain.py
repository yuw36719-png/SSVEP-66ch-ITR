"""Cross-subject residual spatial experts and conditional forecasts of evidence increments."""
from train600 import *
from addition import *
from train600 import setup,lng,gpu,bank,donors,predpath,netpath,roles,mcdir,picked,parser,personal
LAGS=[1,2,4,8,14,24]
def build(s,kind):
 x,v,g=personal(s,kind)
 # Causal personal log-score: filter discrepancies are in the same units as matched-filter log likelihood.
 with np.load(f'cache/global{s:02}.npz') as a:
  m=gpu(a['aux'][...,0,:]).transpose(0,1)
  adj=m[...,1:].mean(-1)-m[...,0]
  v0=v+.10*adj
 return x,v0,g
class Race(nn.Module):
 def __init__(self,dim,readout='hier',base=48):
  super().__init__();self.readout=readout
  self.register_buffer('role',roles())
  self.register_buffer('eye',t.eye(5))
  self.layer=nn.Sequential(nn.Linear(dim+5,112),nn.SiLU(),nn.Dropout(.15),nn.Linear(112,64),nn.SiLU())
  self.context=nn.Linear(64,24)
  self.gru=nn.GRU(88,base,batch_first=True)
  self.embed=nn.Sequential(nn.Linear(88+base,64),nn.SiLU(),nn.Dropout(.10),nn.Linear(64,51))
  self.between=nn.Sequential(nn.Linear(39,32),nn.SiLU(),nn.Linear(32,1))
  self.later=nn.Sequential(nn.Linear(42,40),nn.SiLU(),nn.Dropout(.07),nn.Linear(40,12))
 def forward(self,X,V,truth=None):
  n,k=X.shape[:2]
  q=self.layer(t.cat([X,self.eye.expand(n,k,5,5)],-1))
  c=self.context(q.mean(2,keepdim=True)).expand(-1,-1,5,-1)
  z=t.cat((q,c),-1)
  h=self.gru(z.transpose(1,2).reshape(n*5,k,-1))[0].view(n,5,k,-1).transpose(1,2)
  l,r,b=self.embed(t.cat([z,h],-1)).split([16,16,19],-1)
  gap=V[...,None]-V.unsqueeze(-2)
  f=t.cat([l.unsqueeze(-2).expand(-1,-1,-1,5,-1),r.unsqueeze(-3).expand(-1,-1,5,-1,-1),self.role.expand(n,k,5,5,5),t.asinh(gap/3.)[...,None],
       (gap/(2.+gap.abs()))[...,None]],-1)
  vote=b[...,0,None]+(l@r.transpose(-1,-2))*.21+self.between(f).squeeze(-1)
  edge=gap+vote-vote.transpose(-2,-1)
  if self.readout=='direct':u=V+vote.mean(-1)
  elif self.readout=='joint':u=-t.logsumexp(-edge,-1)
  elif self.readout=='hier':
   # Every rival must be accounted for before elimination. Normalize the four noncentral possibilities conditionally.
   center=t.logsumexp(-edge[...,4,:4],-1,keepdim=True)
   card=F.log_softmax(-t.logsumexp(-edge[...,:4,:4],-1),-1)
   u=t.cat([card+center,t.zeros_like(center)],-1)
  else:raise KeyError(self.readout)
  u=u-u.mean(-1,keepdim=True)
  def at_truth(x):
   if truth is None:return x
   return x.gather(2,truth[:,None,None,None,None].expand(-1,k,1,5,x.size(-1)))
  # Survival of a claim under a donor future. Only its true hypothesis contributes a supervised increment.
  cpair=t.cat([at_truth(f[...,:32]),at_truth(f[...,32:]),at_truth((b[...,1:4].unsqueeze(-2)-b[...,1:4].unsqueeze(-3)))],-1)
  delta,sc=self.later(cpair).chunk(2,-1)
  steps=(24-t.arange(k,device=device))[:,None].minimum(lng(LAGS)[None]).float()[None,:,None,None,:]
  # Mean and scale grow with horizon. The temporal state is causal, never bidirectional.
  spread=(.17+F.softplus(sc))*(steps+.25).sqrt()
  drift=delta*(steps+.25)**.72
  return u,drift,spread
def fitrace(data,names,s,seed,tag,epochs,batch,style):
 assert s not in names
 path=netpath(tag,s,seed)
 if path.exists():return
 setup(seed);tic=time.time()
 X,V,G=[t.cat([data[j][i] for j in names]) for i in range(3)]
 truth=lng(Y).repeat(len(names));d=truth%5;valid=(truth[:,None]//5==G)
 mask=valid.float()*(280./(130.+gpu(M)[None]))**.9
 sd,mu=t.std_mean(X,dim=(0,1,2),keepdim=True);sd.clamp_min_(.115)
 X.sub_(mu).div_(sd).clamp_(-5,5)
 net=Race(X.size(-1),style).cuda()
 opt=t.optim.AdamW(net.parameters(),lr=.0033,weight_decay=.024,fused=True)
 sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00027)
 k=t.arange(25,device=device)
 ix=(k[:,None]+lng(LAGS)[None]).clamp_max(24)
 truthmargin=V.gather(2,d[:,None,None].expand(-1,25,1))-V
 changes=truthmargin[:,ix].transpose(2,3)-truthmargin[...,None]
 ok=valid[:,ix]&(k[:,None]<24)[None]
 ix0=(t.arange(5,device=device)!=d[:,None])
 logs=[]
 for ep in range(epochs):
  net.train();tot=t.zeros(4,device=device)
  for j in t.randperm(len(X),device=device).split(batch):
   pred,delta,sd1=net(X[j],V[j],d[j])
   target=d[j,None].expand(-1,25)
   z=picked(pred,target)
   w=mask[j]
   nll=t.logsumexp(pred,-1)-z
   pair=F.softplus(pred-z[...,None]).mean(-1)
   spread=sd1.squeeze(2)
   res=(changes[j]-delta.squeeze(2))/spread
   # Student t predictive log loss with four degrees of freedom.
   err=spread.log()+2.5*t.log1p(.25*res.square())
   weight=(ok[j].unsqueeze(2)&ix0[j,None,:,None]).float()
   later=(err*weight).sum((-1,-2))/24
   loss=((nll+.22*pair+.28*later)*w).sum()/w.sum()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.4);opt.step()
   tot+=t.stack([v.detach().sum() for v in [nll*w,later*w,(pred.argmax(-1)==target).float()*w,w]])
  sched.step()
  logs.append((tot[:3]/tot[3]).cpu().tolist())
  if ep in [0,5,epochs-1]:print('fit',tag,s,seed,ep+1,np.round(logs[-1],4),round(time.time()-tic,2),flush=True)
 assert np.isfinite(logs).all()
 tmp=path.with_suffix('.tmp');t.save(dict(state=net.state_dict(),mu=mu,sd=sd,dim=X.shape[-1],donors=names,style=style,logs=logs,hold=s,seed=seed),tmp);tmp.replace(path)
@t.inference_mode()
def predict(data,path,hold,names=None):
 pkg=t.load(path,map_location=device,weights_only=True)
 if names is not None:assert names==pkg['donors']
 assert hold==pkg['hold'] and hold not in pkg['donors']
 net=Race(pkg['dim'],pkg['style']).cuda();net.load_state_dict(pkg['state']);net.eval()
 X,V,G=data
 out=[]
 for a,b in zip(X.split(384),V.split(384)):
  out.append(net(((a-pkg['mu'])/pkg['sd']).clamp(-5.,5.),b))
 return {k:t.cat(w).transpose(0,1).to(t.float32 if i==0 else t.float16).cpu().numpy()
    for i,(k,w) in enumerate(zip(['logit','shift','scale'],zip(*out)))}
def train(args):
 setup(1005)
 people=ALL if args.grp=='all' else sorted(set(DEV+args.hold))
 for s in args.hold:scopes(s)
 tic=time.time();data={j:build(j,args.kind) for j in people}
 print('loaded',len(data),args.kind,data[1][0].shape,round(time.time()-tic,2),flush=True)
 for seed in args.seed:
  for s in args.hold:
   names=donors(s,args.grp)
   if predpath(args.tag,s,seed).exists():continue
   fitrace(data,names,s,seed,args.tag,args.epochs,args.batch,args.style)
   out=predict(data[s],netpath(args.tag,s,seed),s,names)
   save(predpath(args.tag,s,seed),donors=np.array(names),**out)
   print('done',args.tag,s,seed,flush=True)
if __name__=='__main__':
 p=parser();p.add_argument('--style',default='hier');train(p.parse_args())

