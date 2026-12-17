"""Five rival scenarios plus outside, with three explicit exchange rates between delay and errors.
Future observations in this file construct supervision only for the allowed training donors.
"""
from train600 import *
import recursion600 as rt
import panel600 as inner
FEES=[.0115,.0174,.026]
class Hindsight(nn.Module):
 def __init__(self,n,q,width=48):
  super().__init__()
  self.global_head=nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Dropout(.17),nn.Linear(64,36),nn.SiLU())
  self.summary=nn.Sequential(nn.Linear(36*3+q,64),nn.SiLU())
  self.rnn=nn.GRU(64,width,batch_first=True)
  self.context=nn.Sequential(nn.Linear(64+width+36+1,72),nn.SiLU(),nn.Dropout(.12),nn.Linear(72,40))
  self.ext=nn.Sequential(nn.Linear(64+width+1,48),nn.SiLU(),nn.Linear(48,40))
  self.response=nn.Sequential(nn.Linear(40+40+40,48),nn.SiLU(),nn.Linear(48,1+2*len(FEES)))
 def forward(self,x,u,base,hidden=None):
  z=self.global_head(x)
  agg=self.summary(t.cat([z.mean(2),z.amax(2),(z*base[...,:5,None]).sum(2),u],-1))
  h,hidden=self.rnn(agg,hidden)
  a=t.cat((h,agg),-1)
  internal=self.context(t.cat((a.unsqueeze(2).expand(-1,-1,5,-1),z,base[...,:5,None]),-1))
  external=self.ext(t.cat([a,base[...,5:6]],-1))
  all_=t.cat([internal,external.unsqueeze(2)],2)
  ctx=(base[...,None]*all_).sum(2,keepdim=True)
  raw=self.response(t.cat([all_,ctx.expand_as(all_),all_.amax(2,keepdim=True).expand_as(all_)],-1))
  score,succ,duration=raw.split((1,len(FEES),len(FEES)),-1)
  return score.squeeze(-1),succ,1.+F.softplus(duration),hidden
def supervision(stop,ok):
 results=[rt.teacher(z,ok) for z in stop.unbind(-1)]
 return tuple(t.stack(a,-1) for a in zip(*results))
def select(v,key):return v.gather(2,key[:,:,None,None].expand(-1,-1,1,v.size(-1))).squeeze(2)
def utility(base,ids,correction,success,duration):
 p=(base.clip(min=1.e-12).log()+.70*correction).softmax(-1)[...,None]
 chosen=(ids[...,1,None]==t.arange(6,device=device))[...,None]
 q=success.sigmoid()
 gain=(~chosen)*p*q
 reversal=chosen*p*(1.-q)
 fee=(p*duration).sum(-2)*gpu(FEES)
 return t.log((gain.sum(-2)+.003)/(reversal.sum(-2)+fee+.003))
def optimize(data,names,negative_key,seed,args,mode):
 path=netpath(args.tag,negative_key,seed)
 if path.exists():return
 setup(seed);start=time.time()
 x,u,p,key=[t.cat([data[s][i] for s in names]) for i in range(4)]
 target,ok=rt.target(key,lng(Y).repeat(len(names)))
 mx,sx=rt.normalize(x,(0,1,2));mu,su=rt.normalize(u,(0,1))
 net=Hindsight(x.size(-1),u.size(-1)).cuda()
 opt=t.optim.AdamW(net.parameters(),lr=.0038,weight_decay=.025,fused=True)
 sch=t.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.00028)
 prob=picked(p,key[...,1]);margin=prob[...,None]-gpu([.925,.885,.83])
 valid=(t.arange(25,device=device)<24)[None]
 stop=margin>=0.
 trust=(.45+.86*t.exp(-.5*((prob-.82)/.17)**2))*(265./(gpu(M)[None]+135.))**.65
 history=[];rolling=t.zeros_like(margin)
 for ep in range(args.epochs):
  net.train();tot=t.zeros(6,device=device)
  success,tau=supervision(stop,ok)
  readings=t.empty_like(margin)
  for ix in t.randperm(len(x),device=device).split(args.batch):
   a,s,l,_=net(x[ix],u[ix],p[ix]);w=trust[ix];y=target[ix]
   logit=(p[ix].clip(min=1.e-12).log()+a)
   nll=-picked(logit.log_softmax(-1),y)
   ss=select(s,y);ll=select(l,y)
   bce=F.binary_cross_entropy_with_logits(ss,success[ix],reduction='none').mean(-1)
   wait=(ll-tau[ix]*ll.log()).mean(-1)
   # Empirical future correctness is binary. The calibrated target duration is a conditional expectation.
   # The consistency penalty compares nearby exchange rates within a single realized trial.
   score=utility(p[ix],key[ix],a,s,l)
   monotonic=F.relu(score[...,1:]-score[...,:-1]).square().mean(-1)
   loss=((.74*nll+.012*a.square().mean(-1)+valid*(1.35*bce+.07*wait+.03*monotonic))*w).sum()/w.sum()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.6);opt.step()
   with t.no_grad():
    readings[ix]=score.detach()
    tot+=t.stack([v.sum() for v in [w*nll.detach(),w*bce.detach(),w*(tau[ix]-ll.detach()).abs().mean(-1),w,w*monotonic.detach(),w*ok[ix]]])
  sch.step()
  if ep>=2 and mode!='fixed':
   rolling=readings if ep==2 else .62*rolling+.38*readings
   if ep>=3:stop=rolling-((.22 if ep<7 else .075)*margin/.05)<=0.
  stats=t.cat([tot[:3]/tot[3],tot[4:]/tot[3],stop.float().mean((0,1))]).cpu().tolist()
  history.append(stats)
  if ep in [0,4,args.epochs-1]:print('conditional',negative_key,seed,ep+1,np.round(stats,4),round(time.time()-start,2),flush=True)
 assert np.isfinite(history).all()
 tmp=path.with_suffix('.tmp')
 t.save(dict(state=net.state_dict(),mx=mx,sx=sx,mu=mu,su=su,n=x.size(3),q=u.size(2),donors=names,hold=negative_key,
  seed=seed,history=history,mode=mode),tmp)
 tmp.replace(path)
@t.inference_mode()
def predict(path,s,held,seed):
 scopes(s)
 a=t.load(path,map_location=device,weights_only=True)
 assert a['donors']==inner.roster(s) and a['hold']==inner.tagid(s) and a['seed']==seed
 net=Hindsight(a['n'],a['q']).cuda();net.load_state_dict(a['state']);net.eval()
 x,u,p,_=held
 preds=net(((x-a['mx'])/a['sx']).clip(-6.,6.),((u-a['mu'])/a['su']).clip(-6.,6.),p)
 return {k:v.transpose(0,1).cpu().numpy() for k,v in zip(('adj','win','duration'),preds[:3])}
