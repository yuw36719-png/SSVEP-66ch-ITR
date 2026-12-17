"""Recursive opportunity estimates for five within-block truths and one exterior event.
Training builds the next-stop target only on other donors. Each update at test is feed-forward and causal.
"""
from train600 import *
from calib600 import file_stats
from private600 import pv
def anchor(s):
 # Only the individually calibrated path is legal on donors.
 with np.load(REF/f'cache/bank{s:02}.npz') as u:
  x=gpu(u['X'][...,:34]);g=lng(u['g']);v=gpu(u['ref'])
 with np.load(pv(s)) as u:
  root=gpu(u['shift']);cov=gpu(u['r5_t0_l13']);var=gpu(u['r5_t13_l13'])
  likelihood=gpu(u['root']);cls=gpu(u['sub3']);delta=gpu(u['contrast7'])
 change=.14*root+.1*cov+.18*var
 lp=3.*x[...,1].sinh()+change
 b=(1.001-.12*t.exp(2.*x[...,0,14].sinh())).clip(1e-5,1.-1.e-5)
 return dict(g=g,private=v,own_lp=lp,proposed=v+change,base=b,root=root,cov=cov,var=var,sig=likelihood,low=cls,delta=delta,records=x)
def feature_bank(s):
 a=load(file_stats(s))
 return {k:gpu(a[k]) for k in ['temperature','curve','acc0','win0','cut0','damage4','repair4','speed1','speed4','speed14','strength','corr4','bias4','late_bias']}
def logprob(z):
 b=z.log_softmax(-1)
 return (b-t.log1p(-b.exp().clip(max=.9999999))).clip(-12.,12.)
def pack(a,z,owner,v=None,p=None,b=None):
 g=a['g'];n,k=g.shape
 if v is None:v=a['proposed']
 if p is None:p=a['own_lp'].softmax(-1)
 if b is None:b=a['base']
 lp=p.clip(min=1e-12).log()
 d=v.argmax(-1);i=t.arange(5,device=device)
 m=(d[...,None]==i);c=d==4
 center=(m.logical_not()&((d[...,None]==4)|(i==4)))
 opp=(~m)&(~center)&((i-d[...,None]).abs()==2)
 side=(~m)&(~center)&(~opp)
 x0=a['records']
 def step(x):return t.cat([x[:1],x[:-1]],0)
 def local(x):return t.where((g==step(g))[...,None],step(x),x)
 def dif(y):return y-picked(y,d)[...,None]
 def gap(y):return picked(y,d)-t.logsumexp(y.masked_fill(m,-1e4),-1)
 def diff(y):return (y-y.mean(-1,keepdim=True))
 n0=t.arange(n,device=device)[:,None];ix=(n0,owner,g,d)
 extra=[]
 def sh(x,q=1.):return t.asinh(x/q)
 best=gap(v);prior=gap(lp);leader=gap(a['private'])
 refresh=(g!=step(g));change=(d!=step(d));margin=logprob(lp)
 common=[sh(best,3.),sh(prior,3.),sh(leader,3.),sh(best-prior,.4),sh(best-leader,.75),
    sh(best-gap(local(v)),1.),sh(prior-gap(local(lp)),1.),sh(gap(a['sig']),5.),sh(gap(a['low']),4.),
    c.float(),refresh.float(),change.float(),n0.float()/10.-1.,sh(t.logit(b.clip(1e-5,1.-1e-5)),3.),
    sh(t.logit(a['base'].clip(1e-5,1.-1e-5)),3.),sh(t.logit(b.clip(1e-5,1.-1e-5))-t.logit(step(b).clip(1e-5,1.-1e-5)),1.),
    (p*center).sum(-1),(p*opp).sum(-1),(p*side).sum(-1),p.max(-1).values,picked(p,d),-(p*lp).sum(-1)]
 common.extend([z[x][n0,owner] for x in ['temperature','curve','damage4','repair4']])
 common.extend([z[x][owner][None] for x in ['cut0','acc0','win0']])
 common.extend([x0[...,0,j] for j in [9,10,11,12,13,14,16,17,18,19]])
 state=t.stack(t.broadcast_tensors(*common),-1)
 extra.extend([m.float(),center.float(),opp.float(),side.float(),(i==4).float(),(i==0).float(),(i==1).float(),
     (i==2).float(),p,sh(margin,2.),sh(dif(v),3.),sh(dif(lp),3.),sh(dif(v-lp),.5),
     sh(dif(v-local(v))),sh(dif(lp-local(lp)))])
 for key,scale in [('private',3),('proposed',3),('own_lp',3),('root',1.2),('var',.5),('cov',.45),('sig',5.),('low',3.),('delta',1.)]:
  y=a[key];extra.extend([sh(dif(y),scale),sh(diff(y),scale)])
 extra.extend([sh(dif(v-a['private']),.8),sh(dif(lp-a['own_lp']),.7)])
 for key in ['speed1','speed4','speed14','strength','corr4','bias4','late_bias']:
  y=z[key][ix]
  extra.extend([sh(y),sh(y.mean(-1,keepdim=True))])
 extra.extend([x0[...,j] for j in [2,3,4,5,7,8,21,22,23,24,25,26,29,32]])
 feats=t.stack(t.broadcast_tensors(*extra),-1)
 # Container is batch, look, candidate. No across-query operation downstream at test.
 base=t.cat([p*b[...,None],(1.-b)[...,None]],-1)
 ids=t.stack([g,d],-1)
 return tuple(u.transpose(0,1).contiguous() for u in (feats,state,base,ids))
def private(s):
 a=anchor(s);z=feature_bank(s)
 return pack(a,z,lng(A//200))
def held(s,z):
 scopes(s)
 return pack(anchor(s),feature_bank(s),lng(A//200),gpu(z['v']),gpu(z['p']),gpu(z['b']))
class Consequence(nn.Module):
 def __init__(self,n,q,width=48):
  super().__init__()
  self.embed=nn.Sequential(nn.Linear(n,56),nn.SiLU(),nn.Dropout(.12),nn.Linear(56,32),nn.SiLU())
  self.summary=nn.Sequential(nn.Linear(96+q,64),nn.SiLU())
  self.gru=nn.GRU(64,width,batch_first=True)
  self.node=nn.Sequential(nn.Linear(width+64+32+1,56),nn.SiLU(),nn.Dropout(.1),nn.Linear(56,3))
  self.outside=nn.Sequential(nn.Linear(64+width,32),nn.SiLU(),nn.Linear(32,3))
 def forward(self,x,state,base,h=None):
  n,k=x.shape[:2]
  z=self.embed(x)
  ctx=self.summary(t.cat([z.mean(2),z.amax(2),(z*base[...,:5,None]).sum(2),state],-1))
  hist,h=self.gru(ctx,h)
  info=t.cat([ctx,hist],-1)
  u=self.node(t.cat((z,info[:,:,None].expand(-1,-1,5,-1),base[...,:5,None]),-1))
  y=t.cat([u,self.outside(info).unsqueeze(2)],2)
  return y[...,0],y[...,1],1.+F.softplus(y[...,2]),h
def target(ids,labels):
 g=ids[...,0];d=ids[...,1]
 true=t.where((labels[:,None]//5)==g,labels[:,None]%5,5)
 hit=(true==d)
 return true,hit
def teacher(k,hit):
 # k = hard first-acceptance predicate for each look. Even when it says stop now, supervision is about continuing.
 j=t.arange(25,device=device)[None]
 stop=k.clone();stop[:,-1]=True
 next_=t.cummin(t.where(stop,j,24).flip(1),1)[0].flip(1)
 tau=t.cat([next_[:,1:],next_[:,-1:]],1)
 return hit.gather(1,tau).float(),(tau-j).float().clip(min=1.)
def reason(base,ids,adjust,success,delay,eta=.50,price=.0174):
 # Each possible truth contributes once. Current label is fixed by the decoder.
 posterior=(base.clip(min=1.e-12).log()+eta*adjust).softmax(-1)
 member=(ids[...,1,None]==t.arange(6,device=device))
 survive=success.sigmoid()
 good=(~member)*posterior*survive
 harm=member*posterior*(1.-survive)
 budget=(posterior*delay).sum(-1)*price
 return good.sum(-1),harm.sum(-1),budget,posterior
def normalize(x,dim):
 sd,mu=t.std_mean(x,dim=dim,keepdim=True)
 sd=sd.clip(min=.06)
 x.sub_(mu).div_(sd).clip_(-6.,6.)
 return mu,sd
def fit(data,names,s,seed,args):
 dest=netpath(args.tag,s,seed)
 if dest.exists():return
 setup(seed);assert s not in names
 start=time.time()
 x,u,p,j=[t.cat([data[r][i] for r in names]) for i in range(4)]
 truth,hit=target(j,lng(Y).repeat(len(names)))
 mx,sx=normalize(x,(0,1,2));mu,su=normalize(u,(0,1))
 net=Consequence(x.size(-1),u.size(-1)).cuda()
 opt=t.optim.AdamW(net.parameters(),lr=.004,weight_decay=.025,fused=True)
 sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.00024)
 cur=picked(p,j[...,1])
 score=.90-cur
 stop=score<=0
 steps=(t.arange(25,device=device)<24).float()[None]
 strength=(.54+.66*t.exp(-.5*((cur-.83)/.16).square()))*(260./(gpu(M)[None]+135.))**.62
 histories=[]
 expval=t.zeros_like(cur)
 for epoch in range(args.epochs):
  net.train();sums=t.zeros(6,device=device);values=t.zeros_like(cur)
  future,tau=teacher(stop,hit)
  for ix in t.randperm(len(x),device=device).split(args.batch):
   b=p[ix];id0=j[ix];y=truth[ix];w=strength[ix]
   adj,f,q,_=net(x[ix],u[ix],b)
   y0=(b.clip(min=1.e-12).log()+adj).log_softmax(-1)
   nll=-picked(y0,y)
   err=F.binary_cross_entropy_with_logits(picked(f,y),future[ix],reduction='none')
   dur=picked(q,y)
   dev=dur-tau[ix]*dur.log()
   # Every role is supervised by the factual future only in training donors. Log-rate loss targets the conditional mean.
   loss=((.65*nll+(1.4*err+.070*dev)*steps+.012*adj.square().mean(-1))*w).sum()/w.sum()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.5);opt.step()
   with t.no_grad():
    good,harm,fee,belief=reason(b,id0,adj,f,q,eta=.67,price=.0174)
    values[ix]=t.log((good+.003)/(harm+fee+.003))
    sums+=t.stack([q.sum() for q in [w*nll.detach(),w*err.detach(),w*(tau[ix]-dur.detach()).abs(),w,stop[ix].float(),(values[ix]<=0).float()]])
  sched.step()
  # Conservative policy iteration, with decisions recomputed for the next epoch. No gradient may pass backwards through a later packet.
  if epoch>=2:
   expval=values if epoch==2 else .65*expval+.35*values
   if epoch>=3:
    cutoff=.90-cur
    damp=.24*cutoff/.05 if epoch<7 else .09*cutoff/.05
    stop=expval+damp<=0
  trace=t.cat([sums[:3]/sums[3],sums[4:]/p.size(0)/25]).cpu().tolist()
  histories.append(trace)
  if epoch in [0,4,8,args.epochs-1]:print('policy',s,seed,epoch+1,np.round(trace,4),round(time.time()-start,2),flush=True)
 assert np.isfinite(histories).all()
 tmp=dest.with_suffix('.tmp')
 t.save(dict(state=net.state_dict(),mx=mx,sx=sx,mu=mu,su=su,n=x.size(3),q=u.size(2),donors=names,hold=s,seed=seed,history=histories),tmp)
 tmp.replace(dest)
@t.inference_mode()
def predict(data,s,names,path):
 scopes(s)
 a=t.load(path,map_location=device,weights_only=True)
 assert a['donors']==names and a['hold']==s and s not in names
 x,u,p,j=data;net=Consequence(a['n'],a['q']).cuda();net.load_state_dict(a['state']);net.eval()
 x=((x-a['mx'])/a['sx']).clip(-6.,6.)
 u=((u-a['mu'])/a['su']).clip(-6.,6.)
 preds=[]
 for x0,u0,p0 in zip(x.split(512),u.split(512),p.split(512)):
  y=net(x0,u0,p0)
  preds.append(y[:3])
 return {k:t.cat(v).transpose(0,1).cpu().numpy() for k,v in zip(['adj','win','duration'],zip(*preds))}
def run(args):
 import interpret600 as intr
 setup(826);tic=time.time()
 for s in args.hold:scopes(s)
 data={s:private(s) for s in ALL}
 assert all(all(t.isfinite(y).all() for y in v) for v in data.values())
 print('built',args.tag,[x.shape for x in data[1]],round(time.time()-tic,2),t.cuda.memory_allocated()/1e9,flush=True)
 for s in args.hold:
  a,c=intr.acquire(s);z=intr.evidence(a,c,A//200,boost=.10)
  particular=held(s,z)
  others=ids(s,ALL)
  for seed in args.seed:
   if predpath(args.tag,s,seed).exists():continue
   fit(data,others,s,seed,args)
   out=predict(particular,s,others,netpath(args.tag,s,seed))
   save(predpath(args.tag,s,seed),donors=np.array(others),**out)
   print('done',s,seed,flush=True)
if __name__=='__main__':run(parser().parse_args())

