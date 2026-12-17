"""Survival and competing risks using a nested donor panel. All clocks agree with the archived 25 looks."""
from push17 import *
from train600 import t,gpu,lng,setup,picked,nn,F,device
import panel600 as panel, recursion600 as rt, dual600 as dual
SEED=2719
def model(s):return HERE/f'locks/value_{1+panel.mt.fold(s):02}_{SEED}.pt'
def prepare(s,ref=None):
 # A training donor has only his/her own data, plus a teacher that excludes both donor and recipient groups.
 z=rt.anchor(s);f=rt.feature_bank(s)
 with np.load(P.I.pv(s)) as fp:cov=gpu(fp['r8_t40_l13'])
 sensor=load(path(s,'sensor'));parts=list(map(gpu,inputs(sensor)))
 dx=sum(parts)+.14*cov-.12*z['var']
 if ref is not None:
  assert s in panel.roster(ref);panel.verify(ref,panel.roster(ref))
  bank=panel.mt.br.personal_plus(s,'minimal')
  patch=panel.mt.bl.training_data([s])
  teach,future,group=panel.mt.simulate(ref,s,bank,patch)
  center=lambda v:v-v.mean(-1,keepdim=True)
  delta=.36*(.94*center(teach)-center(z['proposed']))
  v=z['proposed']+delta+.87*dx
  post=(z['own_lp']+.74*delta+.76*dx).softmax(-1)
  b=t.sigmoid(.25*t.logit(z['base'].clip(1e-5,1-1e-5))+.75*t.logit(group.clip(1e-5,1-1e-5)))
 else:
  check(s)
  a,c,r,lab,k,score=work(s)
  z0=r['z'];corr=delta_fields(sensor,cov.cpu().numpy(),r['active'],a['taper'])
  v=gpu(z0['v']+corr)
  post=gpu(softmax(np.log(z0['p'].clip(1e-30))+.80*corr,-1));b=gpu(z0['b'])
  teach=gpu(a['branch']);future=gpu(a['future'])
 x,u,p,key=rt.pack(z,f,lng(A//200),v,post,b)
 d=v.argmax(-1)
 def rel(y,scale):return ((y-picked(y,d)[...,None])/scale).asinh()
 more=[rel(teach-v,1.),rel(teach,4.),rel(cov,.75),rel(dx,.36)]
 for h in parts:
  more.extend([rel(h,.18),rel(h-t.cat((h[:1],h[:-1])),.1)])
 for j in range(future.size(-1)):
  conf=future[...,j];more.extend((conf,t.logit(conf.clip(1e-4,.9999))*.25))
 aux=t.stack(more,-1).transpose(0,1)
 return t.cat((x,aux),-1),u,p,key
def delta_fields(sensor,cov,active,taper):
 a,b,c,d=inputs(sensor)
 return c+d+a+b+(.165*cov-.16*active[...,None]*taper)
def train(ref,epochs=11):
 if model(ref).exists():return
 setup(SEED);tic=time.time()
 names=panel.roster(ref);panel.verify(ref,names)
 dataset=[prepare(s,ref) for s in names]
 x,u,p,key=[t.cat(z) for z in zip(*dataset)]
 del dataset
 print('prepared',ref,names,x.shape,round(time.time()-tic,1))
 y,ok=rt.target(key,lng(Y).repeat(len(names)))
 mx,sx=rt.normalize(x,(0,1,2));mu,su=rt.normalize(u,(0,1))
 net=dual.Hindsight(x.size(-1),u.size(-1)).cuda()
 opt=t.optim.AdamW(net.parameters(),lr=.0043,weight_decay=.04,fused=True)
 sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00037)
 trust=picked(p,key[...,1]);prior=trust[...,None]-gpu([.922,.883,.818])
 weight=(.35+1.0*t.exp(-.5*((trust-.83)/.159)**2))*(250./(gpu(M)[None]+110.))**.75
 valid=(t.arange(25,device=device)<24)[None]
 rolling=None;stop=prior>=0.
 for ep in range(epochs):
  net.train();tot=t.zeros(3,device=device)
  success,tau=dual.supervision(stop,ok);output=t.empty_like(prior)
  for j in t.randperm(len(x),device=device).split(576):
   a,s,l,_=net(x[j],u[j],p[j])
   logit=p[j].clip(min=1.e-12).log()+a
   cls=-picked(logit.log_softmax(-1),y[j])
   loss1=F.binary_cross_entropy_with_logits(dual.select(s,y[j]),success[j],reduction='none').mean(-1)
   ll=dual.select(l,y[j]);loss2=(ll-tau[j]*ll.log()).mean(-1)
   score=dual.utility(p[j],key[j],a,s,l)
   monotone=F.relu(score[...,1:]-score[...,:-1]).square().mean(-1)
   # Distinct outcomes for correction vs damage; include a duration consistency loss.
   wait=(p[j][...,None]*l).sum(-2)
   robust=F.smooth_l1_loss(wait.log(),tau[j].log(),reduction='none').mean(-1)
   w=weight[j];loss=((cls+.015*a.square().mean(-1)+valid*(1.6*loss1+.085*loss2+.02*monotone+.048*robust))*w).sum()/w.sum()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.7);opt.step()
   with t.no_grad():
    output[j]=score.detach()
    tot+=t.stack([(cls.detach()*w).sum(),(loss1.detach()*w).sum(),w.sum()])
  sched.step()
  if ep>=2:
   rolling=output if rolling is None else .55*rolling+.45*output
   stop=rolling-((.24 if ep<6 else .099)*prior/.05)<=0.
  if ep in (0,4,epochs-1):print('fitted',ref,ep,np.round((tot[:2]/tot[2]).cpu().numpy(),5),round(time.time()-tic,2))
  assert t.isfinite(tot).all()
 dest=model(ref);tmp=dest.with_suffix('.tmp')
 t.save(dict(state=net.state_dict(),mx=mx,sx=sx,mu=mu,su=su,n=x.size(3),q=u.size(2),donors=names,hold=panel.tagid(ref),seed=SEED),tmp)
 tmp.replace(dest)
