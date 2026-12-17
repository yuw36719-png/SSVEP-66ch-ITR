"""Queries imply 5 x 4 directed hypotheses. Use a Student predictive margin or the expected reversible information."""
from facts600 import *
from blockeval import logits_group,outsiders,correction,blend,BSEEDS,RSEEDS
LAGS=np.array([1,2,4,8,14,24],dtype='f')
def races(s,seeds=RSEEDS,tag='race'):
 scopes(s)
 mu,sc,score=0.,0.,0.
 for j in seeds:
  a=load(f'cache/{tag}_{s:02}_{j}.npz')
  assert a['donors'].tolist()==ids(s,ALL)
  y=a['shift'].astype('f');z=a['scale'].astype('f')
  score+=a['logit']/len(seeds);mu+=y/len(seeds);sc+=(z*z+.5*y*y)/len(seeds)
 return score,mu,np.sqrt((sc-.5*mu*mu).clip(.001))
def tcdf(z):
 # Student-t with four degrees of freedom, closed form
 a=z/np.sqrt(4+z*z)
 return .5+a*(.75-.25*a*a)
def expectation(shift,scale,v,p,pb,kind='max',ratio=.64):
 # Future potential pair comparisons for each *stated* true direction.
 jump=(v[...,None]-v[...,None,:]).astype('f')*ratio
 z=(jump[...,None]+shift)/scale
 pair=tcdf(z)
 i=np.arange(5);pair[...,i,i,:]=1.
 worst=pair.min(-2);joint=pair.prod(-2)
 survival=.5*(worst+joint) if kind=='mix' else worst if kind=='max' else joint
 d=v.argmax(-1);member=(D==d[...,None])
 n=len(p);phase=np.minimum(LAGS,(24-np.arange(n))[:,None,None]).clip(1.)
 # Estimated gain from correcting the current winner if one of the other four is actually true.
 gains=pb[...,None,None]*survival*p[...,None]*(~member[...,None])
 losses=pb[...,None,None]*(1.-survival)*p[...,None]*member[...,None]
 rescue=gains.sum(-2);fail=losses.sum(-2)
 return dict(rescue=rescue,fail=fail,phase=phase,gains=gains,losses=losses,worst=worst,joint=joint)
def scores(out,pb,fee=.0174):
 r=out['rescue'];f=out['fail'];duration=out['phase']
 pos=r+.93*(1.-pb[...,None]);neg=f+fee*duration
 ratio=np.log((pos+.004)/(neg+.004))
 net=pos-neg
 scores={f'l{int(n)}':ratio[...,j] for j,n in enumerate(LAGS)}
 scores.update(maximum=ratio.max(-1),allvalue=net.max(-1)/.047,percost=(net/duration).max(-1)/.025)
 return scores
def information(shift,scale,d):
 # The two hypotheses disagree in sign: the means of their same oriented margin differ by mu_ij + mu_ji.
 # Cancels any evidence trend independent of the truth, including reversion to the mean.
 h=np.minimum(LAGS,(24-np.arange(len(d)))[:,None,None,None]).clip(1.)
 def pick(a):return np.take_along_axis(a,d[...,None,None,None],axis=2).squeeze(2)
 dm=pick(shift)+pick(shift.swapaxes(-2,-3))
 var=.5*(pick(scale)**2+pick(scale.swapaxes(-2,-3))**2)
 signal=dm**2/(var*1.58+.012)
 corrected=signal/h
 return corrected.clip(.004,18.)
def mixrule(x,v,p,d,rate,m=None):
 # Original rate table with a new *per competing direction* predictive rate.
 if m is None:_,m=risk(x,v,p,d)
 b=x['pb'];win=m['win']
 prob=policy_table()
 loc=np.log(np.clip(rate/.04,1,250))*53/np.log(250)
 gap=np.log(win[...,None].clip(1.e-8)/p.clip(1.e-8))
 args=np.stack([loc,np.broadcast_to(24-np.arange(len(v))[:,None,None],loc.shape),20.*np.abs(gap)],0)
 w=map_coordinates(prob,args,order=1,mode='nearest')
 per=(w*(p+win[...,None])+np.maximum(0.,p-win[...,None]))*(D!=d[...,None])
 value=np.log((b*per.sum(-1)+.95*(1-b)+.002)/.0176)
 return value,per
def startpoint(s,blockseeds=BSEEDS,tag='adaptive',conf=1.,vote=0.,race=None):
 x,z,v,p,q,h,r,rp,m=basefacts(s)
 if tag=='ext':return x,v,p,h,r-.7,m
 gl=logits_group(s,blockseeds)
 lg=outsiders(x['g'],gl)
 b=blend(x['pb'],lg,.75,1.,'odds')
 if tag=='patch':b=blend(x['pb'],lg,.70,.95,'prob')
 x=dict(x,pb=b)
 dv=.095*correction(s)
 l=np.log((.5*p+.5*q).clip(1e-25))
 if vote:
  adj=3.*np.tanh((.91*ctr(race)-ctr(v+dv))/3.)
  dv=dv+vote*adj
 v=v+dv
 p=softmax(l+conf*dv,-1)
 h=choose(x,v)
 r,m=risk(x,v,p)
 return x,v,p,h,r-.7,m
def evaluate(s,seeds,blockseeds=BSEEDS,tag='adaptive'):
 score,mu,scale=races(s,seeds)
 x,v,p,h,r,m=startpoint(s,blockseeds,tag)
 d=m['d'];b=x['pb'];sp=m['speed']*.5
 vel=information(mu,scale,d)
 info=vel[...,:4].mean(-1)
 short=vel[...,:2].mean(-1)
 medium=vel[...,2:4].mean(-1);long=vel[...,4:].mean(-1)
 avg=(sp*info).clip(1.e-5)**.5
 reverse=info[...,np.array([4,3,0,2,1])]
 mean=np.broadcast_to(((info*(D!=d[...,None])).sum(-1)*.25)[...,None],info.shape)
 result={'r':r,'h':h}
 for name,w in [('challenge',info),('instant',short),('near',medium),('later',long),('fusion',avg),
               ('reverse',reverse),('average',mean),('low',info*.50),('high',info*2.),('constant',sp*0.+.8)]:
  vv,per=mixrule(x,v,p,d,w,m)
  result[name]=.81*(vv-m['dp'])
  if name=='challenge':
   result['center_only']=.81*(vv-m['dp'])*m['cl']
   result['opp_only']=.81*(vv-m['dp'])*m['ol']
   result['most']=np.log((b*per.max(-1)+.95*(1.-b)+.002)/.0176)-m['dp']
 for j,fac in enumerate([.44,.64,.90]):
  for method in (['max','mix','joint'] if j==1 else ['mix']):
   choices=expectation(mu,scale,v,p,b,method,fac)
   for key,z in scores(choices,b).items():
    result[method+str(j)+'_'+key]=z
 # odds controls expressed from current probabilities alone
 cur=take(p,d);dyn=np.log(cur.clip(1e-9)/(1.-cur).clip(1e-9))
 result['simple']=np.tanh((2.0-dyn)/1.35)
 result['neural']=np.tanh((2.3-take(score,d)+logsumexp(np.where(d[...,None]==D,-1e6,score),-1))/1.35)
 return {k:a.astype('f') for k,a in result.items()}
def dev(seeds,blockseeds):
 from eval600 import Dev,stackdata,onlylabel,display
 e=Dev()
 for tag in ['adaptive','ext']:
  f=stackdata(lambda s:evaluate(s,seeds,blockseeds,tag))
  h=f.pop('h');r=f.pop('r');lb=onlylabel(h);zone=abs(r)<.45
  cuts=np.arange(-.30,.241,.02).round(3)
  e.test('ref',r,cuts,lab=lb,mode=tag,wt=0.,ref=0.)
  for key,u in f.items():
   v=u-r if (key.startswith(('mix','joint','max')) or key in ['simple','neural']) else u
   shift=np.median(v[zone])
   for wt in [.15,.3,.55,.8,1.]:
    e.test(key,r+wt*(v-shift),cuts,lab=lb,mode=tag,wt=wt,ref=shift)
  print('branch',tag,flush=True)
  display(e.results().query('mode==@tag'),['wt','ref'],n=10)
 e.results('pairs_r'+str(len(seeds))+'b'+str(len(blockseeds)))
if __name__=='__main__':dev(RSEEDS[:int(sys.argv[1])],BSEEDS[:int(sys.argv[2])])

