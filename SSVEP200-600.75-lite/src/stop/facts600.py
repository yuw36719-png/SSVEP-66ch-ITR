"""Inference-only facts. Functions consume one query trajectory; vectorization never pools across trials."""
from foundation import *
from scipy.ndimage import map_coordinates
def monolithic(past,lag=1):
 # If fewer than lag observations are available, use the first.
 return past[np.maximum(np.arange(len(past))-lag,0)]
def past_local(x,g,lag=1,fill=None):
 ix=np.maximum(np.arange(len(g))-lag,0)
 z=g==g[ix]
 if fill is None:fill=x
 return np.where(z.reshape((*z.shape,)+(1,)*(x.ndim-2)),x[ix],fill)
def ewavg(v,dec=.72):
 z=np.empty_like(v);z[0]=v[0]
 for k in range(1,len(v)):z[k]=dec*z[k-1]+(1.-dec)*v[k]
 return z
def inversefive(v):
 # competition measured in centered log odds against the best alternative.
 r=v.max(-1,keepdims=True);m=np.where(v<r,v,-1e8)
 runner=m.max(-1,keepdims=True)
 runner=np.where((v==r).sum(-1,keepdims=True)>1,r,runner)
 return v-np.where(v==r,runner,r)
def role(d):
 i=d[...,None]
 center=(i==4)^(D==4)
 opp=(i!=4)&(D!=4)&(abs(i-D)==2)
 other=(i!=D)&~center&~opp
 return center,opp,other
def geometry(x,d,owner=None):
 t=np.arange(len(d))[:,None]
 if owner is None:owner=A//200
 g=x['g'];u=x['dist']
 def geom(ix):return u[ix,owner,g,d]
 lo=(t-3).clip(0);hi=(t+4).clip(0,24)
 sp=.5*((geom(20)-geom(1))/19)+.5*((geom(hi)-geom(lo))/(hi-lo)[...,None])
 return sp.clip(.05,12.),geom(t),geom(24)-geom(t)
def model_output(s):
 scopes(s)
 x=features(s);z=views(s)
 v,p,q=update(x,z)
 return x,z,v,p,q
def read_direct(s):
 scopes(s)
 with np.load(REF/f'direct/ext{s:02}.npz') as f:
  assert f['donors'].tolist()==ids(s,ALL)
  return np.concatenate([f['direct4'],f['direct5']])
def policy_table():
 from extract import m
 return m.option.policy_table(.011)
def risk(x,v,p,d=None,owner=None):
 # Equivalent to the ext prediction path using the frozen policy table.
 g=x['g'];n=len(g);b=x['pb']
 if d is None:d=v.argmax(-1)
 speed,cur,future=geometry(x,d,owner)
 loc=np.log(np.clip(speed*.5/.04,1,250))*53/np.log(250)
 win=take(p,d)
 rmask=D!=d[...,None]
 loggap=np.log(win[...,None].clip(1e-8)/p.clip(1e-8))
 args=np.stack([loc,np.broadcast_to(24-np.arange(n)[:,None,None],loc.shape),20.*np.abs(loggap)],0)
 prob=map_coordinates(policy_table(),args,order=1,mode='nearest')
 a=p/np.maximum(p+win[...,None],1e-9)
 per=(prob+np.maximum(0.,2*a-1))*(p+win[...,None])*rmask
 dp=np.log((b*per.sum(-1)+.95*(1.-b)+.002)/(.011*1.6))
 center,opp,ort=role(d)
 ce=(center*p).sum(-1);op=(opp*p).sum(-1)
 porth=(b-b*win-b*ce-b*op).clip(0.)
 severity=1.3*(1.-b)+.72*b*ce+1.18*porth+1.32*b*op
 expert=np.log((x['risk']+.001)/x['q'])+.65*np.log((severity+.002)/(x['pr'][...,0]+.002))
 k=M[:n,None]
 original=.19*expert+.81*dp-.23*(k/250.-1.)+.10*x['fac']
 den=np.maximum(1.e-7,(p*rmask).sum(-1))
 ol=op/den;cl=np.where(d==4,1.,ce/den)
 delta=.30*(ol-.08)-.12*(cl-.62)
 return original+delta,dict(d=d,dp=dp,expert=expert,win=win,ce=ce,op=op,ol=ol,cl=cl,delta=delta,per=per,
    speed=speed,cur=cur,future=future,angle=(p*rmask)/den[...,None])
def basefacts(s):
 x,z,v,p,q=model_output(s)
 h=choose(x,v)
 r,m=risk(x,v,p)
 r2,_=risk(x,v,q)
 label,orig,k,_=old(s)
 assert np.array_equal(label,h) and np.allclose(orig,r,rtol=0,atol=1.e-6) and np.array_equal(k,first(r)) and np.array_equal(r<=.70,orig<=.70)
 hp,rp,kp,_=old(s,'pool_ext')
 assert np.array_equal(hp,h) and np.allclose(rp,r2,rtol=0,atol=1.e-6) and np.array_equal(kp,first(r2))
 return x,z,v,p,q,h,r,r2,m
def proof(x,z,v,p,q,h,r,r2,m,direct,individual):
 # Each opponent is represented exactly once. Standard logits from the six frozen inputs, no query labels.
 d=m['d'];g=x['g'];same=(h//5==g)
 n=len(g);s=M[:n,None]/100
 f={}
 def add(k,t):f[k]=np.broadcast_to(t,d.shape).astype('f')
 add('time',np.log((s+.75)/2.5));add('short',np.clip((1.8-s)/1.25,-1,1))
 add('base',r-.70);add('pool',r2-.70);add('expert',m['expert']-m['dp'])
 add('center',d==4);add('opp',m['ol']);add('cr',m['cl']);add('fac',x['fac'])
 add('member',same);add('d',d);add('g',g)
 add('delta',m['delta']);add('p',m['win'])
 pb=x['pb'];add('patchp',pb)
 add('patch',np.log1p((1-pb)/.012));add('patch_sure',np.log((1-pb+.0005)/.005))
 add('dominance',np.log((x['share']+.001)/.45))
 weight=m['angle']
 others=m['per'];w=others/others.sum(-1,keepdims=True).clip(1.e-8)
 for a,b in [('pn',weight),('vn',w)]:
  add(a+'entropy',-(b*np.log(b.clip(1e-9))).sum(-1))
  add(a+'weak',1-b.max(-1))
  for key,mat in [('now',m['cur']),('later',m['future']),('rate',m['speed'])]:
   add(a+key,np.log1p((b*mat.clip(0.)).sum(-1)))
 add('energy',np.log((x['risk']+.001)/x['q']))
 add('overlap',np.log((p*(D!=d[...,None])).max(-1).clip(1e-10)/m['win'].clip(1e-10)))
 miss=D!=d[...,None]
 center,opp,orth=role(d)
 def safeview(y):return np.log(y.clip(1.e-9))
 series={'p':safeview(p),'v':v,'q':safeview(q),'b':x['v'],'e':z.mean(0),'o':individual,'dir':direct.mean(0),'scene':z[:3].mean(0),'edge':z[3:].mean(0)}
 for stem,val in series.items():
  sep=take(val,d)[...,None]-val
  sep=np.where(miss,sep,1000.)
  weak=sep.min(-1)
  post=take(val,d)-logsumexp(np.where(miss,val,-1.e5),-1)
  add(stem+'w',weak);add(stem+'l',post)
  for rel,mask in [('C',center),('O',opp),('R',orth)]:
   b=np.where(mask,sep,1000.).min(-1)
   add(stem+rel,np.where(b==1000.,10.,b))
  lag=past_local(val,g)
  add(stem+'d',take(val-lag,d)-((val-lag)*weight).sum(-1))
  if stem in ('p','e','o','dir'):
   add(stem+'ref',take(val,d)-np.sum(val*weight,-1))
   add(stem+'gap',np.log(1.+np.sqrt((((take(val,d)[...,None]-val-weak[...,None])**2)*weight).sum(-1))))
   add(stem+'lag',take(past_local(val,g,3),d)-np.sum(past_local(val,g,3)*weight,-1))
 for name,zz in [('e',z),('dir',direct)]:
  delta=np.take_along_axis(zz,d[None,...,None],axis=-1)[...,0][...,None]-zz
  sep=np.where(miss[None],delta,1.e4)
  top=sep.min(-1)
  add(name+'agree',(top>0).mean(0))
  add(name+'all',top.min(0));add(name+'mad',top.std(0))
  lo=sep.mean(0)-1.2*sep.std(0)
  likelihood=np.exp(-lo.clip(-10,40))
  add(name+'cert',-np.log(likelihood.sum(-1).clip(1.e-9)))
  add(name+'worst',lo.min(-1));add(name+'conflict',(lo<0).sum(-1))
 a=np.where(miss,f['ew'][...,None],1.e3)
 p1,p2=safeview(p),safeview(q)
 add('diff',take(p1-p2,d)-np.sum((p1-p2)*weight,-1))
 for k in [1,2,3]:
  add('gd'+str(k),g!=monolithic(g,k))
  add('hd'+str(k),h!=monolithic(h,k))
  add('rise'+str(k),monolithic(r,k)-r)
  add('pbshift'+str(k),np.log((1.-monolithic(pb,k)+.001)/(1.-pb+.001)))
  add('riskavg'+str(k),ewavg(r,.35*k/(1+.12*k))-r)
  add('conv'+str(k),f['pl']-monolithic(f['pl'],k))
 # Calibration geometry only; the complete time trajectory is personal training data.
 return f
def generation(s):
 scopes(s);start=time.time()
 x,z,v,p,q,h,r,r2,m=basefacts(s)
 direct=read_direct(s)
 with np.load(REF/f'cache/bank{s:02}.npz') as b:raw=b['ref']
 facts=proof(x,z,v,p,q,h,r,r2,m,direct,raw)
 assert all(np.isfinite(v).all() for v in facts.values())
 save(f'cache/facts{s:02}.npz',**facts)
 print('facts compiled',s,len(facts),round(time.time()-start,2),flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:generation(int(s))
