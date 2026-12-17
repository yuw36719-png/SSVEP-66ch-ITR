from baseline import *
import transfer_grid6 as m,time,sys
from scipy.special import softmax
def eval2(x,dv=None,gamma=1):
 v=x['v'];p=x['p'];pb=x['pb']
 if dv is not None:
  v=v+dv
  if gamma:p=softmax(np.log(np.maximum(p,1.e-35))+dv*gamma,axis=-1)
 d=v.argmax(-1)
 best=(1.-pb)*x['share']
 h=np.where(best>m.BASE.other*m.take(softmax(v,axis=-1),d)*pb,x['rival'],x['g']*5+d)
 cf=m.BASE.cfg.cfg
 assert cf.prob==0 and m.BASE.timely==0
 config=dict(m.DEFAULT,quality='dp_'+str(cf.fee),duration=cf.pace,weight=cf.val,severity=cf.severity,time=cf.time)
 w=m.option.value(x,d,p,pb,config)
 raw=m.option.rule(x,d,p,pb,w,config)
 raw+=cf.balance*x['fac']
 return h,raw
def path(s):return R/f'cache/full{s:02d}.npz'
def check(s,x):
 h0,r0,pc=basegrid(s);h1,r1=eval2(x)
 err=np.max(abs(r0-r1))
 print('reference',s,'flips',(h1!=h0).sum(),'risk error',err,flush=True)
 assert np.array_equal(h0,h1) and err<1e-9 and np.array_equal(first(r1,.70),first(r0,.70))
def read(s):
 with np.load(path(s)) as f: return dict(f)
def extract(s):
 if path(s).exists():return
 start=time.time()
 row=m.wholedata(s,links=False)
 z=np.load(m.lopo5.templatepath(s))
 w=.66*z[0]+.34*z[1];template=w[...,0]+.27*w[...,1]
 key=m.BASE.cfg.cfg.head
 head=np.mean([np.load(m.lopo5.temp(t,s)).mean(0) for t in key.split('+')],0)
 row=dict(row,last={},trans={m.BASE.cfg.template:template},heads={key:head})
 h,c,r,_,d,p,pb,v=m.full_posterior(row,m.BASE)
 cf=m.BASE.cfg.cfg; b=row['b'];dist=(1.-cf.geom)*b['dist']+cf.geom*row['dist'][cf.speed]
 x=dict(g=row['o']['p'],v=v,p=p,pb=pb,share=row['field']['share'],rival=row['field']['rival'],dist=dist,patch=b['patch'],risk=b['risk'],pr=b['pr'][...,:1],q=b['q'],fac=row['fac'])
 if s==1:print({k:[np.shape(val),str(np.asarray(val).dtype)] for k,val in x.items()})
 assert np.isfinite(v).all() and np.isfinite(p).all() and np.isfinite(pb).all()
 save(path(s),**x)
 print('saved',s,round(time.time()-start,1),flush=True)
if __name__=='__main__':
 for i in sys.argv[1:]:extract(int(i))
