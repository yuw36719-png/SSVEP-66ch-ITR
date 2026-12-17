"""Sequential Bayes-risk approximations. Assumptions are scored as hypotheses, not empirical guarantees."""
from core import *
import fusion as fu,decide as dec
from numpy.polynomial.hermite import hermgauss
from functools import lru_cache
from scipy.ndimage import map_coordinates
@lru_cache(maxsize=6)
def policy_table(cost):
    # Binary Gaussian drift +/-D^2/2 per step with var=D^2. Symmetric stopping or sampling cost.
    # Integrate future Bayes risk by Gauss-Hermite quadrature. Interpolate only the past-dependent odds and training SNR.
    x,w=hermgauss(31);w=w/np.sqrt(np.pi)
    z=np.linspace(0,11,221)
    a=expit(-z)
    result=[]
    for v in np.geomspace(.04,10.,54):
        delta=x[:,None]*np.sqrt(2*v)
        up=np.abs(z+.5*v+delta);down=np.abs(z-.5*v+delta)
        V=a.copy();gains=[np.zeros_like(a)]
        for j in range(1,25):
            fut=(1-a)*(w@np.interp(up,z,V))+a*(w@np.interp(down,z,V))
            gains.append(np.maximum(a-fut,0.))
            V=np.minimum(a,cost+fut)
        result.append(gains)
    return np.asarray(result,dtype='f')
def option(d,p,pb,speed,scale,cost):
    best=take(p,d)[...,None]
    prob=p/np.maximum(p+best,1e-9)
    a=np.log(np.clip(speed*scale/.04,1,250))*53/np.log(250)
    b=np.broadcast_to(24.-np.arange(len(d))[:,None,None],a.shape)
    odds=np.log(best.clip(1.e-8)/p.clip(1.e-8))
    vals=map_coordinates(policy_table(cost),np.stack([a,b,20*np.abs(odds)],0),order=1,mode='nearest')
    vals=(vals+np.maximum(0.,2*prob-1))*(p+best)
    vals=np.where(d[...,None]==np.arange(5),0,vals)
    return pb*vals.sum(2)
def moments(b,d):
    dist=b['dist']
    i=np.arange(len(d))[:,None]
    block=np.arange(d.shape[1])//200
    pg=b['patch']
    def get(j):return dist[np.clip(j,0,24),block,pg,d]
    early=get(i*0+1)
    late=get(i*0+20)
    current=get(i)
    slope=(late-early)/19
    local=(get(i+4)-get(i-3))/np.maximum(1,np.minimum(i+4,24)-np.maximum(i-3,0))[...,None]
    ahead=(get(i+6)-current)/np.minimum(6,np.maximum(1,24-i))[...,None]
    # Within-subject between-pair variation and across-subject level are separable.
    avg=(dist[20]-dist[1]).mean((1,2,3))[block][None,:,None]/(19*.8)
    return slope,local,ahead,avg
def rates(b,d,name):
    g,l,a,av=moments(b,d)
    r={'standard':.5*g+.5*l,
       'future':.25*g+.35*l+.4*a,'fixed':np.ones_like(g)*2,
       'pooled':.5*av+.25*(g+l),'global':g,'relative':(g+l)/av.clip(.1),
       'contrast':(g+l)*.5-.35,'local':l}[name]
    return r.clip(.05,12)
def value(b,d,p,pb,cfg):
    plain=1-pb
    k=cfg['quality']
    slope=rates(b,d,cfg['rate'])
    if k.startswith('dp'):
        cost=float(k.split('_')[1])
        val=option(d,p,pb,slope,cfg['duration'],cost)
        ref=cost*1.6
    elif k=='max':
        vals=[]
        for n in [1,2,4,7]:
            q=dec.gainprob(d,p,pb,slope,n*cfg['duration'])
            vals.append(q/n)
        val=np.max(vals,axis=0)
        ref=.032
    elif k=='now':
        val=pb*(1-take(p,d));ref=.105
    else:
        val=dec.gainprob(d,p,pb,slope,cfg['duration'])
        ref=.075
    raw=np.log((val+cfg.get('cross',.95)*plain+.002)/ref)
    return raw
def support(b,d,p,pb,rule):
    pc,x,c,u,o=dec.errortypes(d,p,pb)
    severity={'uniform':x+c+u+o,'axis':1.3*x+.72*c+1.18*u+1.32*o,
              'center':x+1.3*c+.88*u+.84*o,'patch':1.8*x+c+u+o}
    return severity[rule]
def rule(b,d,p,pb,v,cfg):
    cost=support(b,d,p,pb,cfg.get('severity','uniform'))
    e=b['pr'][:,:,0];q=b['q']
    tau=MS[:len(d),None]/250.-1.
    z=cfg.get('expert',.65)
    # risk/q is from the previous nested per-person calibration. Increased need for personal evidence delays stopping.
    a=np.log((b['risk']+.001)/q)+z*np.log((cost+.002)/(e+.002))
    weight=cfg['weight']
    val=(1-weight)*a+weight*v-cfg.get('time',.09)*tau+cfg.get('personal',0)*np.log(.08/q)
    return val
DEFAULT='recurrent+recurrent_small+compact'
def predict(s,cfg,b=None,u=None):
    if b is None:b=dec.base(s)
    if u is None:u=fu.selected(s,cfg['mode'])
    d,p,pb=dec.blend(b,u,**{k:cfg[k] for k in ['old','stat','response','temp','cb'] if k in cfg})
    v=value(b,d,p,pb,cfg)
    risk=rule(b,d,p,pb,v,cfg)
    h=5*b['patch']+d
    return h,take(p,d)*pb,risk,first(risk,cfg['threshold']),d,p,pb,v
def settings():
    # One-factor comparisons before more constrained policy development.
    which=[('gain',i,'standard') for i in [1.,2.,3.,4.5,7.]]
    which.extend([('gain',3.,r) for r in ['future','fixed','pooled','global','relative','contrast','local']])
    which.extend([('now',1.,'standard'),('max',1.,'standard'),('max',2.,'standard')])
    which.extend([('dp_'+str(k),q,'standard') for k in [.011,.018,.028] for q in [.5,1.,1.8]])
    return which
def sweep(s):
    b=dec.base(s);u=fu.selected(s,DEFAULT)
    d,p,pb=dec.blend(b,u,.25,.15,.25)
    h=5*b['patch']+d
    ref,t0,_=prev(s)[0];r0,a0,m0=score(ref,t0)
    label=100*((h[t0,A]==Y).mean()-a0)
    rows=[]
    for k,l,name in settings():
        cf=dict(quality=k,duration=l,rate=name)
        cost=value(b,d,p,pb,cf)
        for w in [.32,.5,.68,.88]:
            for sev in ['axis','uniform']:
                f=dict(cf,weight=w,severity=sev)
                y=rule(b,d,p,pb,cost,f)
                for th in np.arange(-.85,.501,.05).round(2):
                    at=first(y,th);pred=h[at,A]
                    i,a,m=score(pred,at)
                    rows.append([s,k,l,name,w,sev,th,i,a,m,i-r0,100*(a-a0),m-m0,label])
    return pd.DataFrame(rows,columns='sid quality duration rate weight severity threshold itr acc ms di da dt labels'.split())
def run():
    a=pd.concat([sweep(s) for s in range(1,6)])
    d=dec.rollup(a,list(a.columns)[1:7])
    a.to_csv(ROOT/'dev/options.csv.gz',index=False)
    d.to_csv(ROOT/'dev/options_mean.csv',index=False)
    for qq in ['da>=.85','da>=1 and da_min>=-.2','da>=.4']:
        z=d.query(qq)
        print(qq,z.drop_duplicates('quality').head(8).round(4).to_string(index=False))
if __name__=='__main__':run()
