"""Learn time-delayed spatial response operators on the full calibration epoch, then discriminate short prefixes."""
from bench import *
# Input to the temporal convolution has zero DC. Calibration and query are treated separately.
def lag_input(x,kind,lags):
    if kind=='d1':z=x.diff(dim=-1)
    elif kind=='d3':z=(x[...,3:]-x[...,:-3])/2
    elif kind=='r1':z=sp.robust(x,1).diff(dim=-1)
    elif kind=='s1':
        u=x.diff(dim=-1)
        z=12.*t.tanh(u/12.)
    else:raise KeyError(kind)
    lim=z.size(-1)-max(lags)
    return t.cat([z[...,h:h+lim] for h in lags],-2)
def subspace(x,blocks,reg,rank,how):
    w=(1-t.eye(18,device=x.device)[blocks])/17
    m=scatter(x,w)
    S=(scatter((x@x.mT).sum(1),w)-(m@m.mT).sum(1))/(200*16/17*x.size(-1))
    if how.startswith('ar'):
        c=S.size(-1);eye=t.eye(c,device=x.device,dtype=t.float64)
        E=t.linalg.solve_triangular(t.linalg.cholesky(ridge((S.double()+S.mT.double())*.5,reg)),eye,upper=False)[:,-66:].float()
        W=sp.snr_space(E[:,None]@m,E@S@E.mT,.008,how[2:],rank)@E
    else:W=sp.snr_space(m,S,reg,how,rank)
    return m,W
def longfit(x,blocks,method,reg,rank,how,lags,n=160):
    data=lag_input(x[...,:n],method,lags)
    mu,W=subspace(data,blocks,reg,rank,how)
    v,m=sp.projection(data,mu,W)
    idx=t.arange(len(blocks),device=x.device)
    tr=trids(blocks,x.device)
    r=v[idx[:,None],tr]-m[:,None]
    S=r.transpose(1,3).reshape(len(blocks),rank,-1)
    S=S@S.mT/S.size(-1)
    U=t.linalg.cholesky(t.linalg.inv(ridge(S,.008))).mT
    r=U[:,None,None]@r;m=U[:,None]@m
    return r,m,U@W,n-m.size(-1)
def query(raw,blocks,method,lags,n,W):
    return W[:,None]@lag_input(raw[blocks,...,:n],method,lags)
def timewhite(r,floor):
    b,k=r.size(0),r.size(-1)
    u=r.reshape(b,-1,k)
    C=u.mT@u/u.shape[1]
    v,W=t.linalg.eigh(C)
    mi=floor*v.mean(-1,keepdims=True)
    retain=v>.4*mi
    return W*(retain/t.maximum(v,mi).sqrt())[:,None],retain.sum(-1)
def whitecov(r,T):
    b=r.size(0)
    z=(r@T[:,None,None]).reshape(b,3400,-1)
    return z.mT@z/3200
def design(n,delay,style='screen'):
    return enc.components(n,np.eye(n)[:,delay:],style)
def smoothed(m,r,offset,floor=.06):
    a,g,rank,k=m.shape
    T,dim=timewhite(r,floor)
    inv=T.mT/T.square().sum(-2).clamp_min(.00001)[:,:,None]
    y=m.reshape(a,40,5,rank,k)
    dc=y.mean(2,keepdims=True)
    d=y-dc
    H=design(offset+k,offset)
    z=d@T[:,None,None]
    return dc,d,enc.smooth(z,H,T,.028)@inv[:,None,None]
def measure(r,m,q,p,off,dlong,floor=.05,full=False):
    a,g,rank,k=m.shape
    T,dim=timewhite(r,floor)
    V=whitecov(r,T)
    y=(m@T[:,None]).reshape(a,40,5,rank,k)
    center=y.mean(2);delta=y-center[:,:,None]
    obs=q@T[:,None]-center[t.arange(a,device=p.device)[:,None],p]
    short=enc.smooth(delta,design(k+off,off),T,.028)
    long=dlong[...,:k]@T[:,None,None]
    out={}
    models={'long':.12*delta+.88*long,'short':.12*delta+.88*short}
    if full:models.update(raw=delta,pure=long,half=.4*delta+.6*long)
    for a0 in ([.18,.85,3.] if full else [.85]):
        P=impulse.precision(V,dim,rank,a0)
        for tag,d in models.items():
            out[tag+'_'+str(a0)]=enc.read(d,obs,p,P)[0]
    return out
def configs():
    lag1=(0,);lag4=(0,1,2,4);lag7=(0,1,2,3,4,5,6)
    lag9=(0,1,2,3,4,6,8,10,13)
    return [('d1',.0007,10,'joint',lag4),
            ('d1',.0007,10,'direction',lag4),('d1',.0007,15,'direction',lag1),
            ('d1',.0007,10,'joint',lag7),('d1',.003,9,'joint',lag9),
            ('d1',.0002,9,'arjoint',lag4),('d1',.004,13,'arjoint',lag9),
            ('d1',.0002,11,'ardirection',lag7),
            ('d3',.0007,10,'joint',lag4),('s1',.0007,10,'joint',lag4),('r1',.0007,10,'joint',lag4),
            ('d1',.00008,14,'joint',lag7),('d1',.01,10,'joint',lag4),
            ('d1',.0007,5,'joint',lag4),('d1',.0007,20,'joint',lag4)]
@t.inference_mode()
def probe(s,raw,old,p):
    rows=[]
    blocks=[0,3,6,9,13,16]
    for j,cfg in enumerate(configs()):
        r,m,W,off=longfit(raw,blocks,*cfg)
        _,_,dl=smoothed(m,r,off)
        for ms in [40,80,120,180,260,380]:
            n=35+ms//4
            q=query(raw,blocks,cfg[0],cfg[4],n,W)
            bank=measure(r[...,:n-off],m[...,:n-off],q,p[ms//20-1,blocks],off,dl,full=True)
            update(rows,s,ms,blocks,old,bank,j,(.1,.25,.45))
        del r,m,W,dl
    return rows
if __name__=='__main__':run_probes(probe,'long')
