"""Calibration-only autoregressive whitening. All filters are learned on training blocks before queries."""
from long5 import *
t.backends.cuda.matmul.allow_tf32=False
def choices():
    base=dict(kind='d1',order=7,where='forward',reg=.0002,rank=12,mode='direction',fit='raw',duration=160)
    opts=[base]
    for key,values in dict(kind=['r1','s1','d3'],order=[2,4,10,14,20],where=['reverse','middle','simple','two'],
             reg=[.000003,.00003,.001,.007,.06],rank=[5,8,17,24],mode=['joint','all'],fit=['sm','early'],duration=[90,125,178]).items():
        for v in values:opts.append({**base,key:v})
    return opts
def frames(opt):
    lags=np.arange(opt['order'])
    direction=opt['where']
    if direction=='reverse':lags=lags[::-1]
    elif direction=='middle':
        k=len(lags)//2;lags=np.r_[np.delete(lags,k),k]
    return tuple(lags)
def proj(mu,S,opt):
    how=opt['mode'];n=opt['order']*66;reg=opt['reg']
    if opt['where']=='simple':return sp.snr_space(mu,S,reg,how,opt['rank'])
    eye=t.eye(n,device=S.device,dtype=t.float64)
    U=t.linalg.solve_triangular(t.linalg.cholesky(ridge((S.double()+S.mT.double())*.5,reg)),eye,upper=False)
    U=U[:,-(132 if opt['where']=='two' else 66):].float()
    m=U[:,None]@mu
    if opt['fit']=='sm':
        a,p,c,k=m.shape
        delay=opt['duration']-k
        H=design(k+delay,delay)
        T=t.eye(k,device=m.device).expand(a,-1,-1)
        m=.88*enc.smooth(m.reshape(a,40,5,c,k),H,T,.012).reshape_as(m)+.12*m
    elif opt['fit']=='early':m=m[..., :80]
    return sp.snr_space(m,U@S@U.mT,.006,how,opt['rank'])@U
def fit(raw,blocks,opt):
    n=opt['duration'];lags=frames(opt);rank=opt['rank'];kind=opt['kind']
    y=lag_input(raw[...,:n],kind,lags)
    w=(1-t.eye(18,device=y.device)[blocks])/17
    mu=scatter(y,w)
    S=(scatter((y@y.mT).sum(1),w)-(mu@mu.mT).sum(1))/(200*16/17*y.size(-1))
    W=proj(mu,S,opt)
    if n<160:
        y=lag_input(raw[...,:160],kind,lags);mu=scatter(y,w)
    view,m=sp.projection(y,mu,W)
    idx=t.arange(len(blocks),device=y.device)
    r=view[idx[:,None],trids(blocks,y.device)]-m[:,None]
    S=r.transpose(1,3).reshape(len(blocks),rank,-1)
    S=S@S.mT/S.size(-1)
    U=t.linalg.cholesky(t.linalg.inv(ridge(S,.006))).mT
    return U[:,None,None]@r,U[:,None]@m,U@W,max(n,160)-m.size(-1)
def sm(m,r,off,lam=.028,mode='screen',floor=.045):
    T,dim=timewhite(r,floor)
    inv=T.mT/T.square().sum(-2).clamp_min(.00001)[:,:,None]
    y=m.reshape(len(m),40,5,*m.shape[-2:])
    H=design(off+m.size(-1),off,mode)
    return enc.smooth(y@T[:,None,None],H,T,lam)@inv[:,None,None]
def readv(r,m,q,p,off,mt,floor=.045,regs=(2.,)):
    k=q.size(-1);a=len(r);rank=r.size(-2)
    T,dim=timewhite(r[...,:k],floor);V=whitecov(r[...,:k],T)
    y=m[...,:k].reshape(a,40,5,rank,k)
    center=y.mean(2);sm=mt[...,:k];cs=sm.mean(2)
    smooth=(sm-cs[:,:,None])@T[:,None,None]
    raw=(y-center[:,:,None])@T[:,None,None]
    idx=t.arange(a,device=p.device)[:,None]
    z=(q-center[idx,p])@T[:,None]
    zc=(q-cs[idx,p])@T[:,None]
    h={}
    for reg in regs:
        P=impulse.precision(V,dim,rank,reg)
        for name,d,obs in [('pure',smooth,z),('both',smooth,zc),('long',.84*smooth+.16*raw,z)]:
            h[name+str(reg)]=enc.read(d,obs,p,P)[0]
    return h
@t.inference_mode()
def probe(s,raw,old,p):
    rows=[];blocks=[1,4,7,10,12,14,17]
    for j,opt in enumerate(choices()):
        r,m,W,off=fit(raw,blocks,opt)
        mt=sm(m,r,off)
        for ms in [40,80,120,180,260,380]:
            q=query(raw,blocks,opt['kind'],frames(opt),35+ms//4,W)
            h=readv(r,m,q,p[ms//20-1,blocks],off,mt,regs=(.38,2.,9.))
            update(rows,s,ms,blocks,old,h,j,(.15,.27,.4))
        del r,m,W,mt
    return rows
if __name__=='__main__':run_probes(probe,'var')
