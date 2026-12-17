"""Use each training fold's calibration to predict background fluctuations from all sensors.
Encode the resulting innovations by estimating harmonic and evoked response contrasts.
"""
from var5 import *
from functools import lru_cache
def angles(n,off):
    return np.arange(off,n)/250.
def shifted(x,kind,limit=160):
    z=x[...,:limit]
    if kind=='d1':return z.diff(dim=-1)
    if kind=='s1':return 13.*t.tanh(z.diff(dim=-1)/13.)
    if kind=='r1':return sp.robust(z,1).diff(dim=-1)
    if kind=='med':
        a=z.diff(dim=-1)
        return a.clamp(-16.,16.)
    if kind=='d2':return z.diff(dim=-1).diff(dim=-1)
    if kind=='d3':return (z[...,3:]-z[...,:-3])/2
    raise KeyError(kind)
@lru_cache(maxsize=24)
def instances(order,sparse='none'):
    if sparse=='none':return list(range(order-1,-1,-1))
    if sparse=='half':return list(range(order-1,max(order-12,0),-1))+list(range(order-12,-1,-2))
    if sparse=='thin':return list(range(order-1,max(order-7,0),-1))+list(range(order-7,-1,-4))
    raise ValueError
def stacked(x,lags):
    length=x.shape[-1]-max(lags)
    return t.cat([x[...,i:i+length] for i in reversed(lags)],-2)
def stats_long(f,blocks):
    w=(1-t.eye(18,device=f.device)[blocks])/17
    mu=scatter(f,w)
    # Excluded block's contribution is exactly zero, including its future and all other trials.
    # Accumulate separate sums of outer products per block. Chunk to avoid copies of full [18,200,66*p,66*p].
    k=f.size(-2)
    SS=t.empty(18,k,k,device=f.device)
    for b in range(18):
        z=f[b].transpose(0,1).reshape(k,-1)
        SS[b]=z@z.mT
    s=scatter(SS,w)
    for j in range(len(mu)):
        z=mu[j].transpose(0,1).reshape(k,-1)
        s[j]-=z@z.mT
    s/=200*16/17*f.size(-1)
    return mu,s
def ar_op(s,reg,width=66):
    # Standardized residual x_now minus W @ x_past, where W is ridge-regularized on the training set.
    m,n=s.shape[:2];k=n-width
    a=s.double()
    eye=t.eye(width,device=s.device,dtype=a.dtype)
    V=ridge(.5*(a+a.mT),reg)
    w=t.cholesky_solve(-V[:,:k,k:],t.linalg.cholesky(V[:,:k,:k]))
    W=t.cat([w.mT,eye.expand(m,-1,-1)],2)
    R=W@a@W.mT
    Z=t.linalg.solve_triangular(t.linalg.cholesky(ridge((R+R.mT)*.5,.003)),eye,upper=False)
    return (Z@W).float()
def gen(x,blocks,opt):
    n=opt.get('duration',160)
    before=shifted(x,opt['kind'],n)
    times=instances(opt['order'],opt.get('sparse','none'))
    f=stacked(before,times)
    dt=n-f.shape[-1]
    mu,S=stats_long(f,blocks)
    W=ar_op(S,opt['reg'])
    R=W@S@W.mT
    m=W[:,None]@mu
    if opt['kind']!='r1':
        # Query is a finite, causal convolution. Slice it per look below.
        y=W[:,None]@f[blocks]
    else:y=None
    return dict(m=m,W=W,dt=dt,R=R,y=y,times=times,kind=opt['kind'],limit=n,blocks=blocks)
def capture(model,raw,n):
    if model['y'] is not None:return model['y'][...,:n-model['dt']]
    x=shifted(raw[model['blocks']],model['kind'],n)
    return model['W'][:,None]@stacked(x,model['times'])
def from_core(model,lam=.028,style='screen'):
    m=model['m'];a,g,c,k=m.shape
    H=design(k+model['dt'],model['dt'],style)
    wt=t.eye(k,device=m.device).expand(a,-1,-1)
    return enc.smooth(m.reshape(a,40,5,c,k),H,wt,lam)
def spatial_filter(model,estimate,rank,kind='direction',frac=.86):
    m=model['m'];v=(1-frac)*m+frac*estimate.flatten(1,2)
    return sp.snr_space(v,model['R'],.006,kind,rank)
def heads(model,m1,U,shrink=0.,center=.0,erp=1.,blend=.0):
    b,g,nd,c,k=m1.shape
    h=model['m'].reshape(b,40,5,c,k)
    base=h.mean(2)
    er=h-base[:,:,None]
    smooth=m1.mean(2)
    v=m1-smooth[:,:,None]
    v=v+(erp-1)*v.mean(1,keepdims=True)
    z=(1-blend)*v+blend*er
    delta=U[:,None,None]@z
    ct=U[:,None]@(base+(smooth-base)*center)
    if shrink:
        vf=delta.transpose(1,3).flatten(2)
        # Noise suppression along low-eigenvalue axes.
        L=vf.square().sum(-1)
        gamma=L/(L+shrink)
        delta*=gamma[:,None,None,:,None]
    return ct,delta
def likelihood(q,g,U,cent,d,drop=0,normalized=0):
    idx=t.arange(len(q),device=q.device)[:,None]
    k=q.size(-1)
    y=(U[:,None]@q)[...,drop:]
    x=cent[...,drop:k][idx,g]
    v=d[...,drop:k][idx,g]
    raw=((y-x)[:,:,None]*v).sum((-1,-2))
    bias=v.square().sum((-1,-2))
    if normalized:
        gain=((y-x)*x).sum((-1,-2))/(x.square().sum((-1,-2))+1./normalized)
        proj=(x[:,:,None]*v).sum((-1,-2))
        raw-=gain[:,:,None]*proj
    return raw-.5*bias
def confs():
    base=dict(kind='d1',reg=.0002,order=20)
    opts=[base]
    for key,seq in [('order',[5,10,14,17,23,26,29,32,35]),('kind',['d2','r1','s1','d3']),('reg',[.000003,.001,.004,.02,.09])]:
        for item in seq:opts.append(dict(base,**{key:item}))
    opts.extend([dict(kind='d1',order=i,reg=.0002,sparse=sp) for sp in ['half','thin'] for i in [21,29,35]])
    return opts
@t.inference_mode()
def probe(s,raw,old,p):
    rows=[];blocks=[0,2,5,8,11,13,15,17]
    for j,opt in enumerate(confs()):
        model=gen(raw,blocks,opt)
        c=from_core(model)
        seq={}
        for frac in [0.,.95]:
            U=spatial_filter(model,c,24,frac=frac)
            for rank in [5,8,12,18,24]:
                w=U[:,-rank:]
                ct,d=heads(model,c,w)
                seq[f'r{rank}_f{frac}']=[w,ct,d]
        for ms in [20,40,80,120,180,260,380,500]:
            q=capture(model,raw,35+ms//4)
            h={k:likelihood(q,p[ms//20-1,blocks],*args) for k,args in seq.items()}
            update(rows,s,ms,blocks,old,h,j,(.22,.37,.52))
        del model,seq
    return rows
if __name__=='__main__':run_probes(probe,'innov')
