"""Denoising the direction templates on the innovation scale. Development study."""
from innovation import *
def fit_prior(model,what,lam):
    off=model['dt'];m=model['m'];n=off+m.size(-1)
    a,ng,c,k=m.shape
    H=np.eye(n)[:,off:]
    des=enc.components(n,H,what) if what in ['screen','steady','soft'] else impulse.dictionary(n,H,what)
    wt=t.eye(k,device=m.device).expand(a,-1,-1)
    return enc.smooth(m.reshape(a,40,5,c,k),des,wt,lam)
def denoise(y,subset=100.,scale=1.):
    # Low-rank shrinkage across 5xP channel-direction combinations and all flicker conditions.
    u=y.permute(0,2,3,1,4).flatten(1,2).flatten(-2)
    z=u@u.mT
    ev,U=t.linalg.eigh(z)
    weights=(1.-subset/(ev+subset*(1.+scale))).clamp(0.,1.)
    v=((U*weights[:,None])@U.mT)@u
    return v.reshape(y.size(0),y.size(2),y.size(3),y.size(1),y.size(-1)).permute(0,3,1,2,4)
def smooth_erp(x,alpha=1.):
    n=x.size(-1)
    H=gpu(np.c_[np.ones(n)/np.sqrt(n),dct(n,1.)])
    freq=t.arange(n,device=x.device)*125./n
    bw=1/(1+((freq/46.)**6))
    return x@((H*bw[None,:])@H.mT)*alpha
def protocols(m,raw,U):
    z=U[:,None,None]@m
    base=z.mean(2);delta=z-base[:,:,None]
    erp=delta.mean(1,keepdims=True)
    sig=delta-erp
    r=U[:,None,None]@raw;c=r.mean(2)
    h={'ref':(c,delta)}
    for k in [0.,.3,.6,.86,1.3]:
        h[f'erp{k}']=c,sig+k*erp
    for k in [.5,1.]:
        h[f'erp_f{k}']=c,sig+smooth_erp(erp,k)
    for k in [.08,.18,.35,.6,1.,1.32,-.16]:h[f'center{k}']=c+k*(base-c),delta
    for k in [.1,.25,.5]:h[f'resid{k}']=c,delta+k*(r-c[:,:,None]-delta)
    for k in [3.,5.,10.,20.,35.,70.]:
        h[f'denoise{k}']=c,denoise(delta,k,.25)
        h[f'noerp{k}']=c,denoise(sig,k,.25)+denoise(erp,3.,.20)
    return h
def maps(model,style):
    raw=model['m'].reshape(len(model['m']),40,5,66,-1)
    c=from_core(model)
    U=spatial_filter(model,c,12,frac=.95)
    a=U[:,None,None]@raw;base=a.mean(2)
    z=protocols(c,raw,U) if style==0 else {}
    if style==1:
        for h in ['screen','steady','soft','simple','response','trf','smooth','misphase']:
            for l in [.002,.008,.025,.075,.22,.75,1.8]:
                u=fit_prior(model,h,l)
                d=(U[:,None,None]@u)
                z[str(h)+'_'+str(l)]=base,d-d.mean(2,keepdims=True)
    return U,z
@t.inference_mode()
def probe(s,raw,old,p):
    rows=[];blocks=[1,2,4,6,8,11,14,17]
    for j,opt in enumerate([dict(kind='d1',reg=.0002,order=29),dict(kind='r1',reg=.0003,order=21)]):
        model=gen(raw,blocks,opt)
        for part in [0,1]:
            U,seq=maps(model,part)
            for ms in [20,40,80,120,180,260,380,500]:
                q=capture(model,raw,35+ms//4)
                h={k:likelihood(q,p[ms//20-1,blocks],U,*args) for k,args in seq.items()}
                update(rows,s,ms,blocks,old,h,j,(.24,.38,.5))
            del seq
    return rows
if __name__=='__main__':run_probes(probe,'prior')
