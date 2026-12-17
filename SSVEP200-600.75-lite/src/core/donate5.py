"""Fit stimulus-time kernels from other people's responses. Conditional direction model on the innovation scale."""
from screen5 import *
import personal5 as personal
def all18(raw,opt):
    f,SS,times,dt=personal.prepare_sums(raw,opt)
    m=f.mean(0,keepdim=True)
    v=m[0].transpose(0,1).reshape(f.size(-2),-1)
    S=(SS.sum(0,keepdim=True)-18*v@v.mT)/(200*17*f.size(-1))
    W=ar_op(S,opt['reg'])
    return dict(m=W[:,None]@m,W=W,dt=dt,R=W@S@W.mT,times=times,kind=opt['kind'],limit=160)
def donorpath(s):return C/f'cache/donor{s:02}.npz'
@t.inference_mode()
def save_donor(s):
    assert 1<=s<=5
    if donorpath(s).exists():return
    opt=ARSET[0]
    raw=gpu(eeg(s))
    model=all18(raw,opt)
    U,c,d,alt,rr,extra,base=train_components(model,opt)
    save_npz(donorpath(s),raw=rr[0].cpu().numpy(),center=base[0].cpu().numpy(),smooth=d[0].cpu().numpy())
def others(s,kind,rank):
    pool=[]
    for donor in range(1,6):
        if donor in (s if isinstance(s,tuple) else (s,)):continue
        with np.load(donorpath(donor)) as f:
            y=gpu(f[kind])
            if y.ndim==3:y=y[:,None]
            x=y[:,:,-rank:]
            pool.append(x)
    return t.cat(pool,2).transpose(2,3).contiguous()
def addlags(x,lags):
    parts=[]
    for i in lags:
        z=t.roll(x,i,2)
        if i>0:z[:,:,:i]=0
        if i<0:z[:,:,i:]=0
        parts.append(z)
    return t.cat(parts,-1)
def kernels(s,mode,rank=5,lag=0):
    if mode=='fixed':x=others(s,'smooth',rank)
    elif mode=='raw':x=others(s,'raw',rank)
    else:
        z=others(s,'smooth',rank)
        c=others(s,'center',rank)
        c=c-c.mean(0,keepdims=True)
        if mode=='center':x=c
        if mode=='global':x=z.permute(0,2,1,3).flatten(-2)[:,None]
        if mode=='entire':
            x=t.cat([z.permute(0,2,1,3).flatten(-2)[:,None],c],-1)
        if mode=='average':
            x=t.cat([z,c.expand(-1,5,-1,-1)],-1)
    return addlags(x,range(-lag,lag+1,2)) if lag else x
def project(x,mu,lam,mode):
    a=x.size(1)
    data=mu.transpose(3,4)
    g,n,k,r=x.shape;b=data.size(0)
    if n==1:
        X=x.flatten(0,2)
        Y=data.transpose(2,3).reshape(b,g*k,-1)
    elif mode=='pool':
        X=x.flatten(0,2);Y=data.reshape(b,g*n*k,-1)
    elif mode=='split':
        X=x.transpose(0,1).flatten(1,2);Y=data.transpose(1,2).flatten(2,3)
    gram=X.mT@X
    coeff=t.cholesky_solve(X.mT@Y,t.linalg.cholesky(ridge(gram,lam)))
    val=X@coeff
    if n==1:return val.reshape(b,g,k,5,-1).permute(0,1,3,4,2)
    if mode=='pool':return val.reshape_as(data).transpose(3,4)
    if mode=='split':return val.reshape(b,n,g,k,-1).permute(0,2,1,4,3)
def choices(s,fit):
    model,U,ct,d,alt,rr,extra,base,r=fit
    result={}
    off=model['dt'];k=d.size(-1)
    H=regressor(160,off,'many')
    centered=d-d.mean(1,keepdim=True)
    for kind in ['fixed','raw','center','global','entire','average']:
        for lag in [0,2]:
            x=kernels(s,kind,5,lag)
            for mode in (['pool','split'] if x.size(1)==5 else ['pool']):
                for lam in [.12,.65]:
                    label=f'{kind}_{lag}_{mode}_{lam}'
                    z=project(x,rr,lam,mode);z=z-z.mean(2,keepdim=True)
                    result['direct_'+label]=z-d
                    dz=project(x,rr-d,lam,mode)
                    result['augment_'+label]=dz-dz.mean(2,keepdim=True)
                    if lag==2:
                        res=regression(H,z,.007)
                        _,z1=axes_decomposition(res,order='damped',strength=.61)
                        result['smooth_'+label]=z1-d
                        result['new_'+label]=z-z1
    return result
def screen(s,x,old,p):
    for i in range(1,6):save_donor(i)
    rows=[];blocks=[0,2,4,6,9,12,15,17]
    fit=fullfit(x,blocks,0)
    model,U,ct,d,alt,rr,extra,base,r=fit
    table=choices(s,fit)
    for ms in [40,60,80,100,140,180,220,260,320,420]:
        a,k,ix,g,v,obs,r0,lda=prep(fit,x,ms,p[ms//20-1])
        out={}
        for name,z in table.items():
            proj=z[...,:k][ix,g]
            val=(proj*obs).sum((-1,-2))
            out[name]=ctr(val)
        compare(rows,s,ms,blocks,old,out,0,(-.15,.04,.10,.22,.4))
    return rows
if __name__=='__main__':run(screen,'donor')
