"""Window-local contrasts using a lagged response subspace and low-dimensional noise covariance."""
from core import *
from encoding import components,stats,read,smooth
import itertools
def transform(n,key):
    # Each column is computed from exactly n available samples.
    j=np.arange(1,n)
    f=125*j/n
    H=dct(n,1.)
    if key=='sos':
        filt=op.temporal(n-35,0).astype(float)
        return gpu(filt)
    if key=='high':gain=np.minimum(f/12,1)**2*np.exp(-.5*(f/70)**4)
    elif key=='diff':gain=np.minimum((f/36)**.91,1.8)*np.exp(-.5*(f/78)**6)
    elif key=='onset':gain=np.minimum((f/28)**.66,1.5)*np.exp(-.5*(f/56)**4)
    elif key=='wide':gain=np.minimum((f/28)**.53,2)
    elif key=='low':gain=np.minimum((f/10)**.77,1.5)*np.exp(-.5*(f/32)**4)
    else:raise ValueError(key)
    return gpu((H*gain[None,:])@H.T)
def robust(x,mode):
    a=x-x[...,:1]
    if not mode:return a
    # Bounded deviations from the channel-mean trajectory in a single query.
    centered=a-a.mean(-1,keepdims=True)
    common=centered.mean(-2,keepdims=True)
    v=centered-common
    energy=v.square().mean(-1,keepdims=True).sqrt().clamp_min(.01)
    pooled=energy.median(-2,keepdims=True).values
    m=3.2 if mode==1 else 2.2
    v=v*((pooled*m+2)/energy).clamp_max(1.)
    u=common*(15./common.square().mean(-1,keepdims=True).sqrt().clamp_min(1.)).clamp_max(1.)
    return v+u
def delayed(q,lags):
    frames=[q]
    for i in lags[1:]:
        pad=t.zeros_like(q[...,:i])
        frames.append(t.cat([q[...,i:],pad],-1))
    return t.cat(frames,-2)
def snr_space(mu,S,reg,kind,rank):
    b,n,c,k=mu.shape
    g=mu.reshape(b,40,5,c,k)
    base=g.mean(2,keepdims=True)
    # Low-rank spatial statistics, primarily contrast the five directions.
    dr=(g-base).flatten(1,2)
    if kind=='all':dr=mu-mu.mean(1,keepdims=True)
    ct=(base-base.mean(1,keepdims=True)).squeeze(2)
    sb=(dr@dr.mT).sum(1)
    if kind=='joint':sb+=.35*(ct@ct.mT).sum(1)
    S=(S.double()+S.mT.double())*.5
    # Triangular whitening avoids squaring the condition number in single precision.
    L=t.linalg.solve_triangular(t.linalg.cholesky(ridge(S,reg)),t.eye(c,device=S.device,dtype=t.float64),upper=False).mT
    core=L.mT@sb.double()@L
    # double precision only for decomposition of small matrices
    w=(t.linalg.eigh(core)[1][:,:,-rank:].mT@L.mT).float()
    return w
def projection(x,mu,W):
    b,n,c,k=mu.shape;rank=W.shape[1]
    values=(W.reshape(-1,c)@x.permute(2,0,1,3).reshape(c,-1)).reshape(b,rank,18,n,k).permute(0,2,3,1,4)
    tmpl=W[:,None]@mu
    return values,tmpl
def prep(view,mu,tr,te,keep=.064):
    m,n,rank,k=mu.shape;idx=t.arange(m,device=mu.device)[:,None]
    res=view[idx,tr]-mu[:,None]
    rc=res.permute(0,3,1,2,4).reshape(m,rank,-1)
    sp=rc@rc.mT/rc.size(-1)
    S=t.linalg.cholesky(t.linalg.inv(ridge(sp,.018)))
    res=S.mT[:,None,None]@res
    rt=res.reshape(m,-1,k)
    cov=rt.mT@rt/rt.size(1)
    ev,P=t.linalg.eigh(cov)
    floor=ev.mean(1,keepdims=True)*keep
    # Zero padded discarded modes avoid shape dependence on queries.
    nfeat=(ev>.4*floor).sum(1)
    T=P/t.maximum(ev,floor)[:,None].sqrt()
    T*=((ev>.4*floor)[:,None]).float()
    r=res@T[:,None,None]
    v=(S.mT[:,None]@mu)@T[:,None]
    q=(S.mT[:,None]@view[t.arange(m,device=mu.device),te])@T[:,None]
    return r,v,q,T,nfeat
def smooth_traces(mu,design,wt,lam):
    return smooth(mu,design,wt,lam)
def evaluate(view,mu,tr,te,g,design,keep=.06,reg=.65,detail=False):
    r,v,q,T,nfeat=prep(view,mu,tr,te,keep)
    m,n,rank,k=v.shape
    x=r.reshape(m,17*n,-1)
    V=x.mT@x/(n*16)
    scale=V.diagonal(dim1=1,dim2=2).sum(1)/(nfeat*rank)
    P=t.cholesky_inverse(t.linalg.cholesky(V+(reg*scale)[:,None,None]*t.eye(rank*k,device=mu.device)))*(1+reg)
    means=v.reshape(m,40,5,rank,k)
    cent=means.mean(2)
    delta=means-cent[:,:,None]
    a=t.arange(m,device=v.device)[:,None]
    obs=q-cent[a,g]
    scr=smooth_traces(delta,design,T,.035)
    templates=[delta,scr,.19*delta+.81*scr]
    res=[]
    for i,u in enumerate(templates):
        res.extend(read(u,obs,g,P,grade=detail and i!=0,common=cent))
    if detail:
        raw=(obs.flatten(2)@P)*obs.flatten(2)
        res.append((raw.sum(-1)/(rank*nfeat)[:,None])[:,:,None].expand(-1,-1,5))
        res.extend(read(delta.mean(1,keepdims=True).expand_as(delta),obs,g,P))
    return t.stack(res,-1)
def project(X,g,ms,sets,blocks):
    n=35+ms//4
    tr=t.as_tensor(np.array([np.delete(np.arange(18),b) for b in blocks]),device=X.device)
    te=t.as_tensor(blocks,device=X.device)
    w=(1-t.eye(18,device=X.device)[te])/17
    for (band,clipping,lag,reg,kind,rank,noise,retain,detail) in sets:
        filt=transform(n,band)
        z=robust(X[...,:n],clipping)@filt
        lags={1:[0],2:[0,2],3:[0,1,3],4:[0,1,2,4],5:[0,1,2,3,4]}[lag]
        x=delayed(z,lags)
        design=components(n,filt.cpu().numpy(),'screen')
        mu,S,V=stats(x,w)
        W=snr_space(mu,S,reg,kind,rank)
        view,tm=projection(x,mu,W)
        vals=evaluate(view,tm,tr,te,g[te],design,retain,noise,detail)
        yield vals
def options():
    # Survey rank, temporal filter, lag and regularization changes on development data only.
    seed=['diff',1,3,.0006,'joint',10,.62,.05,False]
    options=[seed]
    for k,ls in [(0,['high','sos','onset','wide','low']),(1,[0,2]),(2,[1,2,5]),(3,[.00003,.004,.025]),(4,['all','direction']),(5,[5,7,16]),(6,[.1,2.,10.]),(7,[.012,.16])]:
        for key in ls:
            a=seed.copy();a[k]=key;options.append(a)
    return options
@t.inference_mode()
def probe(s):
    assert s<=5
    src=gpu(eeg(s));p,z=old_data(s,['patch','z'])
    P=t.as_tensor(p.astype('int64'),device='cuda').reshape(25,18,200)
    old=np.load(prior_dir(s)/f'wide_{s}.npy').mean(0)
    start=time.time()
    steps=[60,140,260,380]
    experiments=options()
    blocks=[0,5,10,15,17]
    rows=[]
    for ms in steps:
        i=ms//20-1
        ii=(np.array(blocks)[:,None]*200+np.arange(200)).ravel()
        patch=p[i,ii].astype(int)
        q=old[i,ii,:5]+z[i,ii]/3
        ok=Y[ii]//5==patch
        true=Y[ii]%5
        def acc(h):return (ok&(h.argmax(-1)==true)).mean()
        for j,scores in enumerate(project(src,P[i],ms,experiments,blocks)):
            a=scores.flatten(0,1).cpu().numpy()
            for k in range(3):
                b=a[:,:,k]
                norm=b.std(-1,keepdims=True).clip(.1)
                v=q.std(-1,keepdims=True)
                row=dict(sid=s,ms=ms,id=j,config=str(experiments[j][:-1]),out=k,old=acc(q),
                     alone=acc(b),mix=acc(q+.35*b),ratio=acc(q+.55*b*v/norm),
                     nll=(-log_softmax(q+.35*b,axis=-1)[np.arange(len(true)),true][ok]).mean())
                rows.append(row)
        print(s,ms,'elapsed',round(time.time()-start,1),flush=True)
        pd.DataFrame(rows).to_csv(ROOT/f'dev/probe{s}.csv',index=False)
if __name__=='__main__':
    for s in map(int,sys.argv[1:]):probe(s)
