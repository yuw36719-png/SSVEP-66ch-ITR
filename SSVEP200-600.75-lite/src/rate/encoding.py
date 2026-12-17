"""Stimulus-driven response regression and whitened directional likelihoods. DCT representation on the observed prefix only."""
from core import *
def components(n,H,style):
    time=np.arange(n)/250
    g=np.arange(40);c=g%8;r=g//8
    tau=time-.115
    envelope=np.clip((time-.06)/.080,0,1)
    def carrier(ids,nh):
        a=(2*np.pi*F[ids,None]*tau+PH[ids,None])[:,:,None]*np.arange(1,nh+1)
        return np.stack([np.cos(a),np.sin(a)],axis=-1).reshape(40,n,-1)*envelope[None,:,None]
    a=carrier(g,5)
    f=(F-11.9)/3.9
    # Orthogonal time and frequency modulations for the non-stationary response.
    features=[a,.68*a*f[:,None,None]]
    if style!='steady':
        step=np.tanh((time-.185)/.048)
        features.extend([.68*a*step[None,:,None],.39*a*(1.6*f*f-.55)[:,None,None],
                         .52*a[:,:,:6]*np.exp(-((time-.13)/.046)**2)[None,:,None]])
        for off,ok in [(1,c<7),(-1,c>0),(8,r<4),(-8,r>0)]:
            base=carrier((g+off).clip(0,39),3)*ok[:,None,None]
            features.extend([.50*base,.26*base*step[None,:,None]])
    if style=='screen':
        # Low-order screen coordinates are known. They do not give query labels.
        for term in [(r-2)/2,(c-3.5)/3.5,np.sin(F*1.34),np.cos(F*1.34)]:
            features.append(.37*a*term[:,None,None])
        for off,ok in [(7,(r<4)&(c>0)),(-7,(r>0)&(c<7)),(9,(r<4)&(c<7)),(-9,(r>0)&(c>0))]:
            features.append(.30*carrier((g+off).clip(0,39),2)*ok[:,None,None])
    x=np.concatenate(features,2)
    return gpu(np.swapaxes(x,1,2)@H).transpose(1,2).contiguous()
def smooth(mu,design,wt,lam):
    # Regress all patches of all five gaze contrasts at once, separately for each training fold.
    # ms-independent responses are represented by the cross-flicker mean ERP.
    m,_,p,c,k=mu.shape
    a=wt.mT[:,None]@design
    a=(a-a.mean(1,keepdims=True)).flatten(1,2)
    erp=mu.mean(1,keepdims=True)
    rhs=(mu-erp).permute(0,1,4,2,3).reshape(m,40*k,p*c)
    gram=a.mT@a
    reg=lam*gram[:,:6,:6].diagonal(dim1=-1,dim2=-2).mean(-1)
    gram=gram+reg[:,None,None]*t.eye(gram.size(-1),device=mu.device)
    beta=t.cholesky_solve(a.mT@rhs,t.linalg.cholesky(gram))
    z=(a@beta).reshape(m,40,k,p,c).permute(0,1,3,4,2)
    return erp+z
def project(full,proj):
    return proj[:,None,None]@full
def read(delta,x,g,prec=None,grade=False,common=None):
    m,n=x.shape[:2]; idx=t.arange(m,device=x.device)[:,None]
    a=delta.flatten(-2)
    if prec is None:coef=a
    else:coef=(a.flatten(1,2)@prec).reshape_as(a)
    filt=coef[idx,g]
    obs=x.flatten(-2)
    raw=(filt@obs[...,None]).squeeze(-1)
    bias=.5*(a*coef).sum(-1)[idx,g]
    z=raw-bias
    out=[z-z.mean(-1,keepdims=True)]
    if grade:
        out.extend([bias,raw/bias.clamp_min(.25).sqrt()])
        if common is not None:
            # Remove the single fitted gain on the common patch template under the noise metric.
            ctr=common.flatten(-2)
            cv=ctr if prec is None else ctr@prec
            exposure=(cv*ctr).sum(-1)[idx,g].clamp_min(.2)
            corr=(cv[idx,g]*obs).sum(-1)
            overlap=(coef*ctr[:,:,None]).sum(-1)[idx,g]
            projected=z-(corr[...,None]-.5*overlap)*overlap/(exposure[...,None]+5.)
            out.extend([projected-projected.mean(-1,keepdims=True),overlap/exposure[...,None].sqrt(),
                        (corr/exposure.sqrt()).unsqueeze(-1).expand(-1,-1,5)])
    return out
def power(a):return (a*a).sum((-2,-1)).sqrt()
def per_batch(x,g,weight,mean,S,V,designs):
    m,n,c,k=mean.shape
    L=t.linalg.cholesky(t.linalg.inv(ridge(S,.009)))
    T=t.linalg.cholesky(t.linalg.inv(ridge(V,.028)))
    mu=(L.mT[:,None]@mean@T[:,None]).reshape(m,40,5,c,k)
    ctr=mu.mean(2);rel=mu-ctr[:,:,None]
    qs=(L.mT[:,None]@x@T[:,None])
    ix=t.arange(m,device=x.device)[:,None]
    residual=qs-ctr[ix,g]
    templates=[rel,rel.mean(1,keepdims=True).expand_as(rel)]
    for a,lam in designs:templates.append(smooth(rel,a,T,lam))
    # Use the training estimates of between-direction, between-stimulus and transferable responses.
    templates.append(.23*templates[0]+.77*templates[3])
    feat=[]
    for i,d in enumerate(templates):
        feat.extend(read(d,residual,g,grade=i in (0,3),common=ctr))
    # Spatial discriminant subspace. The full frequency-time covariance is regularized in this subspace.
    z=templates[-1].transpose(1,3).reshape(m,c,-1)
    cov=z@z.mT
    cv=ctr.transpose(1,2).reshape(m,c,-1)
    cov+=.025*(cv@cv.mT)
    W=t.linalg.eigh(cov)[1][:,:,-12:].mT.contiguous()
    return feat,L,T,W,templates,residual,ctr
def reduced(full,q,weights,mu,feat,L,T,W,templates,residual,ctr):
    m,n,c,k=mu.shape
    ids=t.stack([t.nonzero(w>0).flatten() for w in weights])
    # Vectorize folds, but training products never include an outer query.
    U=W@L.mT
    view=(U.reshape(-1,c)@full.permute(2,0,1,3).reshape(c,-1)).reshape(m,12,18,n,k).permute(0,2,3,1,4)
    idx=t.arange(m,device=q.device)[:,None]
    projected=(view[idx,ids]- (U[:,None]@mu)[:,None])@T[:,None,None]
    train=projected.reshape(m,17*n,-1)
    var=train.mT@train/(16*n)
    P=t.cholesky_inverse(t.linalg.cholesky(ridge(var,.57)))*1.57
    reduced=(W[:,None]@residual)
    common=(W[:,None]@ctr)
    for i,d in enumerate(templates):
        mat=project(d,W)
        feat.extend(read(mat,reduced,q,P,grade=i in (0,3,5),common=common))
    value=((reduced.flatten(2)@P)*reduced.flatten(2)).sum(-1)
    feat.append((value/(12*k)).unsqueeze(2).expand(-1,-1,5))
    return t.stack(feat,-1)
def stats(x,weights):
    mu=scatter(x,weights)
    n=x.size(1)
    s=(scatter((x@x.mT).sum(1),weights)-(mu@mu.mT).sum(1))/(n*16/17*x.size(-1))
    v=(scatter((x.mT@x).sum(1),weights)-(mu.mT@mu).sum(1))/(n*16/17*x.size(-2))
    return mu,s,v
@t.inference_mode()
def window(raw,g,ms,only=None):
    N=35+int(ms)//4
    H=dct(N,.66)
    x=(raw[...,:N]-raw[...,:1])@gpu(H)
    # Suppress extreme DC drift when determining the spatial noise covariance.
    f=np.arange(1,H.shape[1]+1)*125/N
    spec=gpu(np.minimum(1.,f/7.)**1.5)
    weights=(1-t.eye(18,device=x.device))/17
    mu,s,v=stats(x,weights)
    _,s,_=stats(x*spec,weights)
    designs=[(components(N,H,name),lam) for name,lam in [('steady',.055),('flex',.047),('screen',.019)]]
    out=[]
    slices=[slice(i,i+3) for i in range(0,18,3)] if only is None else [slice(only,only+1)]
    for sl in slices:
        args=per_batch(x[sl],g[sl],weights[sl],mu[sl],s[sl],v[sl],designs)
        out.append(reduced(x,g[sl],weights[sl],mu[sl],*args))
    return t.cat(out)
@t.inference_mode()
def process(s):
    begin=time.time()
    file=ROOT/f'cache/encoder{s:02}.npy'
    if file.exists():return
    raw=gpu(eeg(s))
    p=t.as_tensor(old_data(s,['patch'])[0].astype('int64'),device='cuda').reshape(25,18,200)
    out=[]
    for i,ms in enumerate(MS):
        z=window(raw,p[i],ms).flatten(0,1).cpu().numpy()
        assert np.isfinite(z).all()
        out.append(z)
        if ms in [20,100,200,300,400,500]:print(s,ms,z.shape,round(time.time()-begin,2),flush=True)
    write_np(file,np.stack(out))
    print('saved',s,'peak GB',t.cuda.max_memory_allocated()/1.e9,flush=True)
if __name__=='__main__':run_extract(process)
