"""Regularized multi-response likelihoods and trial reliability for each of the five positions."""
from core import *
import spatial as sp
from encoding import components,read,smooth,stats
CONFIG=[('onset',1,[0,1,3],.0006,'joint',10,.82,.05),
        ('diff',1,[0],.0009,'direction',14,1.3,.045),
        ('low',1,[0,1,2,3,4],.0006,'joint',8,1.15,.05)]
def relative(h):return h-h.mean(-1,keepdims=True)
def noise_projected(r,d,prec,obs,patch,mu):
    b,g,n,c,k=d.shape
    # Four independent coordinates spanning the five centered training directions.
    axes=gpu([[1,0,-1,0,0],[0,1,0,-1,0],[.5,-.5,.5,-.5,0],[-.25,-.25,-.25,-.25,1.]])
    v=axes@d.flatten(-2)
    W=(v.flatten(1,2)@prec).reshape_as(v)
    # Normalize by common predicted noise; posterior covariance estimates share a shrinkage target.
    eye=t.eye(4,device=d.device)
    G=v@W.mT
    lam=.025*G.diagonal(dim1=-1,dim2=-2).mean(-1)
    mat=t.linalg.solve_triangular(t.linalg.cholesky(G+lam[:,:,None,None]*eye),eye,upper=False)
    W=mat@W
    idx=t.arange(b,device=d.device)[:,None]
    z=(W[idx,patch]@obs.flatten(2).unsqueeze(-1)).squeeze(-1)
    code=mu.flatten(-2)@W.mT
    # Residuals of each of the 17 training records at this position, never an outer query.
    proj=(r.reshape(b,17,40,5,-1)@W[:,None].mT).permute(0,2,3,1,4)
    C=proj.mT@proj/16
    shared=C.mean(2,keepdims=True)
    globalc=C.mean(1,keepdims=True)
    parts=[]
    for cov in [.24*C+.23*shared+.33*globalc+.20*eye,.60*shared+.4*eye]:
        L=t.linalg.cholesky(cov)
        inv=t.cholesky_inverse(L)
        error=z[:,:,None]-code[idx,patch]
        ma=(error.unsqueeze(-2)@inv[idx,patch]@error.unsqueeze(-1)).squeeze(-1).squeeze(-1)
        logdet=L.diagonal(dim1=-2,dim2=-1).log().sum(-1)
        parts.append(relative(-.5*ma-logdet[idx,patch]))
    parts.extend([(C.diagonal(dim1=-1,dim2=-2).mean(-1))[idx,patch],
                  (z*z).mean(-1,keepdims=True).expand(-1,-1,5),
                  z.abs().amax(-1,keepdims=True).expand(-1,-1,5)])
    return parts
def combined(view,mu,tr,te,g,design,keep,reg,grade):
    r,v,q,T,nfeat=sp.prep(view,mu,tr,te,keep)
    m,n,rank,k=v.shape
    x=r.reshape(m,17*n,-1)
    V=x.mT@x/(n*16)
    scale=V.diagonal(dim1=1,dim2=2).sum(1)/(nfeat*rank)
    P=t.cholesky_inverse(t.linalg.cholesky(V+(reg*scale)[:,None,None]*t.eye(rank*k,device=mu.device)))*(1+reg)
    means=v.reshape(m,40,5,rank,k)
    cent=means.mean(2);delta=means-cent[:,:,None]
    a=t.arange(m,device=v.device)[:,None]
    obs=q-cent[a,g]
    scr=smooth(delta,design,T,.035)
    m1=.19*delta+.81*scr
    feat=read(delta,obs,g,P)
    feat+=read(scr,obs,g,P,True,cent)
    feat+=read(m1,obs,g,P)
    feat+=read(scr,obs,g)
    val=(obs.flatten(2)@P*obs.flatten(2)).sum(-1)
    feat.append((val/(rank*nfeat)[:,None])[:,:,None].expand(-1,-1,5))
    if grade:
        feat+=noise_projected(r,m1,P,obs,g,scr)
        feat+=read(smooth(delta,design,T,.21),obs,g,P)
        feat+=read(smooth(delta,design,T,.0045),obs,g,P)
    # Reliability features from the fitted templates only, available before any test record.
    direction=scr.flatten(3)
    coef=(direction.flatten(1,2)@P).reshape_as(direction)
    grams=coef@direction.mT
    diag=grams.diagonal(dim1=-1,dim2=-2)
    dist=(diag[:,:,:,None]+diag[:,:,None,:]-2*grams).clamp_min(0.)
    # Extra patch evidence available for ALL 200 labels, never use the true patch as query key.
    mod=(cent[:,:,None]+m1).flatten(1,2)
    mod=mod.reshape(m,200,-1)
    grand=mod.mean(1,keepdims=True)
    mod=mod-grand
    filt=mod@P
    full=(q.flatten(2)-grand)@filt.mT-.5*(filt*mod).sum(-1)[:,None]
    return t.stack(feat,-1),dist,full
def evaluate(full,patch,ms,cfg,grade=False,blockset=None):
    n=35+ms//4
    band,clipping,lags,reg,kind,rk,noise,retain=cfg
    filt=sp.transform(n,band)
    y=sp.robust(full[...,:n],clipping)@filt
    x=sp.delayed(y,lags)
    design=components(n,filt.cpu().numpy(),'screen')
    weights=(1-t.eye(18,device=x.device))/17
    if blockset is not None:weights=weights[blockset]
    mu,S,_=stats(x,weights)
    W=sp.snr_space(mu,S,reg,kind,rk)
    out=[]
    blocks=list(range(18)) if blockset is None else blockset
    for start in range(0,len(blocks),4):
        sl=slice(start,start+4);sel=blocks[sl]
        tr=t.as_tensor(np.stack([np.delete(np.arange(18),b) for b in sel]),device=x.device)
        te=t.as_tensor(sel,device=x.device)
        view,tm=sp.projection(x,mu[sl],W[sl])
        out.append(combined(view,tm,tr,te,patch[te],design,retain,noise,grade))
    return tuple(t.cat(k,0) for k in zip(*out))
@t.inference_mode()
def build(s):
    path=ROOT/f'cache/res{s:02}.npz'
    if path.exists():return
    start=time.time()
    x=gpu(eeg(s));p=t.as_tensor(old_data(s,['patch'])[0].astype('int64'),device=x.device).reshape(25,18,200)
    f=[];di=[];full=[]
    for i,ms in enumerate(MS):
        result=[evaluate(x,p[i],int(ms),cfg,j!=2) for j,cfg in enumerate(CONFIG)]
        f.append(t.cat([z[0] for z in result],-1).flatten(0,1).cpu().numpy())
        di.append(t.stack([z[1] for z in result],0).mean(0).cpu().numpy())
        full.append(t.stack([z[2] for z in result],0).mean(0).flatten(0,1).cpu().numpy())
        if ms%100==0:print(s,int(ms),round(time.time()-start,2),'sec',flush=True)
    f,di,full=map(np.stack,[f,di,full])
    assert all(np.isfinite(a).all() for a in [f,di,full])
    save_npz(path,v=f,dist=di,full=full)
    print('saved',s,f.shape,round(t.cuda.max_memory_allocated()/1e9,3),'GB peak',flush=True)
if __name__=='__main__':run_extract(build)
