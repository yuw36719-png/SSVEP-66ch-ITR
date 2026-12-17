"""Development-only tests of impulse response dictionaries and covariance regularization."""
from core import *
import spatial as sp,encoding as enc,response
def dictionary(N,H,what):
    t0=np.arange(N)/250.;g=np.arange(40);x=g%8;y=g//8
    def drive(ids,nh,lag):
        theta=(2*np.pi*F[ids,None]*(t0-lag)+PH[ids,None])[:,:,None]*np.arange(1,nh+1)
        return np.stack([np.cos(theta),np.sin(theta)],3).reshape(40,N,2*nh)
    def onset(d,k=1.):
        return (np.clip(.5+(t0-d)/.056,0,1)**k)[None,:,None]
    signal=drive(g,5,.12)
    f=(F-11.9)/4
    a=signal*onset(.115)
    features=[]
    if what=='trf':
        for d,weight in zip([.07,.095,.12,.145,.17,.21,.27,.37],[.55,1.,1.,.84,.64,.46,.25,.15]):
            m=drive(g,4 if d<.19 else 3,d)*onset(d)
            features.append(weight*m)
        features.append(.75*a[:,:,8:])
    elif what=='smooth':
        features.extend([a,.65*a*f[:,None,None],.46*a*(1.8*f**2-.55)[:,None,None]])
        for date,sd,w in [(.108,.043,.84),(.159,.043,.64),(.23,.055,.52),(.32,.08,.36)]:
            vv=signal[:,:,:6]*np.exp(-.5*((t0-date)/sd)**2)[None,:,None]*onset(.076)
            features.extend([w*vv,.53*w*vv*f[:,None,None]])
    elif what=='simple':
        features.extend([a,.80*a*f[:,None,None],.85*a*np.tanh((t0-.18)/.063)[None,:,None]])
    elif what=='misphase':
        fake=drive(np.random.default_rng(59).permutation(g),5,.12)*onset(.115)
        features.extend([fake,.80*fake*f[:,None,None],.85*fake*np.tanh((t0-.18)/.063)[None,:,None]])
    elif what=='response':
        # Shared modulations with rough tonal preferences, odd/even and onset terms.
        features.extend([a,.72*a*f[:,None,None],.45*a*(2*f*f-.5)[:,None,None]])
        for d,w in [(.098,.85),(.14,.75),(.205,.51),(.31,.32)]:
            diff=signal[:,:,:6]*(onset(d)-onset(.115))
            features.extend([w*diff,.45*w*diff*f[:,None,None]])
        for rep in [1,2]:
            features.extend([.34*a*np.sin(2*np.pi*rep*f[:,None,None]),.34*a*np.cos(2*np.pi*rep*f[:,None,None])])
    for off,ok in [(1,x<7),(-1,x>0),(8,y<4),(-8,y>0)]:
        seq=drive((g+off).clip(0,39),3,.12)*ok[:,None,None]
        if what=='misphase':seq=seq[np.random.default_rng(39).permutation(g)]
        side=seq*onset(.12)
        features.append(.52*side)
        if what in ['response','trf','smooth']:features.extend([.28*seq*onset(.18),.33*side*f[:,None,None]])
    if what in ['response','smooth','trf']:
        for term in [(y-2)/2,(x-3.5)/3.5]:
            features.append(.25*a*term[:,None,None])
        for off,ok in [(7,(y<4)&(x>0)),(-7,(y>0)&(x<7)),(9,(y<4)&(x<7)),(-9,(y>0)&(x>0))]:
            features.append(.22*drive((g+off).clip(0,39),2,.12)*onset(.12)*ok[:,None,None])
    basis=np.concatenate(features,2)
    return gpu(basis.transpose(0,2,1)@H).mT.contiguous()
def factors(full,patch,ms,cfg,blockset):
    N=35+ms//4
    band,clip,lags,reg,kind,rk,noise,retain=cfg
    H=sp.transform(N,band);a=sp.robust(full[...,:N],clip)@H
    x=sp.delayed(a,lags)
    weights=(1-t.eye(18,device=x.device)[blockset])/17
    mu,S,_=enc.stats(x,weights)
    w=sp.snr_space(mu,S,reg,kind,rk)
    tr=t.as_tensor(np.stack([np.delete(np.arange(18),b) for b in blockset]),device=x.device)
    te=t.as_tensor(blockset,device=x.device)
    u,v=sp.projection(x,mu,w)
    r,mt,q,T,dim=sp.prep(u,v,tr,te,retain)
    m,n,rank,k=mt.shape
    cov=r.reshape(m,17*n,-1)
    V=cov.mT@cov/(16*n)
    mean=mt.reshape(m,40,5,rank,k)
    cent=mean.mean(2);delta=mean-cent[:,:,None]
    g=patch[te]
    obs=q-cent[t.arange(m,device=x.device)[:,None],g]
    return H.cpu().numpy(),T,V,cent,delta,obs,g,dim,r
def precision(cov,dim,rank,reg):
    scale=cov.diagonal(dim1=1,dim2=2).sum(1)/(dim*rank)
    return t.cholesky_inverse(t.linalg.cholesky(cov+(reg*scale)[:,None,None]*t.eye(cov.shape[1],device=cov.device)))*(1+reg)
def scores(obs,g,cent,d,P,cov,types=False):
    # Simultaneous score with a common and a candidate-specific matching filter.
    m,ng,_,r,k=d.shape
    idx=t.arange(m,device=g.device)[:,None]
    q=obs.flatten(2);x=d.flatten(3);v=(x.flatten(1,2)@P).reshape_as(x)
    weights=v[idx,g];bias=(v*x).sum(3)[idx,g]
    u=(weights@q[:,:,:,None]).squeeze(-1)
    def ctr(h):return h-h.mean(-1,keepdims=True)
    results=dict(lda=ctr(u-.5*bias))
    if types:
        norm=bias.clamp_min(.05).sqrt()
        center=cent.flatten(2);flt=center@P
        energy=(q@P*q).sum(-1,keepdims=True).clamp_min(.01)
        support=(q*flt[idx,g]).sum(-1,keepdims=True)
        power=(center*flt).sum(-1)[idx,g,None].clamp_min(.05)
        ov=(weights@center[idx,g,:,None]).squeeze(-1)
        weight_support=support+u
        total_norm=power+bias+2*ov
        results.update(unit=ctr(u/norm),weaker=ctr(u-.32*bias),stronger=ctr(u-.68*bias),
              scale=ctr((u-(support/power)*ov)/norm),
              adjust=ctr(u-.5*bias-ov*support/power),
              radial=ctr((u-.5*bias)/norm),
              matched=ctr((power+support+ov+u)/total_norm.clamp_min(.05).sqrt()),
              gain=ctr((power+support+ov+u).square()/total_norm.clamp_min(.05)*.5),
              snr=ctr(u/(energy*norm.square()).sqrt()))
        # Approximate covariance resulting from common multiplicative response variation.
        for beta in [.02,.12,.8]:
            proj=weight_support-ov-bias
            exp=proj.square()/(total_norm+1./beta)
            results['noise'+str(beta)]=ctr(u-.5*bias+.5*(exp-t.log1p(total_norm*beta)))
    return results
def bank_test(full,g,ms,idx,cfg):
    H,T,V,cent,d,obs,p,dim,r=factors(full,g,ms,cfg,idx)
    rank=d.shape[-2]
    P=precision(V,dim,rank,.85)
    result={}
    for what in ['screen','simple','trf','smooth','response','misphase']:
        a=enc.components(len(H),H,'screen') if what=='screen' else dictionary(len(H),H,what)
        for lam in [.006,.035,.16]:
            z=enc.smooth(d,a,T,lam)
            for frac in [0.,.15,.35]:
                mixed=frac*d+(1-frac)*z
                y=scores(obs,p,cent,mixed,P,V,lam==.035 and frac==.15 and what=='screen')
                for tag,score in y.items():result[f'{what}_{lam}_{frac}_{tag}']=score
    return result
@t.inference_mode()
def probe(s):
    assert s<=5
    raw=gpu(eeg(s))
    p,z=old_data(s,['patch','z']);p=p.astype(int)
    q=np.load(prior_dir(s)/f'wide_{s}.npy').mean(0)[:,:,:5]+z/3
    with np.load(ROOT/f'cache/res{s:02}.npz') as f:base=f['v'][:,:,:,[1,7,10,11,18,24,27,28,35,41]].mean(-1)
    ix=[1,4,7,10,13,16]
    ids=(np.array(ix)[:,None]*200+ID).ravel()
    gg=t.as_tensor(p.reshape(25,18,200),device='cuda')
    records=[]
    start=time.time()
    for ms in [60,120,200,320,440]:
        i=ms//20-1
        old=q[i,ids]+.52*base[i,ids];ok=p[i,ids]==Y[ids]//5;d=Y[ids]%5
        z0=(old.argmax(-1)==d)&ok
        for cfg in [0,1]:
            b=bank_test(raw,gg[i],ms,ix,response.CONFIG[cfg])
            a=t.stack(list(b.values())).reshape(len(b),-1,5).cpu().numpy()
            mix=old[None]+.36*a/(a.std(-1,keepdims=True).clip(.05))*old.std(-1,keepdims=True)
            ll=-log_softmax(mix*.32,axis=-1)[:,np.arange(len(ids)),d][:,ok].mean(1)
            for j,key in enumerate(b):
                records.append(dict(sid=s,ms=ms,cfg=cfg,tag=key,previous=z0.mean(),
                    alone=((a[j].argmax(-1)==d)&ok).mean(),combo=((mix[j].argmax(-1)==d)&ok).mean(),logloss=ll[j]))
    print('probe',s,round(time.time()-start,1),flush=True)
    pd.DataFrame(records).to_csv(ROOT/f'dev/impulse{s}.csv',index=False)
if __name__=='__main__':
    for s in map(int,sys.argv[1:]):probe(s)
