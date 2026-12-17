"""Generate calibration-only evidence for learning an individual readout.
For outer block b, every calibration block c != b is scored using the other SIXTEEN blocks.
Unordered pairs share their fitted constants, never their query-dependent quantities.
"""
from arbank5 import *
import itertools
def trains(exclude):
    w=np.ones((len(exclude),18),dtype='f')
    for i,hold in enumerate(exclude):
        assert 1<=len(hold)<=2 and len(set(hold))==len(hold)
        w[i,hold]=0
    return gpu(w/w.sum(1,keepdims=True))
def prepare_sums(x,opt):
    n=160
    before=shifted(x,opt['kind'],n)
    times=instances(opt['order'])
    f=stacked(before,times)
    dt=n-f.shape[-1];k=f.size(-2)
    SS=t.empty(18,k,k,device=f.device)
    for j in range(18):
        z=f[j].transpose(0,1).reshape(k,-1)
        SS[j]=z@z.mT
    return f,SS,times,dt
def fit_tables(hold,pre,opt):
    f,SS,times,dt=pre
    w=trains(hold)
    blocks=18-len(hold[0])
    mu=scatter(f,w)
    S=scatter(SS,w)
    for j in range(len(mu)):
        z=mu[j].transpose(0,1).reshape(S.size(1),-1)
        S[j]-=z@z.mT
    S/=(200.*(blocks-1)/blocks*f.size(-1))
    W=ar_op(S,opt['reg'])
    model=dict(m=W[:,None]@mu,W=W,dt=dt,R=W@S@W.mT,times=times,kind=opt['kind'],limit=160)
    return model,train_components(model,opt)
def calibration_obs(a,g,c,v,alt,base):
    # Only the known stimulus group is used as the conditional index for calibration samples.
    k=a.size(-1);rank=a.size(-2);idx=t.arange(len(a),device=a.device)[:,None]
    c,v,alt=[x[...,:k] for x in (c,v,alt)]
    x=c[idx,g];u=v[idx,g]
    obs=a-x
    gu=power(x);gain=(x*obs).sum((-1,-2))/(gu+5.)
    ex=power(obs)/(rank*k)
    def read(d):return ctr((obs[:,:,None]*d).sum((-1,-2))-.5*power(d))
    odds=read(u);delta=read(alt[idx,g])
    norm=power(u);over=(x[:,:,None]*u).sum((-1,-2))
    val=x[:,:,None]+u;dv=t.diff(val,dim=-1,prepend=val[...,:1]);dv=.5*(dv+t.cat([dv[...,1:],dv[...,-1:]],-1))
    jitter=align(dv,None,a[:,:,None],val,(.28,1.25))
    pertime=obs.square().mean(-2)
    common=obs[:,:,None]*u-.5*u.square()
    robust=ctr((common/(.65+.35*pertime[:,:,None,None,:])).sum((-1,-2)))
    radial=ctr(odds-gain[:,:,None]*over)
    denom=power(val).clamp_min(.001).sqrt()
    match=ctr((val*a[:,:,None]).sum((-1,-2))/denom)
    unit=(u*obs[:,:,None]).sum((-1,-2))/norm.clamp_min(.16).sqrt()
    dr=[odds,delta,radial,robust,ctr(odds+jitter),match,unit,norm,over/gu[:,:,None].clamp_min(.1).sqrt()]
    return t.stack(dr,-1),t.stack([ex,gain,gu],-1)
def test_obs(ai,gi,args):
    U,ct,d,alt,rr,extra,base=args
    return calibration_obs(U[:,None]@ai,gi,ct,d,alt,base)
def file(s,j):return C/f'cache/personal{s:02}_{j}.npz'
@t.inference_mode()
def compute(raw,s,j):
    opt=ARSET[j];tic=time.time()
    dest=file(s,j)
    if dest.exists():return
    pre=prepare_sums(raw,opt)
    combos=list(itertools.combinations(range(18),2))
    K=len(combos)
    d=np.empty((K,2,25,200,5,9),np.float16)
    c=np.empty((K,2,25,200,3),np.float16)
    limit=12
    # No gradient, normalization, or shared test state updated within a batch.
    for st in range(0,K,limit):
        hold=combos[st:st+limit];m=len(hold)
        model,args=fit_tables(hold,pre,opt)
        known=t.as_tensor(G,device=raw.device).repeat(m,2)
        holdids=t.as_tensor(hold,device=raw.device)
        if opt['kind']!='r1':
            allviews=model['W'][:,None]@pre[0][holdids].flatten(1,2)
        dx=[];cx=[]
        for t0 in MS:
            n=35+int(t0)//4
            if opt['kind']=='r1':
                z=shifted(raw[holdids].flatten(1,2),opt['kind'],n)
                q=model['W'][:,None]@stacked(z,model['times'])
            else:q=allviews[...,:n-model['dt']]
            v,w=test_obs(q,known,args)
            dx.append(v.view(m,2,200,5,9));cx.append(w.view(m,2,200,3))
        d[st:st+m]=t.stack(dx,2).clamp(-4096,4096).half().cpu().numpy()
        c[st:st+m]=t.stack(cx,2).clamp(-4096,4096).half().cpu().numpy()
        if (st//limit)%5==0:print('batch',s,j,st,round(time.time()-tic,1),round(t.cuda.max_memory_allocated()*1.e-9,2),flush=True)
        del model,args,dx,cx
    assert np.isfinite(c).all() and np.isfinite(d).all()
    save_npz(dest,d=d,c=c,hold=np.asarray(combos))
    print('personal',s,j,round(time.time()-tic,1),flush=True)
def inner(s,j):
    # Output [outer,validation,time,target,...]. The 17 validation ids are sorted.
    with np.load(file(s,j)) as f:
        hold=f['hold']
        ind=np.zeros((18,18),dtype=int)
        for k,(a,b) in enumerate(hold):
            ind[a,b]=2*k+1
            ind[b,a]=2*k
        valid=np.stack([np.delete(np.arange(18),b) for b in range(18)])
        ids=ind[np.arange(18)[:,None],valid]
        assert np.array_equal(hold[ids//2,ids%2],valid)
        assert np.array_equal(hold[ids//2,1-ids%2],np.broadcast_to(np.arange(18)[:,None],ids.shape))
        return [f[k].reshape(306,25,200,*f[k].shape[4:])[ids] for k in ['d','c']]
def outer(s,j):
    with np.load(path(s,j)) as f:return f['d'][...,[0,1,4,5,7,8,9,10,11]],f['c'][...,[0,3,4]]
def main():
    t.backends.cuda.matmul.allow_tf32=False
    for s in map(int,sys.argv[2:]):
        guard5(s)
        raw=gpu(eeg(s))
        for j in map(int,sys.argv[1].split(',')):compute(raw,s,j)
if __name__=='__main__':main()
