"""Fold-local, stimulus-phase-aware conditional evidence, with only the elected patch as the query key."""
from signal_bank import *
from study import eeg,op
import torch as t
t.set_num_threads(1)
t.backends.cuda.matmul.allow_tf32=False
def gpu(a):return t.as_tensor(np.ascontiguousarray(a),device='cuda',dtype=t.float32)
def frame(ms,mode):
    w=ms//4
    time=np.arange(15,35+w)/250.
    theta=(2*np.pi*F[:,None]*(time-.12)+PH[:,None])[:,:,None]*np.arange(1,4)
    ramp=np.clip((time-.06)/.09,0,1)
    # Relative phase is shared across flickers. Columns are in (cos1,sin1,...,cos3,sin3) order.
    basis=(np.stack([np.cos(theta),np.sin(theta)],3)*ramp[None,:,None,None]).reshape(40,len(time),6)
    if mode=='side':
        # Differential response at the flicker displaced along the gaze axis.
        b=np.zeros((40,len(time),4))
        for i in range(40):
            for j,(off,valid) in enumerate([(1,i%8<7),(8,i<32),(-1,i%8>0),(-8,i>=8)]):
                if valid:b[i,:,2*(j%2):2*(j%2)+2]+=basis[i+off,:,:2]*(1 if j<2 else -1)
        basis=np.concatenate([basis,b],-1)
    gram=basis.transpose(0,2,1)@basis
    eig,u=np.linalg.eigh(gram)
    return gpu((basis@u/np.sqrt(eig[:,None].clip(0)+1.2))@u.transpose(0,2,1))
def whitener(gram,ridge):
    d=gram.size(-1)
    eye=t.eye(d,device='cuda')
    lam=gram.diagonal(dim1=-2,dim2=-1).mean(-1)[:,None,None]*ridge
    return t.linalg.inv(gram+lam*eye)
def ground(features,query,weights,patch,model='own'):
    # axes B N C K; training features keyed by calibration labels, queries by predicted patch.
    B,N,C,K=features.shape;D=C*K
    mean=(weights@features.flatten(1)).reshape_as(features)
    # within-class covariance by additivity, training weights omit entire physical block.
    flat=features.flatten(2)
    first=mean.flatten(2)
    second=(weights@(flat.mT@flat).flatten(1)).reshape(B,D,D)
    covariance=(second-first.mT@first)/(N*(16/17))
    # Products over all quadratures at each sensor.
    spatial=covariance.reshape(B,C,K,C,K).diagonal(dim1=2,dim2=4).mean(-1)
    L=t.linalg.cholesky(whitener(spatial,.025))
    def rotate(z):return (L.mT[:,None]@z).flatten(2)
    mu=rotate(mean);obs=rotate(query)
    a=t.kron(L.contiguous(),t.eye(K,device='cuda'))
    cov=a.mT@covariance@a
    prec=whitener(cov,.65)
    g=mu.reshape(B,40,5,D)
    center=g.mean(2,keepdim=True)
    delta=g-center
    # Corresponding directions on other patches. No diagonal support.
    transfer=(delta.sum(1,keepdim=True)-delta)/39
    idx=t.arange(B,device='cuda')[:,None]
    def score(rr):
        coef=(rr.flatten(1,2)@prec).reshape_as(g)
        proj=(obs[:,:,None,:]-center[idx,patch])
        norm=(rr*coef).sum(-1)
        raw=(proj*coef[idx,patch]).sum(-1)
        bias=.5*norm[idx,patch]
        margin=raw-bias
        return (margin-margin.mean(-1,keepdim=True)),bias,raw
    local,norm,raw=score(delta)
    shared,bias,sraw=score(transfer)
    if model=='side':
        return [local,shared]
    # A matched temporal subspace with the cross-flicker orientation destroyed.
    theta=gpu(np.random.default_rng(773).uniform(0,2*np.pi,40)[:,None]*np.arange(1,4))
    def phase(z,sign):
        r=z.reshape(B,40,5,C,3,2)
        c=theta.cos()[None,:,None,None];s=sign*theta.sin()[None,:,None,None]
        return t.stack([c*r[...,0]-s*r[...,1],s*r[...,0]+c*r[...,1]],-1).flatten(3)
    rotated=phase(delta,1)
    sham=phase((rotated.sum(1,keepdim=True)-rotated)/39,-1)
    bad,_,_=score(sham)
    # Separately grounded harmonic evidence, retaining signed quadratures.
    parts=((obs[:,:,None,:]-center[idx,patch])*delta[idx,patch]).reshape(B,N,5,C,3,2).sum((3,5))
    return [local,shared,norm,bias,raw,sraw,*parts.unbind(-1),bad]
@t.inference_mode()
def create(s):
    if s>5:lockcheck()
    out=R/f'cache/phys{s:02}.npy'
    if out.exists():return
    eeg0=gpu(eeg(s))
    weights=(1-t.eye(18,device='cuda'))/17
    b=np.load(R/f'cache/S{s:02}.npz')
    pp=t.as_tensor(b['patch'].astype('int64'),device='cuda').reshape(25,18,200)
    known=t.arange(200,device='cuda')//5
    allfeatures=[]
    for i,ms in enumerate(MS):
        raw=eeg0[...,:35+ms//4]
        filtered=(raw-raw[...,:1])@gpu(op.temporal(ms//4,0))
        fs=[]
        for name in ['own','side']:
            h=frame(ms,name)
            tr=filtered@h[known]
            te=filtered@h[pp[i]]
            fs+=ground(tr,te,weights,pp[i],name)
        v=t.stack(fs,-1).reshape(3600,5,-1)
        allfeatures.append(v.cpu().numpy())
    allfeatures=np.stack(allfeatures)
    assert np.isfinite(allfeatures).all()
    tmp=out.with_suffix('.tmp.npy')
    np.save(tmp,allfeatures);tmp.replace(out)
    print(s,allfeatures.shape,np.round(allfeatures.std((0,1,2)),2),flush=True)
if __name__=='__main__':
    for s in map(int,sys.argv[1:]):create(s)
