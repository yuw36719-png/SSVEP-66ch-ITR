"""A preconditioned within-patch Fisher correction. Apply conditional noise covariance through its
80 centered training residual degrees of freedom per flicker. Fit smooth filter corrections across patches.
"""
from disc5 import *
def subspace(H,lam,erp=.45):
    q=filt(H,lam)
    k=H.size(1)
    basis=q.reshape(-1,40,k).permute(1,0,2)
    if erp:
        W=gpu(np.c_[np.ones(k)/np.sqrt(k),dct(k,.38)])
        basis=t.cat([basis,(W.mT*(erp/40.)**.5).expand(40,-1,-1)],1)
    return basis
def apply_full(d,r,U,alpha=.56,ridge_erp=1.,gate=None,steps=8,precondition=True):
    b,g,n,c,k=d.shape
    noise=r.transpose(1,2).reshape(b,40,85,c*k)
    # U is a factor of a positive contraction P = U U' on patch-time coordinates.
    D=U.size(1)
    W=U.permute(1,0,2).reshape(D,40*k)
    def lift(x):
        return x.transpose(-2,-1).reshape(b,n,c,40,k).permute(0,3,1,2,4)
    def lift0(x):
        return x.permute(0,2,3,1,4).reshape(b,n*c,40*k)
    def project(y):return (lift0(y)@W.mT).reshape(b,n,c*D)
    def undo(coef):
        z=coef.reshape(b,n*c,D)@W
        return z.reshape(b,n,c,40,k).permute(0,3,1,2,4)
    def step(v):
        u=v.flatten(-2)
        yy=noise@u.mT
        if gate is not None:yy=yy*gate[:,:,:,None]
        delta=(yy.mT@noise/80.-u).reshape_as(v)
        return project(delta)*alpha
    # Conjugate gradients for I + alpha U'(C-I)U. alpha < 1 makes it positive definite.
    x0=-step(d);v=x0
    x=t.zeros_like(x0);rem=x0
    norm=rem.square().sum(-1,keepdim=True)
    for i in range(steps):
        h=v+step(undo(v))
        a=norm/(v*h).sum(-1,keepdim=True).clamp_min(1.e-14)
        x=x+a*v;rem=rem-a*h
        norm1=rem.square().sum(-1,keepdim=True)
        v=rem+v*(norm1/norm.clamp_min(1.e-14))
        norm=norm1
    return undo(x)
def effect(obs,d,W,ix,g):
    raw=(W[ix,g]*obs[:,:,None]).sum((-1,-2))
    bias=.5*(W*d).sum((-1,-2))[ix,g]
    return ctr(raw-bias)
def items(fit,x,ms,patch,settings):
    model,U,ct,d,alt,rr,extra,base,r=fit
    a,k,ix,g,v,obs,r,lda=prep(fit,x,ms,patch)
    obs=a-ct[...,:k][ix,g]
    d=d[...,:k]
    cache={}
    for name,lam,ep,scale in settings:
        if (name,lam,ep) not in cache:
            H=regressor(model['limit'],model['dt'],name)[:,:k]
            cache[name,lam,ep]=subspace(H,lam,ep)
        mat=cache[name,lam,ep]
        sh=apply_full(d,r,mat,scale,steps=7)
        yield f'{name}_{lam}_{ep}_{scale}',effect(obs,d,sh,ix,g),sh
def options5():
    return [(key,lam,erp,sc) for key in ['screen','many','trf'] for lam in [.003,.04,.22] for sc in [.26,.59,.88] for erp in [.4]]
def probe(s,x,old,p):
    old=ref(s);rows=[]
    blocks=[1,3,7,10,13,16]
    for j in [0]:
        fit=fullfit(x,blocks,j)
        for ms in [40,80,140,220,360]:
            h={k:z for k,z,_ in items(fit,x,ms,p[ms//20-1],options5())}
            update(rows,s,ms,blocks,old,h,j,(.06,.12,.21,.34),True)
    return rows
if __name__=='__main__':
    with t.inference_mode():run_probes(probe,'fisher')
