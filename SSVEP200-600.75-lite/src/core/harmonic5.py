"""Residual covariance in phase-aligned harmonic space. No use of true query directions."""
from conditional5 import *
def tones(k,off,nh,lag=.126,style=0):
    u=(np.arange(k)+off)/250.
    a=(2*np.pi*F[:,None]*(u[None]-lag)+PH[:,None])[:,:,None]*np.arange(1,nh+1)
    v=np.stack([np.sin(a),np.cos(a)],-1).reshape(40,k,nh*2)
    if style==1:v*=np.clip((u-lag+.046)/.087,.05,1)[None,:,None]
    if style==2:v*=np.exp(-.5*((u-.162)/.065)**2)[None,:,None]
    v=gpu(v)
    s,U=t.linalg.eigh(v.mT@v)
    return v@((U*s.clamp_min(k*.04).rsqrt()[:,None])@U.mT)
def quad(B,r,obs,ix,g):
    u=(r@B[None,None,:,None]).flatten(-2).permute(0,2,3,1,4)
    z=(obs@B[g][:,:,None]).flatten(-2)[...,None]
    cov=u.mT@u/16.
    globalc=cov.mean((1,2),keepdims=True)
    pos=cov.mean(1,keepdims=True)
    grouped=cov.mean(2,keepdims=True)
    nv=len(B[0,0])
    c=r.size(-2);nb=c*nv
    eye=t.eye(nb,device=r.device)
    nominal=t.kron(t.eye(c,device=r.device),t.eye(nv,device=r.device))[None,None,None]
    def score(W,shrink=0.):
        V=eye*(1-shrink)+shrink*W
        A,H=lower(V)
        Q=eye-A
        if Q.size(1)==1:
            h=(z.mT@Q@z)
            norm=H
        else:
            h=(z.mT@Q[ix,g]@z);norm=H[ix,g]
        return ctr(.5*h[...,0,0]-norm)
    base=score(globalc,.82)
    out=dict(globalc=base,pos=score(pos,.55),patch=score(.22*grouped+.78*globalc,.78))
    out['rel']=out['pos']-score(globalc,.55)
    out['local']=score(.35*globalc+.3*pos+.35*grouped,.62)
    out['reg']=score(.4*globalc+.22*pos+.26*grouped+.12*cov,.56)
    return out
def probe(s,x,old,p):
    old=ref(s);rows=[]
    blocks=[0,3,6,9,12,15]
    j=0;fit=fullfit(x,blocks,j)
    for ms in [40,80,120,180,260,380]:
        a,k,ix,g,v,obs,r,base=prep(fit,x,ms,p[ms//20-1])
        h={}
        for nh,mode in [(1,0),(2,0),(3,0),(5,0),(3,1),(3,2)]:
            B=tones(k,fit[0]['dt'],nh,style=mode)
            for name,q in quad(B,r,obs,ix,g).items():h[f'{nh}_{mode}_{name}']=q
        update(rows,s,ms,blocks,old,h,j,(.025,.06,.12,.23),True)
    return rows
if __name__=='__main__':
    with t.inference_mode():run_probes(probe,'harm')
