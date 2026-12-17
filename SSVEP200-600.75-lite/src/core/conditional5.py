"""Random effects for evoked responses. Estimate conditional covariance from training residuals on each fold."""
from judge5 import *
t.backends.cuda.matmul.allow_tf32=False
def ref(s):
    b,o,base=assemble(s)
    x=getpred(s,'duel+full')
    d,p,pb,v=pool(o,x,.23,.04,.34,boost=.30)
    r=scorefunc(b,o,d,p,pb,v)
    o.update(z=center(v),r=r-.35,h=o['p']*5+d)
    return o
def fullfit(raw,blocks,j=0):
    opt=ARSET[j];model=gen(raw,blocks,opt)
    U,ct,d,alt,rr,extra,base=train_components(model,opt)
    W=U@model['W']
    signals=stacked(shifted(raw,opt['kind'],model['limit']),model['times'])
    f=signals.size(-2)
    view=(W.reshape(-1,f)@signals.permute(2,0,1,3).reshape(f,-1)).reshape(len(blocks),W.size(1),18,200,-1).permute(0,2,3,1,4)
    tr=trids(blocks)
    y=view[t.arange(len(blocks),device=raw.device)[:,None],tr].reshape(len(blocks),17,40,5,W.size(1),-1)
    residual=y-y.mean(1,keepdim=True)
    return model,U,ct,d,alt,rr,extra,base,residual
def prep(fit,raw,ms,patch):
    model,U,ct,d,alt,rr,extra,base,r=fit
    x=U[:,None]@capture(model,raw,35+ms//4)
    k=x.size(-1)
    ix=t.arange(len(x),device=x.device)[:,None];g=patch[model['blocks']]
    v=ct[:,:,None,...,:k]+d[...,:k]
    obs=x[:,:,None]-v[ix,g]
    lda=ctr(-.5*power(obs))
    return x,k,ix,g,v,obs,r[...,:k],lda
def shift(v):
    d=t.diff(v,dim=-1,prepend=v[...,:1])
    return (d+t.cat([d[...,1:],d[...,-1:]],-1))*.5
def hypotheses(v):
    mean=v.mean(2,keepdims=True);d=v-mean
    w=v-v.mean(1,keepdims=True)
    shift1=shift(v);shift2=shift(shift1)
    t0=t.linspace(-1,1,v.size(-1),device=v.device)
    axes=t.stack([d.roll(-1,2)-d.roll(1,2),d.roll(2,2)-d.roll(-2,2)],3)
    dc=d[:,:,-1:].expand_as(d)
    H=t.stack([v,shift1],3)
    main=t.stack([v,shift1,d,shift(d),shift2],3)
    ext=t.stack([w,shift(w),v-w,d.mean(1,keepdims=True).expand_as(d),dc,v*t0,shift1*t0],3)
    local=t.stack([d[:,:,(i+1)%4]-d[:,:,4] for i in range(4)],2)[:,:,None].expand(-1,-1,5,-1,-1,-1)
    axis=t.cat([H,local],3)
    eye=t.eye(v.size(-2),device=v.device)
    row1=v[:,:,:,None]*eye[:,:,:,None] if False else v[:,:,:,None]*eye[None,None,None,:,:,None]
    row2=shift1[:,:,:,None]*eye[None,None,None,:,:,None]
    return dict(simple=H,main=main,axis=axis,full=t.cat([main,ext,axes],3),
               sensor=row1,shape=t.cat([row1,row2],3))
def lower(r):
    L=t.linalg.cholesky(r)
    return t.cholesky_inverse(L),L.diagonal(dim1=-1,dim2=-2).log().sum(-1)
def covbank(reg,obs,r,idx,g):
    b,a,p,n,c,k=reg.shape
    basis=reg.flatten(-2)
    eye=t.eye(n,device=r.device)
    gram=basis@basis.mT
    # Soft whitening safeguards rank-deficient dictionaries.
    var=gram.diagonal(dim1=-1,dim2=-2).mean(-1).clamp_min(.1)
    L=t.linalg.cholesky(gram+(.027*var)[...,None,None]*eye)
    T=t.linalg.solve_triangular(L,basis,upper=False)
    L0=T@T.mT
    train=r.permute(0,2,3,1,4,5).flatten(-2)@T.mT
    cov=train.mT@train/16.
    # Correct the projection's shrinkage prior by retaining its support in the basis.
    M=cov-L0
    global_c=M.mean((1,2),keepdims=True)
    dg=M.mean(1,keepdims=True)
    loc=M.mean(2,keepdims=True)
    trial=(T[idx,g]@obs.flatten(-2)[...,None])
    out={}
    for name,dev in [('pooled',global_c),('dir',.30*global_c+.70*dg),('patch',.27*global_c+.73*loc),
                     ('shrink',.25*global_c+.28*dg+.27*loc+.20*M)]:
        W,h=lower(.85*dev+eye)
        z=eye-W.expand(-1,40,5,-1,-1)[idx,g]
        w=.5*(trial.mT@z@trial).squeeze(-1).squeeze(-1)-h.expand(-1,40,5)[idx,g]
        out[name]=ctr(w)
    for j,prior in enumerate([.12,.37,.81]):
        # One common scale for all the derivative components, label-specific normalization.
        row=(basis[idx,g]@obs.flatten(-2)[...,None])
        M0,H=lower(gram+(1./prior**2)*eye)
        out['norm'+str(j)]=ctr(.5*(row.mT@M0[idx,g]@row).squeeze(-1).squeeze(-1)-H[idx,g])
    return out
def patchres(z,r,g,idx,oracle=False):
    # Whether coherent channel amplitude fluctuates along an entire epoch or only near the time of the event.
    b,_,_,_,c,k=r.shape
    C=(r@r.mT).sum(1)/(16.*k)
    eye=t.eye(c,device=r.device)
    G=C.mean((1,2),keepdims=True)
    D=C.mean(1,keepdims=True)
    A=C.mean(2,keepdims=True)
    out={}
    for key,R in [('base',G),('pos',.8*D+.2*G),('patch',.8*A+.2*G),('full',.25*G+.35*D+.25*A+.15*C)]:
        W,h=lower(R+.05*eye)
        resid=z@z.mT
        ll=.5*(resid*(eye-W.expand(-1,40,5,-1,-1)[idx,g])).sum((-1,-2))-k*h.expand(-1,40,5)[idx,g]
        out[key]=ctr(ll)
    return out
def probe(s,raw,old,p):
    rows=[];old=ref(s)
    for blocks in [[1,4,6,9,12,14,17]]:
        for j in [0,1]:
            fit=fullfit(raw,blocks,j)
            for ms in [20,40,80,120,180,260,380,500]:
                x,k,ix,g,v,obs,r,base=prep(fit,raw,ms,p[ms//20-1])
                h=patchres(obs,r,g,ix)
                for key,reg in hypotheses(v).items():
                    for name,u in covbank(reg,obs,r,ix,g).items():h[key+'_'+name]=u
                update(rows,s,ms,blocks,old,h,j,(.035,.08,.15,.3),True)
            del fit
    return rows
if __name__=='__main__':
    with t.inference_mode():run_probes(probe,'random')
