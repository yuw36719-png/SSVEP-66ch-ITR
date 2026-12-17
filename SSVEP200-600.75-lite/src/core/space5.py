"""Integrate a latent trial-specific precision inferred from the observed prefix, using no other query."""
from screen5 import *
def matrix(res,lam):
    # Consume normalized residuals [batch,n,dir,channel,time].
    k=res.size(-1);c=res.size(-2)
    raw=res@res.mT
    eye=t.eye(c,device=res.device)
    u=t.linalg.cholesky(raw+(lam*k)*eye)
    return ctr(-(k*(1.+lam)+c+1.)*u.diagonal(dim1=-2,dim2=-1).log().sum(-1))
def batch(res,lam,n):
    k=res.size(-1)
    # Use equal-sized non-overlapping chunks including the current end. Avoid a last very short slice.
    l=max(1,(k+n//2)//n)
    return sum(matrix(v,lam) for v in t.tensor_split(res,l,dim=-1))
def gather(fit,x,ms,patch):
    model,U,ct,d,alt,rr,extra,base=fit[:8]
    q=capture(model,x,35+ms//4)
    a=U[:,None]@q
    k=a.size(-1)
    ix=t.arange(len(a),device=x.device)[:,None];g=patch[model['blocks']]
    v=ct[:,:,None,...,:k]+d[...,:k]
    obs=a[:,:,None]-v[ix,g]
    lda=ctr(-.5*power(obs))
    return q,ix,g,obs,lda
def subspace_fit(x,blocks,opt):
    model=gen(x,blocks,opt)
    U,ct,d,alt,rr,extra,base=train_components(model,opt)
    V=spatial_filter(model,from_core(model),66,frac=.94)
    V=V[:,:-U.size(1)]
    m=V[:,None]@model['m']
    m=m.reshape(len(m),40,5,V.size(1),-1).mean(2)
    return model,U,ct,d,alt,rr,extra,base,V,m
def spatial(fit,x,ms,patch):
    q,ix,g,obs,lda=gather(fit,x,ms,patch)
    V,m=fit[-2:]
    unused=(V[:,None]@q)-m[...,:q.size(-1)][ix,g]
    z={}
    for add in [0,5,17,55,-12]:
        if add:
            y=unused[...,-add:,:] if add>0 else unused[...,:-add,:]
            r=t.cat([obs,y.unsqueeze(2).expand(-1,-1,5,-1,-1)],3)
        else:r=obs
        for reg in [.45,1.5,4.]:
            z[f'aux{add}_{reg}']=matrix(r,reg)-lda
        if add in [0,5,17]:
            z[f'batch{add}']=batch(r,1.35,25)-lda
    # Temporal adjacency when the covariance changes. Operate only on observed differences.
    for l in [1,3,7,12]:
        if obs.size(-1)<=l:continue
        for off in [[0,l],[0,l,2*l]] if obs.size(-1)>2*l else [[0,l]]:
            size=obs.size(-1)-off[-1]
            r=t.cat([obs[...,i:i+size] for i in off],-2)
            base=ctr(-.5*power(r))
            for reg in [.7,2.2]:
                z[f'lag{l}_{len(off)}_{reg}']=(matrix(r,reg)-base)/len(off)
    return z
def screen(s,x,old,p):
    rows=[];blocks=[0,3,6,9,12,15,17]
    fit=subspace_fit(x,blocks,ARSET[0])
    for ms in [40,80,100,140,180,220,280,360]:
        out=spatial(fit,x,ms,p[ms//20-1])
        compare(rows,s,ms,blocks,old,out,0,(.07,.14,.22,.35))
    return rows
if __name__=='__main__':run(screen,'mx')
