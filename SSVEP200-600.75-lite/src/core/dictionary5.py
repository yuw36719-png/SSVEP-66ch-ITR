"""Extend the physical harmonic dictionary by independent measurements of the 40 evoked responses.
Compare personal, cross-participant and scrambled sources, including conditional direction terms.
"""
from donate5 import *
def delayed(X,seq):
    # Linear, non-circular convolution within a single training template. shape [B,40,time,features].
    parts=[]
    for lag in seq:
        z=t.roll(X,lag,2)
        if lag>0:z[:,:,:lag]=0
        if lag<0:z[:,:,lag:]=0
        parts.append(z)
    return t.cat(parts,3)
def corpus(s,fit,kind,rank=4):
    model,U,ct,d,alt,rr,extra,base=fit[:8]
    Y=others(s,'smooth',rank)
    C0=others(s,'center',rank)
    # All donors were estimated from 22-lag innovations. Clip their templates to the recipient grid.
    off=model['dt']-ARSET[0]['order']
    def cut(x):
        if off>=0:return x[...,off:,:]
        return t.nn.functional.pad(x,(0,0,-off,0))
    Y=cut(Y);C0=cut(C0)
    if kind=='solo':X=base[:,:,-rank:].mT
    if kind=='allsolo':
        x=model['m'].reshape(len(base),40,5,66,-1).mean(2)
        v=x.flatten(-2)
        sig=(x@x.mT).sum(1)
        w=t.linalg.eigh(sig)[1][:,:,-rank:]
        X=x.mT@w[:,None]
    if kind in ('base','full','half','near','scramble','own'):
        e=Y.permute(0,2,1,3).flatten(-2)
        c=C0[:,0]
        if kind=='base':X=c[None]
        elif kind=='half':X=e[None]
        else:
            X=t.cat([c,e],-1)[None]
            if kind=='scramble':X=X[:,np.random.default_rng(219).permutation(40)]
            elif kind=='own':X=t.cat([X.expand(len(base),-1,-1,-1),base[:,:,-rank:].mT],-1)
            elif kind=='near':
                ii=np.arange(40)
                cxy=t.cat([t.where(t.as_tensor(keep,device=x.device)[:,None,None],x[(ii+k).clip(0,39)],0.)
                   for x in [c] for k,keep in [(-8,ii>=8),(8,ii<32),(-1,ii%8!=0),(1,ii%8!=7)]],-1)
                X=t.cat([X,.50*cxy[None]],-1)
    return X-X.mean(1,keepdim=True)
def ridge_map(X,m,lam):
    b,g,d,c,k=m.shape
    z=X.flatten(1,2)
    gram=z.mT@z
    eye=t.eye(gram.size(-1),device=z.device)
    L=t.linalg.cholesky(ridge(gram,lam))
    yy=m.permute(0,1,4,2,3).reshape(b,g*k,d*c)
    out=z@t.cholesky_solve(z.mT@yy,L)
    return out.view(b,g,k,d,c).permute(0,1,3,4,2)
def tpl(s,fit,kind,rank,lags,lam):
    model,U,ct,d,alt,rr,extra,base=fit[:8]
    X=delayed(corpus(s,fit,kind,rank),lags)
    f=regressor(model['limit'],model['dt'],'many')
    y=ridge_map(X,t.cat([rr,rr-d],2),lam)
    v,w=y.chunk(2,2)
    sm=regression(f,v,.007)
    _,z=axes_decomposition(sm,order='damped',strength=.61)
    return dict(res=v-z,project=w,align=v-d,pri=z-d,noise=v-sm)
def options():
    for name in ['solo','allsolo','full','base','half','near','own','scramble']:
        for rank in ([5,10] if name in ['solo','allsolo','full'] else [4]):
            for k in ([2,6,10] if name in ['allsolo','solo','base'] else [2,4]):
                for l in [.22,.96]:
                    yield name,rank,k,l
def screen(s,x,old,p):
    rows=[];blocks=[0,2,5,7,10,13,16,17]
    fit=subspace_fit_aux(x,blocks,0)
    model,U,ct,d,alt,rr,extra,base=fit[:8]
    times=[40,60,80,100,140,180,220,260,320,420];inputs=[]
    for ms in times:
        q=U[:,None]@capture(model,x,35+ms//4)
        k=q.size(-1);ix=t.arange(len(blocks),device=x.device)[:,None];g=p[ms//20-1,blocks]
        obs=q[:,:,None]-(ct[:,:,None,...,:k]+d[...,:k])[ix,g]
        inputs.append([ms,k,ix,g,obs])
    bank={}
    configs=list(options())
    for i,(kind,rank,k1,lam) in enumerate(configs):
        out=tpl(s,fit,kind,rank,list(range(-k1,k1+1,2)),lam)
        for tag,delta in out.items():bank[f'{tag}_{kind}_{rank}_{k1}_{lam}']=delta
        if len(bank)<45 and i+1<len(configs):continue
        for ms,k,ix,g,obs in inputs:
            z={name:ctr((tpl[...,:k][ix,g]*obs).sum((-1,-2))) for name,tpl in bank.items()}
            compare(rows,s,ms,blocks,old,z,0,(-.14,.06,.13,.24,.4))
        bank={}
    return rows
def subspace_fit_aux(x,blocks,j):
    model=gen(x,blocks,ARSET[j])
    return model,*train_components(model,ARSET[j])
if __name__=='__main__':run(screen,'dict')
