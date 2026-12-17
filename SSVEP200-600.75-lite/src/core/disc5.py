"""Shrink discriminative template updates towards a transfer model fitted only to calibration epochs."""
from conditional5 import *
def filt(H,lam):
    x=(H-H.mean(0,keepdims=True)).flatten(0,1)
    G=x.mT@x
    scale=G[:6,:6].diagonal().mean()
    L=t.linalg.cholesky(G+lam*scale*t.eye(len(G),device=G.device))
    return t.linalg.solve_triangular(L,x.mT,upper=False)
def project(a,W):
    m,g,d,c,k=a.shape
    erp=a.mean(1,keepdims=True)
    v=(a-erp).permute(0,1,4,2,3).reshape(m,40*k,5*c)
    return (W.mT@(W@v)).reshape(m,40,k,5,c).permute(0,1,3,4,2)+.62*smooth_erp(erp)
def train_effect(r,mu,d,target,W,mode='uniform',rho=.56,beta=.36,nsteps=6):
    # 17 records of each of the five directions. Never apply this function to a query.
    b,num,g,ni,c,k=r.shape
    y=t.eye(5,device=r.device)[None,None,None]
    obs=r+mu[:,None]
    look=list(range(19,k,18))+[k]
    raw=d;d0=d
    outputs={}
    for step in range(nsteps):
        grad=t.zeros_like(d)
        for end in look:
            q=obs[...,:end].flatten(-2)
            tpl=d[...,:end].flatten(-2)
            ref=d0[...,:end].flatten(-2)
            z=q@tpl[:,None].mT-.5*(ref*tpl).sum(-1)[:,None,:,None,:]
            if mode=='fisher':
                x=r[...,:end].flatten(-2)
                H=x@tpl[:,None].mT
                v=-((H.mT@x).sum(1)/80.-tpl)
            else:
                mask=(rho*z).softmax(-1)
                m=y-mask
                if mode=='hinge':m=m*(1.-(mask*y).sum(-1,keepdims=True))
                if mode=='easy':m=m*(.2+.8*(mask*y).sum(-1,keepdims=True))
                if mode=='res':q=r[...,:end].flatten(-2)
                v=(m.mT@q).mean(1)
                if mode=='sim':
                    # Also average over every direction with a common empirical noise distribution.
                    xr=r[...,:end].flatten(-2)
                    head=xr@tpl[:,None].mT
                    pre=ref@tpl.mT-.5*(ref*tpl).sum(-1)[:,:,None,:]
                    delta=y[:,:,:,None]-(rho*(head[:,:,:,:,None,:]+pre[:,None,:,None])).softmax(-1)
                    v=(delta.mean(3).mean(1).mT@ref)+((delta.mean(4).mT@xr).sum(1)/85.)
            grad[...,:end]+=v.view(b,40,5,c,end)
        grad=project(grad,W)/len(look)
        grad=grad-grad.mean(2,keepdims=True)
        d=.58*d+.42*(d0+beta*grad)
        if step in [0,nsteps-1]:outputs[step]=d-d0
    return outputs
def probe(s,x,old,p):
    old=ref(s);rows=[]
    blocks=[0,4,7,10,13,16]
    model,U,ct,d,alt,rr,extra,base,r=fullfit(x,blocks,0)
    H=regressor(model['limit'],model['dt'],'many')
    items={}
    for lam in [.003,.055]:
        W=filt(H,lam)
        for mode in ['uniform','res','fisher','sim','easy','hinge']:
            for rho in ([.21,.55] if mode in ['uniform','sim','res'] else [.55]):
                v=train_effect(r,base[:,:,None]+rr-ct[:,:,None],d,None,W,mode,rho,beta=.60,nsteps=4)
                for l,q in v.items():items[f'{mode}_{rho}_{lam}_{l}']=q
    for ms in [20,40,80,120,180,260,380,500]:
        a=U[:,None]@capture(model,x,35+ms//4)
        k=a.size(-1)
        g=p[ms//20-1,blocks]
        ix=t.arange(len(a),device=x.device)[:,None]
        obs=a-ct[...,:k][ix,g]
        h={}
        for key,delta in items.items():
            w=delta[...,:k][ix,g]
            z=(w*obs[:,:,None]).sum((-1,-2))
            bias=.5*(w*d[...,:k][ix,g]).sum((-1,-2))
            h[key]=ctr(z-bias)
            h[key+'_flip']=-h[key]
        update(rows,s,ms,blocks,old,h,0,(.024,.063,.12,.22),True)
    return rows
if __name__=='__main__':
    with t.inference_mode():run_probes(probe,'disc')
