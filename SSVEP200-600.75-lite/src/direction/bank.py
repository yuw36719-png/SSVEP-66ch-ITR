"""Stimulus-aligned transfer of direction contrasts. The only query key is the patch selected by the original decoder."""
from pathlib import Path
import json,os,sys,time
import numpy as np
import pandas as pd
import signal_bank as sb
from study import F,PH,op,eeg,ID,G,D,sha,metrics,bits
import torch as t
t.set_num_threads(1)
t.backends.cuda.matmul.allow_tf32=False
ROOT=Path(__file__).resolve().parent
B=sb.R
MS=sb.MS
device='cuda'
def tensor(a):
    return t.as_tensor(a,dtype=t.float32,device=device)
def guard():
    from portable import approved
    return approved(__file__)
def old(s):
    path=B/('validation' if s<6 else 'results')/f'phys_logic_{s}.npz'
    return np.load(path)['pred'].mean(0)
def frames(ms,mode):
    n=35+int(ms)//4
    time=np.arange(n)/250
    def basis(ids,nh,lag=.125):
        theta=(2*np.pi*F[ids,None]*(time-lag)+PH[ids,None])[:,:,None]*np.arange(1,nh+1)
        ramp=np.clip((time-.064)/.092,0,1)
        w=np.stack([np.cos(theta),np.sin(theta)],3).reshape(40,n,-1)
        return w*ramp[None,:,None]
    g=np.arange(40)
    def around(off,valid,nh):
        return basis((g+off).clip(0,39),nh)*valid[:,None,None]
    if mode=='low':
        # Coarse, low-frequency transients with zero DC response.
        a=np.cos(np.pi*(time[:,None]+.002)*250/n*np.arange(1,8))
        a=np.broadcast_to(a/np.sqrt(n*.5),(40,n,7)).copy()
        return tensor(a)
    if mode=='rich':w=basis(g,5)
    if mode=='side':
        right=around(1,g%8!=7,2);left=around(-1,g%8!=0,2)
        down=around(8,g<32,2);up=around(-8,g>=8,2)
        w=np.concatenate([basis(g,3),right-left,down-up],2)
    if mode=='transient':
        w=basis(g,3)
        w=np.concatenate([w,w*np.tanh((time[None,:,None]-.211)/.050)],2)
    # Fit filtered basis; keep phase orientation through the symmetric polar factor.
    w=((w-w[:,:1]).transpose(0,2,1)@op.temporal(int(ms)//4,0)).transpose(0,2,1)
    ev,V=np.linalg.eigh(w.transpose(0,2,1)@w)
    return tensor((w@V/np.sqrt(ev[:,None].clip(0)+.8))@V.transpose(0,2,1))
def normalize(k):
    return k/k.sum(1,keepdims=True)
def kernels():
    g=np.arange(40)
    f=F[:,None]-F[None]
    r=g//8;c=g%8
    space=(r[:,None]-r[None])**2+(c[:,None]-c[None])**2
    f1=np.exp(-.5*(f/.95)**2)
    room=np.exp(-.5*space/2)
    off=1-np.eye(40)
    return tensor(np.stack([np.eye(40),normalize(f1*off),normalize(off),normalize(room*off)]))
def ridge(a,b):
    return a+t.diag_embed((b*a.diagonal(dim1=-1,dim2=-2).mean(-1,keepdim=True)).expand(*a.shape[:-1]))
def geometry(tr,te,patch,weights,mode):
    # Training moments are summed with the outer block's weight set to zero.
    m,n,c,k=tr.shape; dim=c*k
    rows=len(weights)
    mean=(weights@tr.flatten(1)).reshape(rows,n,c,k)
    first=mean.flatten(2)
    second=(weights@(tr.flatten(2).mT@tr.flatten(2)).flatten(1)).reshape(rows,dim,dim)
    cov=(second-first.mT@first)/(n*(16/17))
    spatial=cov.reshape(rows,c,k,c,k).diagonal(dim1=2,dim2=4).mean(-1)
    L=t.linalg.cholesky(t.linalg.inv(ridge(spatial,.014)))
    a=t.kron(L.contiguous(),t.eye(k,device=L.device))
    var=a.mT@cov@a
    V=t.linalg.inv(ridge(var,.38 if mode!='low' else .24))
    cls=(L.mT[:,None]@mean).reshape(rows,40,5,dim)
    center=cls.mean(2)
    residual=cls-center[:,:,None]
    idx=t.arange(rows,device=tr.device)[:,None]
    obs=(L.mT[:,None]@te).flatten(2)
    x=obs-center[idx,patch]
    features=[]
    for j,wm in enumerate(kernels()):
        if (mode=='low' and j==1) or (mode=='transient' and j==3):continue
        delta=(wm@residual.flatten(2)).reshape_as(residual)
        coef=(delta.flatten(1,2)@V).reshape_as(delta)
        raw=(x[:,:,None]*coef[idx,patch]).sum(-1)
        bias=(delta*coef).sum(-1)[idx,patch]*.5
        features.append(raw-bias)
        if j==0 or (j==1 and mode=='rich'):features.append(bias)
        if mode=='rich' and j in (0,1,2):
            harmonic=(x[:,:,None]*coef[idx,patch]).reshape(rows,n,5,c,5,2).sum((3,5))
            features.extend([harmonic[:,:,:,0],harmonic[:,:,:,1],harmonic[:,:,:,2:].sum(-1)])
            # Trial's evidence in the direction-dependent center/periphery and axis-difference subspaces.
            axis=tensor([[1.,0,-1,0,0],[0,1,0,-1,0],[.5,-.5,.5,-.5,0],[-.25,-.25,-.25,-.25,1]])
            vec=axis@delta
            filt=axis@coef
            scale=(vec*filt).sum(-1).clamp_min(.01).sqrt()
            signed=(raw@axis.T)/scale[idx,patch]
            # Squared amplitude in both opponent channels is meaningful even if their sign is uncertain.
            a,b,d,e=signed.unbind(-1)
            features.append(t.stack([a,b,-a,-b,e],-1))
            features.append(t.stack([a.abs(),b.abs(),a.abs(),b.abs(),d.abs()],-1))
        if j==0 and mode=='rich':
            y=(x@V*x).sum(-1).clamp_min(.1)
            center0=center[idx,patch]
            features.append((y/dim).unsqueeze(-1).expand(-1,-1,5))
            features.append(((x@V*center0).sum(-1)/((center0@V*center0).sum(-1).clamp_min(.1).sqrt())).unsqueeze(-1).expand(-1,-1,5))
    return t.stack(features,-1)
def project(a,p,ms,mode):
    if mode=='low':q=a
    else:q=(a-a[...,:1])@tensor(op.temporal(int(ms)//4,0))
    h=frames(ms,mode)
    return q@h[t.arange(200,device=device)//5],q@h[p]
@t.inference_mode()
def extract(s):
    if s>=6:guard()
    out=ROOT/f'cache/new{s:02}.npy'
    if out.exists():return
    begin=time.time();a=tensor(eeg(s))
    p=t.as_tensor(np.load(B/f'cache/S{s:02}.npz')['patch'].astype('int64'),device=device).reshape(25,18,200)
    weights=(1-t.eye(18,device=device))/17
    vals=[]
    for i,ms in enumerate(MS):
        raw=a[...,:35+int(ms)//4]
        feat=[]
        for mode in ['rich','side','transient','low']:
            tr,te=project(raw,p[i],ms,mode)
            feat.append(geometry(tr,te,p[i],weights,mode))
        v=t.cat(feat,3).reshape(3600,5,-1).cpu().numpy()
        vals.append(v)
    vals=np.stack(vals);assert np.isfinite(vals).all()
    tmp=out.with_suffix('.part.npy');np.save(tmp,vals);tmp.replace(out)
    print(s,'features',vals.shape,'seconds',round(time.time()-begin,2),'peak GB',round(t.cuda.max_memory_allocated()/1e9,3),flush=True)
if __name__=='__main__':
    sb.lockcheck()
    for s in map(int,sys.argv[1:]):extract(s)
