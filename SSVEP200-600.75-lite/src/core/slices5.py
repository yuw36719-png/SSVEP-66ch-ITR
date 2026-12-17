"""Causal sub-epoch features. No filtering across test prefixes or across queries.
A direction is a candidate relative to a hypothesized patch. Training may condition on the known patch.
"""
from arbank5 import *
from torch import nn
from torch.nn import functional as fn
def signals(s):return C/f'cache/short{s:02}.npz'
def collect(model,opt,x,blocks):
    U,c,d,a,rr,extra,base=train_components(model,opt)
    # The training filter can see complete calibration epochs. Query uses raw, one-step differences,
    # with no whole-trial clipping. A separate online normalizer is applied to the innovations.
    W=U@model['W']
    q=W[:,None]@stacked(shifted(x[blocks],'d1',160),model['times'])
    return q,c,d,a,rr,extra,base
@t.inference_mode()
def extract_signal(s):
    guard5(s)
    tic=time.time();t.backends.cuda.matmul.allow_tf32=False
    if signals(s).exists():return
    x=gpu(eeg(s))
    seq=[];opt=dict(kind='r1',reg=.00025,order=20,rank=12,basis='many',lam=.007)
    for blocks in [list(range(9)),list(range(9,18))]:
        model=gen(x,blocks,opt)
        seq.append(collect(model,opt,x,blocks))
    data={k:t.cat(v).cpu().numpy() for k,v in zip(['q','c','d','a','rr','extra','base'],zip(*seq))}
    assert data['q'].shape==(18,200,12,140)
    save_npz(signals(s),**data)
    print('slices',s,round(time.time()-tic,1),flush=True)
def index_pairs(s,train):
    if train:
        assert s<=5
        return np.column_stack((A,Y//5)),None
    g=old_data(s,['patch'])[0].astype(int)
    pairs=np.column_stack((np.tile(A,len(g)),g.ravel()))
    unique,ids=np.unique(pairs,axis=0,return_inverse=True)
    ids=ids.reshape(g.shape)
    assert np.array_equal(unique[ids,1],g) and np.array_equal(unique[ids,0],np.broadcast_to(A,g.shape))
    return unique,ids
def tensors(s):
    with np.load(signals(s)) as f:return [gpu(f[k]) for k in ['q','c','d','a','rr','extra','base']]
def chunks(z,n):return z.reshape(*z.shape[:-1],n,5).sum(-1)
def rel(z):return z-z.mean(1,keepdims=True)
def derivative(tpl):
    prev=t.cat((tpl[...,:1],tpl[...,:-1]),-1)
    fut=t.cat((tpl[...,1:],tpl[...,-1:]),-1)
    return .5*(fut-prev),.5*(fut+prev)-tpl
def windows(q,c,d,a,rr,extra,bc,ix,k0):
    # q may be cut off, templates can extend to the calibration horizon.
    b=ix//200;n=q.size(-1)//5;k=n*5
    y=q[b,ix%200,None,...,:k]
    base=c[b,k0,None];tpl=d[b,k0]
    d1,d2=derivative(tpl)
    c1,c2=derivative(base)
    base=base[...,:k];u=tpl[...,:k]
    obs=y-base
    def dot(v,w):return chunks((v*w).sum(-2),n)
    bias=dot(u,u)
    cross=dot(obs,u)
    lead=rel(cross-.5*bias)
    rawpower=obs.square().mean(-2)
    weight=(.52+.48*rawpower).reciprocal().clamp(.12,1.65)
    clamp=dot(obs*weight[:,:,None,:],u)-.5*dot(u*weight[:,:,None,:],u)
    sc=dot(base,base);ov=dot(base,u);gain=dot(obs,base)
    pe=dot(obs,obs)/60.
    def score(d):
        v=d[...,:k];return rel(dot(obs,v)-.5*dot(v,v))
    score_alt=score(a[b,k0])
    score_raw=score(rr[b,k0])
    score_extra=score(extra[b,k0])
    # Innovation increments, local derivatives and a robust alternative.
    inc=[lead,rel(clamp),bias,cross,dot(obs,d1[...,:k]),dot(obs,d2[...,:k]),
        dot(u,c1[...,:k]),ov,score_alt,score_raw,score_extra,
        dot(obs,(base-bc[b,k0,None,...,:k])+u),
        chunks((obs*u).abs().sum(-2),n),chunks((obs*u).square().sum(-2),n)]
    u0=(obs*u).reshape(len(ix),5,u.size(-2),n,5).sum(-1)
    u1=(u*u).reshape(len(ix),5,u.size(-2),n,5).sum(-1)
    inc.extend([u0[:,:,-3:].sum(2),u1[:,:,-3:].sum(2),u0[:,:,:5].sum(2),u1[:,:,:5].sum(2)])
    # Four other same-stimulus directions remain alternatives irrespective of their ranks.
    center=u[:,4:5];opp=u[:,[2,3,0,1,4]]
    for v in [u-center,u-opp]:
        inc.extend([dot(v,v),dot(obs,v)])
    shared=[sc,gain,pe,dot(obs,c1[...,:k]),dot(obs,c2[...,:k]),
       rawpower.reshape(-1,1,n,5).amax(-1),dot(y,y)/60.,dot(base,c1[...,:k])]
    seq=t.stack(inc+[x.expand(-1,5,-1) for x in shared],-1)
    history=t.cumsum(seq,dim=2)
    steps=t.arange(1,n+1,device=y.device,dtype=t.float32)
    cs=history/(1.+steps)[None,None,:,None].sqrt()
    align=rel(lead.cumsum(-1)-gain.cumsum(-1)*ov.cumsum(-1)/(sc.cumsum(-1)+8.))
    z=lead.cumsum(-1)
    other=t.stack([z,align,z/(1.+bias.cumsum(-1)).sqrt(),rel(clamp.cumsum(-1)),rel(score_alt.cumsum(-1))],3)
    age=(steps-12.)/12.
    features=t.cat([t.asinh(seq),t.asinh(cs),t.asinh(other/3.),
                    age[None,None,:,None].expand(len(ix),5,-1,-1)],-1)
    prior=(.39*z+.15*align)
    return features.permute(0,2,1,3).contiguous(),prior.transpose(1,2).contiguous()
@t.inference_mode()
def material(s,train):
    guard5(s)
    seq=tensors(s)
    pairs,ids=index_pairs(s,train)
    data=[]
    for i0 in range(0,len(pairs),440):
        ix,g=t.as_tensor(pairs[i0:i0+440],device='cuda').mT
        data.append(windows(*seq,ix,g))
    a,z=[t.cat(q) for q in zip(*data)]
    assert t.isfinite(a).all() and t.isfinite(z).all()
    if not train:
        ix,g=t.as_tensor(pairs[:19],device='cuda').mT
        xx,zz=windows(seq[0][...,:55],*seq[1:],ix,g)
        t.testing.assert_close(xx,a[:19,:11],atol=.0002,rtol=.0002)
    return a,z,ids
if __name__=='__main__':
    for sid in map(int,sys.argv[1:]):
        extract_signal(sid)
        q,z,h=material(sid,False)
        print(sid,q.shape,z.shape,h.shape,flush=True)
