"""Evidential features from a causal sensor-innovation transform trained solely on each calibration set."""
from multi5 import *
ARSET=[
  dict(kind='r1',reg=.00025,order=22,rank=11,basis='many',lam=.007),
  dict(kind='d1',reg=.00022,order=30,rank=10,basis='retina',lam=.0045),
  dict(kind='r1',reg=.00006,order=14,rank=15,basis='many',lam=.003)]
def guard5(s):
    from portable import approved
    return approved(__file__)
def train_components(model,opt):
    m=model['m'];b=len(m);off=model['dt'];n=m.size(-1)+off
    c=from_core(model);rank=opt['rank'];U=spatial_filter(model,c,rank,frac=.94)
    raw=(U[:,None]@m).reshape(b,40,5,rank,-1)
    base=raw.mean(2)
    x=regressor(n,off,opt['basis'])
    z=regression(x,raw,opt['lam'],0.)
    ct,d=axes_decomposition(z,order='damped',strength=.61)
    center=base+.16*(ct-base)
    alt=regression(regressor(n,off,'retina'),raw,.004,1.3)
    ac,ad=axes_decomposition(alt,order='normal',strength=.56)
    sr=raw-base[:,:,None]
    v=U[:,None,None]@c
    _,extra=axes_decomposition(v,order='normal')
    return U,center,d,ad,sr,extra,base
def ctr(q):return q-q.mean(-1,keepdims=True)
def power(u):return (u*u).sum((-1,-2))
def links(d):
    u=d.flatten(-2);G=u@u.mT
    n=G.diagonal(dim1=-1,dim2=-2)
    return (n[:,:,:,None]+n[:,:,None,:]-2*G).clamp_min(0.)
def plain(a,c,v):
    # 40 patches x 5 directions, no oracle index used.
    mu=(c[:,:,None]+v).flatten(1,2).flatten(-2)
    base=mu.mean(1,keepdim=True)
    y=a.flatten(2)-base
    u=mu-base
    return y@u.mT-.5*u.square().sum(2)[:,None]
def align(dt,unc,obs,v,scale):
    # Integrate a Gaussian distribution of the gain and the first-order time displacement.
    dev=obs-v
    xx=(v*v).sum((-1,-2))+1./(scale[0]**2)
    yy=(dt*dt).sum((-1,-2))+1./(scale[1]**2)
    xy=(dt*v).sum((-1,-2))
    rx=(v*dev).sum((-1,-2))
    ry=(dt*dev).sum((-1,-2))
    det=(xx*yy-xy*xy).clamp_min(.1)
    return ctr(.5*((rx*rx*yy+ry*ry*xx-2*rx*ry*xy)/det-t.log(det)))
def evaluate_obs(a,p,c,v,alt,raw,extra,base):
    k=a.size(-1);rank=a.size(-2);idx=t.arange(len(a),device=p.device)[:,None]
    c,v,alt,raw,extra,base=[x[...,:k] for x in (c,v,alt,raw,extra,base)]
    distances=links(v)
    full=plain(a,c,v)
    x=c[idx,p];u=v[idx,p]
    obs=a-x
    gu=power(x)
    gain=(x*obs).sum((-1,-2))/(gu+5.)
    energy=power(obs)/(rank*k)
    def read(d):
        return ctr((obs[:,:,None]*d).sum((-1,-2))-.5*power(d))
    odds=read(u)
    norm=power(u);over=(x[:,:,None]*u).sum((-1,-2))
    val=x[:,:,None]+u
    dv=t.diff(val,dim=-1,prepend=val[...,:1])
    # The displacement basis depends on the training template, not on a future test sample.
    dv=.5*(dv+t.cat([dv[...,1:],dv[...,-1:]],-1))
    jitter=align(dv,None,a[:,:,None],val,(.28,1.25))
    # Downweight high instantaneous residual power within the query.
    pertime=obs.square().mean(-2)
    peraxis=obs.square().mean(-1)
    common=obs[:,:,None]*u-.5*u.square()
    robust=ctr((common/(.65+.35*pertime[:,:,None,None,:])).sum((-1,-2)))
    ch=ctr((common/(.58+.42*peraxis[:,:,None,:,None])).sum((-1,-2)))
    radial=ctr(odds-gain[:,:,None]*over)
    denom=power(val).clamp_min(.001).sqrt()
    match=ctr((val*a[:,:,None]).sum((-1,-2))/denom)
    delta=read(alt[idx,p])
    difference=((x-base[idx,p])[:,:,None]*u).sum((-1,-2))
    unit=(u*obs[:,:,None]).sum((-1,-2))/norm.clamp_min(.16).sqrt()
    direction=[odds,delta,read(extra[idx,p]),read(raw[idx,p]),radial,robust,ch,
         ctr(odds+jitter),match,unit,norm,over/gu[:,:,None].clamp_min(.1).sqrt(),difference]
    layer=full.reshape(len(a),a.size(1),40,5)
    group=layer.amax(3)
    other=group.masked_fill(t.arange(40,device=p.device)==p[:,:,None],-t.inf).amax(2)
    common=[energy,peraxis.max(-1).values,pertime.max(-1).values,gain,gu,
            group.gather(2,p[...,None]).squeeze(-1)-other,group.gather(2,p[...,None]).squeeze(-1),group.std(2),odds.max(2).values,
            (pertime[:,:,-min(8,k):].mean(-1)),(obs.mean(-1).square().mean(-1))]
    return t.stack(direction,-1),t.stack(common,-1),full,distances
def build_one(raw,patch,blocks,opt):
    model=gen(raw,blocks,opt)
    U,*args=train_components(model,opt)
    out=[]
    for i,ms in enumerate(MS):
        q=capture(model,raw,35+int(ms)//4)
        a=U[:,None]@q
        out.append(evaluate_obs(a,patch[i,blocks],*args))
    return [t.stack(g) for g in zip(*out)]
def path(s,cfg):
    return C/f'cache/innov_{s:02}_{cfg}.npz'
@t.inference_mode()
def extract(s):
    guard5(s)
    t.backends.cuda.matmul.allow_tf32=False
    tic=time.time()
    raw=gpu(eeg(s));p=t.as_tensor(old_data(s,['patch'])[0].astype('int64').reshape(25,18,200),device='cuda')
    for j,opt in enumerate(ARSET):
        dest=path(s,j)
        if dest.exists():continue
        out=[]
        for blocks in [list(range(9)),list(range(9,18))]:out.append(build_one(raw,p,blocks,opt))
        d,c,f,g=[t.cat(x,dim=1) for x in zip(*out)]
        assert all(t.isfinite(x).all() for x in [d,c,f,g])
        save_npz(dest,d=d.flatten(1,2).cpu().numpy(),c=c.flatten(1,2).cpu().numpy(),full=f.flatten(1,2).cpu().numpy(),dist=g.cpu().numpy())
        print('signals',s,j,round(time.time()-tic,1),'s',round(t.cuda.max_memory_allocated()*1e-9,1),'GB',flush=True)
        del out,d,c,f,g
if __name__=='__main__':
    for sid in map(int,sys.argv[1:]):extract(sid)
