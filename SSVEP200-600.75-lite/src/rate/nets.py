"""Cross-fitted score calibration with independent outer and inner donor groups."""
from core import *
from torch import nn
from torch.nn import functional as fn
from itertools import combinations
t.backends.cuda.matmul.allow_tf32=True
SEEDS=(39,83)
ALL=(1,2,3,4,5)
def lag1(x,p):
    y=np.zeros_like(x)
    y[1:]=x[:-1]*(p[1:]==p[:-1]).reshape(*p[1:].shape,*([1]*(x.ndim-2)))
    return y
def metrics_for_patch(g,p):
    gap=np.where(np.arange(40)==p[...,None],-np.inf,g)
    alt=gap.max(-1);main=take(g,p)
    scale=g.std(-1).clip(1.e-4)
    return [np.arcsinh((main-alt)/4),(main-alt)/scale,(main-g.mean(-1))/scale,np.log(scale)]
def features(s):
    guard(s)
    # Original instantaneous features, two prior proof banks. No donor-trained posterior is fed to the net.
    c,d,z,p=old_data(s,['c','d','z','patch'])
    p=p.astype(int)
    c=np.concatenate([c,(p[...,None]//8-2)/2,(p[...,None]%8-3.5)/4,np.sin(PH[p])[...,None],np.cos(PH[p])[...,None]],2)
    a=np.load(OLD/f'cache/phys{s:02}.npy')[...,[0,1,2,3,4,5,6,7,8,10,11]]
    b=np.arcsinh(np.load(PRE/f'cache/new{s:02}.npy')/3)
    d=np.concatenate([d,np.arcsinh(a/3),b,lag1(b,p)],3)
    enc=np.load(ROOT/f'cache/encoder{s:02}.npy')
    with np.load(ROOT/f'cache/res{s:02}.npz') as f:
        v=f['v'];g=f['full'].reshape(25,3600,40,5);dist=f['dist'].clip(0)
    block=np.arange(3600)//200
    index=np.arange(25)[:,None]
    gg=g[index,A,p]
    vals=metrics_for_patch(g.mean(3),p)+metrics_for_patch(g.max(3),p)
    vals.extend([np.arcsinh(gg.std(2)/4),np.arcsinh(v[:,:,:,9].mean(2)),np.arcsinh(v[:,:,:,26].mean(2))])
    # Same- and future-length template geometry from calibration ONLY.
    geo=[]
    for shift in [0,4,12]:
        t0=np.minimum(index+shift,24)
        h=dist[t0,block,p]
        geo.extend([h.mean(-1),h[...,4],h[...,np.arange(5),[2,3,0,1,4]],(h+1.e4*np.eye(5)).min(-1)])
        vals.append(np.log(h.mean((-1,-2)).clip(.05)))
    dd=np.stack(geo,-1)
    f0=np.concatenate([np.arcsinh(enc[...,:16]*1.6),np.arcsinh(enc[...,16:]/4)],-1)
    f1=np.arcsinh(v/5)
    f2=np.concatenate([np.log1p(dd),np.arcsinh(center(gg)[...,None]/4)],3)
    ss=v[...,[1,7,10,11,15,18,24,27,28,32,35,41]]
    lag=np.arcsinh(lag1(ss,p)/5)
    ext=np.concatenate([f0,f1,f2,lag],3)
    c=np.concatenate([c,np.stack(vals,2)],2)
    # Provide a lightly scaled uncalibrated matching signal as an input skip.
    skip=np.stack([z,np.clip(v[...,[1,7,10,11,18,24,27,28,35,41]].mean(-1),-35,35)],3)
    d=np.concatenate([d,ext],3)
    assert d.shape==(25,3600,5,220) and c.shape==(25,3600,50)
    return [gpu(np.ascontiguousarray(x.reshape(-1,*x.shape[2:]),dtype='f')) for x in (c,d,skip,p)]
def masked(c,d,skip,mode):
    cm=np.ones(c.size(-1),dtype='f');dm=np.ones(d.size(-1),dtype='f')
    if mode=='base':cm[36:]=0;dm[113:]=0
    if mode=='compact':
        dm[77:151]=0;dm[208:]=0;dm[[151+i for i in [2,4,5,6,12,13,14,16,19,21,22,23,29,30,31,33,36,38,39,40]]]=0
    if mode=='noencoder':dm[113:151]=0
    if mode=='nospat':cm[36:]=0;dm[151:]=0
    if mode=='nodct':dm[73:77]=0;dm[109:113]=0
    if mode=='only':dm[:113]=0
    scale=0 if mode in ['base','nospat'] else 1
    return c*gpu(cm),d*gpu(dm),skip*gpu([1.,scale])
def mlp(n,h,k):return nn.Sequential(nn.Linear(n,h),nn.SiLU(),nn.Linear(h,k))
class Net(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.ctx=mlp(50,32,16)
        self.enc=mlp(220+5+16,48,24)
        self.unary=nn.Linear(24,1)
        self.vote=mlp(24*3+16,32,4)
        self.good=mlp(50+16+24,28,1)
        self.register_buffer('code',t.eye(5))
        perm=t.tensor([4,0,3,2,1] if mode=='shuffled' else [0,1,2,3,4])
        self.register_buffer('perm',perm);self.register_buffer('inv',perm.argsort())
    def forward(self,c,d,s):
        ctx=self.ctx(c)
        h=self.enc(t.cat([d,ctx[:,None].expand(-1,5,-1),self.code[None].expand(len(c),-1,-1)],2))
        pooled=h.amax(1)
        shared=t.cat([ctx,h.mean(1),pooled],1)[:,None].expand(-1,5,-1)
        base=self.unary(h).squeeze(2)+s[:,:,0]/11.+.15*s[:,:,1]
        v=self.vote(t.cat([h,shared],2))+base[:,:,None]
        if self.mode=='flat':
            lp=v.mean(2).log_softmax(1)
        else:lp=circuit.reason(circuit.split_logits(v,self.perm),self.inv)
        pb=self.good(t.cat([c,ctx,pooled],1)).squeeze(1)
        return lp,pb
def norm_inputs(xs,st):
    c,d=[((x-m)/sd).clamp(-5,5) for x,(m,sd) in zip(xs[:2],st['norm'])]
    return masked(c,d,xs[2],st['mode'])
def train(banks,persons,mode,seed,epochs=13):
    t.manual_seed(seed)
    xs=[t.cat([banks[s][i] for s in persons]) for i in range(4)]
    norm=[(a.mean(0),a.std(0).clamp_min(.04)) for a in xs[:2]]
    st=dict(mode=mode,seed=seed,persons=list(persons),norm=norm)
    c,d,z=norm_inputs(xs,st)
    label=t.arange(200,device='cuda').repeat(len(c)//200);ok=(xs[3]==label//5).float()
    y=label%5
    net=Net(mode).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.003,weight_decay=.06,fused=True)
    trace=[]
    for j in range(epochs):
        if j==epochs-4:opt.param_groups[0]['lr']=.00085
        err=0.
        for ix in t.randperm(len(ok),device='cuda').split(8192):
            opt.zero_grad(set_to_none=True)
            lp,pb=net(c[ix],d[ix],z[ix])
            ll=fn.binary_cross_entropy_with_logits(pb,ok[ix])+(fn.nll_loss(lp,y[ix],reduction='none')*ok[ix]).mean()
            ll.backward()
            opt.step()
            err+=ll.detach()*len(ix)
        trace.append(float(err/len(ok)))
    st.update(model=net.state_dict(),loss=trace)
    return st
@t.inference_mode()
def infer(st,data):
    model=Net(st['mode']).cuda()
    model.load_state_dict(st['model'])
    model.eval()
    c,d,z=norm_inputs(data,st)
    outs=[]
    for a,b,e in zip(c.split(8192),d.split(8192),z.split(8192)):
        lp,pb=model(a,b,e)
        outs.append(t.cat([lp,pb[:,None].sigmoid()],1))
    result=t.cat(outs).cpu().numpy().reshape(25,-1,6)
    assert np.isfinite(result).all() and np.allclose(np.exp(result[:,:,:5]).sum(2),1.,atol=1.e-5)
    return result
def path(mode,omit,seed):
    key=''.join(str(k) for k in sorted(omit)) or '0'
    return ROOT/f'weights/{mode}_{key}_{seed}.pt'
def dest(s,mode,outer=None):
    return folder(s)/(f'{mode}_{s}.npy' if outer is None else f'{mode}_{s}_omit{outer}.npy')
def fit(modes,stage):
    start=time.time();banks={s:features(s) for s in ALL}
    sets={'dev':[(s,) for s in ALL],'pair':list(combinations(ALL,2)),'final':[()]}[stage]
    for omit in sets:
        donors=[s for s in ALL if s not in omit]
        for mode in modes:
            results={s:[] for s in omit}
            for seed in SEEDS:
                f=path(mode,omit,seed)
                if f.exists():st=t.load(f,map_location='cuda',weights_only=True)
                else:
                    if (ROOT/'lock.json').exists():raise RuntimeError('missing frozen model')
                    st=train(banks,donors,mode,seed)
                    tmp=f.with_suffix('.part')
                    t.save(st,tmp);tmp.replace(f)
                assert st['persons']==donors and st['mode']==mode and st['seed']==seed
                for s in omit:results[s].append(infer(st,banks[s]))
                print(stage,mode,omit,seed,round(st['loss'][-1],4),round(time.time()-start,1),'peak',round(t.cuda.max_memory_allocated()/1e9,2),flush=True)
            for s in omit:
                other=None if len(omit)==1 else next(k for k in omit if k!=s)
                write_np(dest(s,mode,other),np.stack(results[s]))
def test(s,modes):
    guard(s)
    data=features(s)
    for mode in modes:
        predictions=[]
        for seed in SEEDS:
            st=t.load(path(mode,[],seed),map_location='cuda',weights_only=True)
            assert st['persons']==list(ALL) and s not in st['persons']
            predictions.append(infer(st,data))
        write_np(dest(s,mode),np.stack(predictions))
    print('inferred',s,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='test':
        for s in map(int,sys.argv[2:]):test(s,lockcheck()['modes'])
    else:fit(sys.argv[2:],sys.argv[1])
