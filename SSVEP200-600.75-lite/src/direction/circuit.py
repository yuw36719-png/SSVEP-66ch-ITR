"""Hierarchical probability circuit on five admissible worlds. No stacking of donor labels across dev folds."""
from bank import *
from torch import nn
import torch.nn.functional as fn
t.backends.cuda.matmul.allow_tf32=True
SEEDS=[31,67]
def features(s):
    with np.load(B/f'cache/S{s:02}.npz') as f:
        p=f['patch'].astype(int)
        c=np.concatenate([f['c'],(p[...,None]//8-2)/2,(p[...,None]%8-3.5)/4,np.sin(PH[p])[...,None],np.cos(PH[p])[...,None]],-1)
        z=f['z'];d=f['d']
    ph=np.load(B/f'cache/phys{s:02}.npy')[...,[0,1,2,3,4,5,6,7,8,10,11]]
    x=np.load(ROOT/f'cache/new{s:02}.npy')
    # Only instantaneous and previous checks for a matching patch.
    d=np.concatenate([d,np.arcsinh(ph/3),np.arcsinh(x/3)],-1)
    lag=np.zeros_like(d[...,41:]);lag[1:]=d[:-1,...,41:]*(p[1:]==p[:-1])[...,None,None]
    d=np.concatenate([d,lag],-1)
    return [tensor(np.ascontiguousarray(a.reshape(-1,*a.shape[2:]),dtype='f')) for a in [c,d,z,p]]
def mask(mode):
    m=np.ones(113,dtype=bool)
    if mode=='legacy':m[41:]=False
    if mode not in ['wide','wideflat','widefake']:
        m[73:77]=False;m[109:113]=False
    if mode=='noshare':
        for k in [41,77]:
            m[k+9:k+23]=False;m[k+25:k+28]=False;m[k+30:k+32]=False
    return tensor(m)
def mlp(x,h,y):return nn.Sequential(nn.Linear(x,h),nn.SiLU(),nn.Linear(h,y))
def split_logits(logits,perm):
    # Each of four partitions has distinct candidate evidence. Preserve all logical paths.
    v=logits[:,perm]
    outside=t.logsumexp(v[:,:4,0],1)-v[:,4,0]
    horiz=t.logsumexp(v[:,[0,2],1],1)-t.logsumexp(v[:,[1,3],1],1)
    right=v[:,0,2]-v[:,2,2];down=v[:,1,3]-v[:,3,3]
    return t.stack([outside,horiz,right,down],1)
def reason(g,inv):
    # Mutually exclusive, exhaustive rule worlds. Product for conjunction and sum for disjoint alternatives.
    pos=fn.logsigmoid(g);neg=fn.logsigmoid(-g)
    horizontal=pos[:,0]+pos[:,1];vertical=pos[:,0]+neg[:,1]
    proof=t.stack([horizontal+pos[:,2],vertical+pos[:,3],horizontal+neg[:,2],vertical+neg[:,3],neg[:,0]],1)
    return proof[:,inv]
class Circuit(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.ctx=mlp(36,32,16)
        self.enc=mlp(113+16+5,48,20)
        self.unary=nn.Linear(20,1)
        self.votes=mlp(20*3+16,32,4)
        self.patch=mlp(36+16+20,24,1)
        p=t.tensor([4,0,3,2,1] if mode in ['fake','widefake'] else [0,1,2,3,4])
        self.register_buffer('perm',p)
        self.register_buffer('inv',p.argsort())
        self.register_buffer('id',t.eye(5))
    def forward(self,c,d,z):
        ctx=self.ctx(c)
        x=t.cat([d,ctx[:,None,:].expand(-1,5,-1),self.id[None].expand(len(z),-1,-1)],2)
        h=self.enc(x)
        joint=t.cat([h.mean(1),h.amax(1),ctx],1)[:,None].expand(-1,5,-1)
        base=self.unary(h)+z.unsqueeze(2)/9
        logits=base+self.votes(t.cat([h,joint],2))
        if self.mode in ('flat','wideflat'):
            # Same representation, number of parameters, patch head and training loss.
            logp=logits.mean(2).log_softmax(1)
        else:logp=reason(split_logits(logits,self.perm),self.inv)
        pb=self.patch(t.cat([c,ctx,h.amax(1)],1)).squeeze(1)
        return logp,pb
def normalize(data,norm,mode):
    c,d=[((x-m)/s).clamp(-5,5) for x,(m,s) in zip(data[:2],norm)]
    return c,d*mask(mode),data[2]
def train(banks,persons,mode,seed):
    t.manual_seed(seed)
    data=[t.cat([banks[i][j] for i in persons]) for j in range(4)]
    norm=[(a.mean(0),a.std(0).clamp_min(.05)) for a in data[:2]]
    c,d,z=normalize(data,norm,mode)
    y=t.arange(200,device=device).repeat(len(z)//200)
    valid=(data[3].long()==y//5).float();label=y%5
    net=Circuit(mode).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.004,weight_decay=.06,fused=True)
    loss=[]
    for epoch in range(14):
        if epoch==10:opt.param_groups[0]['lr']=.001
        err=0.
        for ix in t.randperm(len(c),device=device).split(8192):
            opt.zero_grad(set_to_none=True)
            lp,pb=net(c[ix],d[ix],z[ix])
            ok=valid[ix]
            value=fn.binary_cross_entropy_with_logits(pb,ok)+(fn.nll_loss(lp,label[ix],reduction='none')*ok).mean()
            value.backward()
            opt.step()
            err+=value.detach()*len(ix)
        loss.append(float(err/len(c)))
    return dict(model=net.state_dict(),mode=mode,donors=persons,seed=seed,norm=norm,loss=loss)
@t.inference_mode()
def infer(st,data):
    net=Circuit(st['mode']).cuda();net.load_state_dict(st['model']);net.eval()
    c,d,z=normalize(data,st['norm'],st['mode'])
    parts=[]
    for x,v,h in zip(c.split(8192),d.split(8192),z.split(8192)):
        lp,b=net(x,v,h)
        parts.append(t.cat([lp,b.sigmoid()[:,None]],1))
    a=t.cat(parts).cpu().numpy().reshape(25,-1,6)
    assert np.isfinite(a).all() and np.allclose(np.exp(a[...,:5]).sum(-1),1,atol=1e-5)
    return a
def fit(modes,stage):
    banks={s:features(s) for s in range(1,6)}
    tic=time.time()
    for s in (range(1,6) if stage=='dev' else [0]):
        for mode in modes:
            outs=[]
            for seed in SEEDS:
                path=ROOT/f'weights/{mode}_{s}_{seed}.pt'
                if not path.exists():
                    st=train(banks,[k for k in banks if k!=s],mode,seed)
                    temp=path.with_suffix('.tmp')
                    t.save(st,temp);temp.replace(path)
                st=t.load(path,weights_only=True,map_location=device)
                assert set(st['donors'])==set(range(1,6))-{s}
                if s:outs.append(infer(st,banks[s]))
                print(s,mode,seed,'loss',round(st['loss'][-1],5),'sec',round(time.time()-tic,2),flush=True)
            if s:np.save(ROOT/f'dev/{mode}_{s}.npy',np.stack(outs))
def predict(s,modes):
    guard()
    data=features(s)
    for mode in modes:
        preds=[]
        for seed in SEEDS:
            st=t.load(ROOT/f'weights/{mode}_0_{seed}.pt',weights_only=True,map_location=device)
            assert s not in st['donors']
            preds.append(infer(st,data))
        np.save(ROOT/f'history/{mode}_{s}.npy',np.stack(preds))
    print('inferred',s,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='test':
        modes=guard()['modes']
        for s in map(int,sys.argv[2:]):predict(s,modes)
    else:fit(sys.argv[2:],sys.argv[1])
