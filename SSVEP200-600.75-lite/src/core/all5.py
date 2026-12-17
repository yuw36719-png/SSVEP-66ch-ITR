"""A joint distribution for all 40 x 5 hypotheses.
Scores from every patch remain available, with frequency-dependent normalization and evidence on rivals.
"""
from arbank5 import *
import nets,joint
from torch import nn
from torch.nn import functional as fn
SEEDSALL=[581,945]
def inputs(s):
    guard5(s)
    a=joint.input_maps(s)
    for j in range(3):
        with np.load(path(s,j)) as f:a.append(f['full'].reshape(25,3600,40,5))
    return [gpu(v) for v in a]
def past(u,r=.64):
    v=t.zeros_like(u)
    for i in range(1,len(u)):v[i]=r*v[i-1]+(1.-r)*u[i-1]
    return v
def compute(a):
    # Exportable to CPU. All centering and clipping is within the 200 available hypotheses of a query.
    dev=a[0].device
    data=[];local=[]
    mean=(a[3]*.48+a[4]*.29+a[5]*.23)
    pool=a[:3]+[mean]
    for i,op in enumerate(pool):
        u=op-op.mean((2,3),keepdims=True);sd=u.square().mean((2,3),keepdims=True).clamp_min(.0001).sqrt()
        w=u/sd;top=w.amax(3);raw=u.amax(3);tau=w.mean(3)
        gap=top-top.amax(2,keepdim=True)
        avg=tau-tau.amax(2,keepdim=True)
        h=past(top,.60)
        scale=3. if i<2 else 8.
        v=(u-u.mean(3,keepdims=True))/scale
        norm=w-w.mean(3,keepdims=True)
        peak=raw-raw.amax(2,keepdim=True)
        density=t.logsumexp(v,3)
        data.extend([top,tau,norm.square().mean(3).sqrt(),gap,avg,t.asinh(peak/scale),h,top-h,
                    t.log(sd[...,0]/scale).expand_as(top),t.asinh(density),t.asinh(top*.4)])
        local.extend([norm,t.asinh(v),past(norm),t.asinh(past(v))])
    # Difference between short-lag, long-lag and high-rank experts indicates reliability.
    for u in a[3:]:
        shift=u.amax(-1)-mean.amax(-1)
        z=u-mean
        data.extend([t.asinh((shift-shift.mean(-1,keepdim=True))/4.),t.asinh(z.std(-1)/2.)])
        local.append(t.asinh((z-z.mean(-1,keepdim=True))/3.))
    idx=t.arange(40,device=dev)
    step=t.as_tensor(np.log(MS[:len(u)]/170.),device=dev,dtype=t.float32)
    for x in [step[:,None,None],(idx%8-3.5)/3.5,(idx//8-2)/2.]:
        data.append(x.expand_as(raw))
        local.append(x.expand_as(raw)[...,None].expand_as(u))
    prior=(mean-mean.mean(-1,keepdims=True))*.41
    return t.stack(data,-1).clip(-8.,8.),t.stack(local,-1).clip(-7.,7.),prior.clip(-25.,25.)
def loadpack(s,train):
    c,d,z=compute(inputs(s));idx=t.arange(d.size(1),device=d.device)
    if train:
        assert s<=5
        d=d[:,idx,idx%200//5];z=z[:,idx,idx%200//5]
    return [x.flatten(0,1) for x in [c,d,z]]
class All(nn.Module):
    def __init__(self,cc,dd):
        super().__init__()
        self.e=nets.mlp(cc,28,10)
        self.group=nets.mlp(cc+30,28,1)
        self.d=nets.mlp(dd+10+5,32,10)
        self.left=nets.mlp(20,20,1)
        self.register_buffer('ident',t.eye(5))
        i=t.arange(5)[:,None];j=i.mT
        self.register_buffer('rel',t.stack([((i==4)^(j==4)),(i<4)&(j<4)&((i-j).abs()==2)],2).float())
        self.pair=nets.mlp(2*10+2+1,12,1)
    def forward(self,c,d,z,ix=None):
        u=self.e(c)
        joint=t.cat([u,u.amax(1,keepdims=True).expand_as(u),u.mean(1,keepdims=True).expand_as(u),c],-1)
        a=self.group(joint).squeeze(-1).log_softmax(-1)
        context=u if ix is None else u[t.arange(len(u),device=u.device),ix]
        v=self.d(t.cat([d,context.unsqueeze(-2).expand(*d.shape[:-1],10),self.ident.expand(*d.shape[:-1],5)],-1))
        base=self.left(t.cat([v,v.amax(-2,keepdims=True).expand_as(v)],-1)).squeeze(-1)+.83*z
        r=v.unsqueeze(-2).expand(*v.shape[:-1],5,10)
        gap=t.asinh((z.unsqueeze(-1)-z.unsqueeze(-2))/4.)
        pair=self.pair(t.cat([r,r.transpose(-2,-3),self.rel.expand(*gap.shape,2),gap.unsqueeze(-1)],-1)).squeeze(-1)
        odds=pair-pair.mT+base.unsqueeze(-1)-base.unsqueeze(-2)
        b=fn.logsigmoid(odds).sum(-1).log_softmax(-1)
        return a,b
def train(bank,donors,seed):
    t.manual_seed(seed)
    c,d,z=[t.cat([bank[s][k] for s in donors]) for k in range(3)]
    sizes=(c.size(-1),d.size(-1))
    mdl=All(*sizes).cuda()
    labels=t.arange(len(c),device='cuda')%200
    opt=t.optim.AdamW(mdl.parameters(),lr=.005,weight_decay=.095,fused=True)
    losses=[]
    for ep in range(10):
        if ep==7:opt.param_groups[0]['lr']=.0012
        loss=0.
        for i in t.randperm(len(c),device='cuda').split(4096):
            y=labels[i];x,w=mdl(c[i],d[i],z[i],y//5)
            err=fn.nll_loss(x,y//5)+fn.nll_loss(w,y%5)
            opt.zero_grad(set_to_none=True);err.backward()
            t.nn.utils.clip_grad_norm_(mdl.parameters(),2.);opt.step()
            loss+=err.detach()*len(i)
        losses.append(float(loss/len(c)))
    return dict(model=mdl.state_dict(),donors=donors,sizes=sizes,seed=seed,losses=losses,params=sum(x.numel() for x in mdl.parameters()))
@t.inference_mode()
def infer(pack,bank):
    mdl=All(*pack['sizes']).cuda()
    mdl.load_state_dict(pack['model']);mdl.eval()
    result=[]
    for w in zip(*(x.split(450) for x in bank)):
        a,b=mdl(*w)
        result.append(a[...,None]+b)
    q=t.cat(result).view(25,3600,40,5)
    assert (t.abs(q.exp().sum((2,3))-1.)<1.e-5).all()
    return q.cpu().numpy()
def out(s):return C/('dev' if s<=5 else 'final')/f'all_{s:02}.npy'
def run(stage):
    t.backends.cuda.matmul.allow_tf32=True
    start=time.time()
    bank={s:loadpack(s,True) for s in range(1,6)} if stage=='fit' else {}
    for s in ([1,2,3,4,5,0] if stage=='fit' else range(6,16)):
        if s:
            guard5(s)
            data=loadpack(s,False)
        donors=[j for j in range(1,6) if j!=s]
        scores=[]
        for seed in SEEDSALL:
            name=C/f'weights/all_{s if s<=5 else 0}_{seed}.pt'
            if not name.exists():
                assert stage=='fit' and not (C/'fixed_lock.json').exists()
                pack=train(bank,donors,seed);t.save(pack,name.with_suffix('.tmp'))
                name.with_suffix('.tmp').replace(name)
            pack=t.load(name,map_location='cuda',weights_only=True)
            assert pack['donors']==donors and s not in donors
            if s:scores.append(infer(pack,data))
            print('all',s,seed,pack['params'],round(pack['losses'][-1],5),round(time.time()-start,1),round(t.cuda.max_memory_allocated()*1e-9,1),flush=True)
        if s:
            write_np(out(s),np.mean(scores,axis=0))
            del data
if __name__=='__main__':run(sys.argv[1])
