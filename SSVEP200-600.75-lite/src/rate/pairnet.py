"""A relational control. Antisymmetric pairwise comparisons, constrained to a globally consistent winner."""
from core import *
import nets,sequence
from torch import nn
from torch.nn import functional as fn
t.backends.cuda.matmul.allow_tf32=True
class Pair(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.ctx=nets.mlp(50,26,12)
        self.embed=nets.mlp(220+12+5,48,20)
        self.gru=nn.GRU(20,12)
        self.d=nn.Dropout(.11)
        self.read=nets.mlp(32*3+12,32,10)
        self.vote=nets.mlp(10+10+6,18,1)
        self.group=nets.mlp(50+32+12,28,1)
        self.register_buffer('ids',t.eye(5))
        k=t.tensor([4,0,3,2,1]) if mode=='pair_scramble' else t.arange(5)
        a=k[:,None];b=k[None]
        self.register_buffer('rel',t.stack([((a-b).abs()==2)&(a<4)&(b<4),((a-b)%2==1)&(a<4)&(b<4),((a==4)^(b==4))],-1).float())
    def forward(self,c,d,z,dist):
        l,n=c.shape[:2]
        bias=self.ctx(c)
        f=self.embed(t.cat([d,bias[:,:,None].expand(-1,-1,5,-1),self.ids.expand(l,n,-1,-1)],3))
        r,_=self.gru(f.flatten(1,2).contiguous())
        v=t.cat([f,self.d(r.reshape(l,n,5,-1))],3)
        mx=v.amax(2)
        pooled=t.cat([bias,mx,v.mean(2)],2)[:,:,None].expand(-1,-1,5,-1)
        e=self.read(t.cat([v,pooled],3))
        base=e[...,0]+z[...,0]/9.+.16*z[...,1]
        u=e[:,:,:,None].expand(-1,-1,-1,5,-1)
        rel=self.rel.expand(l,n,-1,-1,-1)
        if self.mode=='pair_untyped':rel=t.zeros_like(rel)
        if self.mode=='pair_nodist':dist=t.zeros_like(dist)
        a=self.vote(t.cat([u,u.transpose(2,3),rel,dist],4)).squeeze(4)+base[:,:,:,None]
        odds=a-a.mT
        if self.mode=='pair_flat':
            lp=a.mean(3).log_softmax(2)
        elif self.mode!='pair':
            # log of a soft conjunction over all pairwise wins
            lp=fn.logsigmoid(odds).sum(3).log_softmax(2)
        else:
            # Orthogonally project the antisymmetric comparison graph onto score differences.
            lp=odds.mean(3).log_softmax(2)
        pb=self.group(t.cat([c,bias,mx],2)).squeeze(2)
        return lp,pb,odds
def features(s):
    xs=nets.features(s)
    p=xs[3].reshape(25,3600).long()
    with np.load(ROOT/f'cache/res{s:02}.npz') as f:v=gpu(f['dist'])
    i=t.arange(25,device='cuda')[:,None];k=t.arange(3600,device='cuda')//200
    dist=t.stack([v[(i+r).clamp_max(24),k,p] for r in [0,4,12]],-1).clip(0.)
    xs.append((t.log1p(dist)-2.).flatten(0,1))
    return xs
def norm(xs,st):
    cf=dict(st,mode='recurrent' if st['mode']=='pair_full' else 'recurrent_small')
    return [*sequence.normalized(xs,cf),xs[4].reshape(25,-1,5,5,3)]
def fit(banks,persons,mode,seed):
    t.manual_seed(seed)
    xs=[]
    for i in range(5):
        xs.append(t.cat([banks[s][i].reshape(25,3600,*banks[s][i].shape[1:]) for s in persons],1).flatten(0,1))
    st=dict(persons=persons,mode=mode,seed=seed,norm=[(x.mean(0),x.std(0).clamp_min(.04)) for x in xs[:2]])
    c,d,z,dist=norm(xs,st)
    lbl=t.arange(200,device='cuda').repeat(c.size(1)//200)
    ok=(xs[3].reshape(25,-1)==lbl[None,:]//5).float()
    y=(lbl%5)[None].expand(25,-1)
    net=Pair(mode).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.0035,weight_decay=.10,fused=True)
    trace=[]
    for ep in range(13):
        if ep==10:opt.param_groups[0]['lr']=.0009
        v=0.
        for ix in t.randperm(len(lbl),device='cuda').split(448):
            opt.zero_grad(set_to_none=True)
            lp,pb,odds=net(c[:,ix],d[:,ix],z[:,ix],dist[:,ix])
            j=y[:,ix]
            correct=t.gather(odds,2,j[:,:,None,None].expand(-1,-1,1,5)).squeeze(2)
            duel=(fn.softplus(-correct).sum(-1)-.69314718)/4
            nll=-t.gather(lp,2,j[...,None]).squeeze(-1)
            loss=fn.binary_cross_entropy_with_logits(pb,ok[:,ix])+((nll+.42*duel)*ok[:,ix]).mean()
            loss.backward();t.nn.utils.clip_grad_norm_(net.parameters(),2.5);opt.step()
            v+=loss.detach()*len(ix)
        trace.append(float(v/len(lbl)))
    st.update(model=net.state_dict(),loss=trace)
    return st
@t.inference_mode()
def infer(st,bank):
    net=Pair(st['mode']).cuda()
    net.load_state_dict(st['model']);net.eval()
    x=norm(bank,st);out=[]
    for i in range(0,3600,512):
        lp,pb,o=net(*(a[:,i:i+512] for a in x))
        assert (o+o.mT).abs().max()<1.e-5
        out.append(t.cat([lp,pb.sigmoid()[:,:,None]],2))
    ans=t.cat(out,1)
    lp,pb,o=net(*(a[:8,:20] for a in x))
    t.testing.assert_close(lp,ans[:8,:20,:5],atol=.006,rtol=.003)
    return ans.cpu().numpy()
def run(mode,stage):
    banks={} if stage=='test' else {s:features(s) for s in nets.ALL};start=time.time()
    for s in (range(6,16) if stage=='test' else [1,2,3,4,5,0]):
        persons=[k for k in nets.ALL if k!=s];out=[]
        if stage=='test':banks={s:features(s)}
        for seed in nets.SEEDS:
            path=nets.path(mode,[s] if s in nets.ALL else [],seed)
            if path.exists():st=t.load(path,weights_only=True,map_location='cuda')
            else:
                assert s<=5 and not (ROOT/'lock.json').exists()
                st=fit(banks,persons,mode,seed);t.save(st,path)
            assert st['persons']==persons and s not in persons
            if s:out.append(infer(st,banks[s]))
            print(mode,s,seed,round(st['loss'][-1],5),round(time.time()-start,2),flush=True)
        if s:write_np(nets.dest(s,mode),np.stack(out))
if __name__=='__main__':run(*sys.argv[1:])
