"""Causal, direction-preserving temporal encoder; GRU has no backward path."""
from core import *
import nets
from torch import nn
from torch.nn import functional as fn
t.backends.cuda.matmul.allow_tf32=True
class Sequence(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.ctx=nets.mlp(50,32,16)
        self.enc=nets.mlp(220+5+16,56,24)
        self.gru=nn.GRU(24,16,batch_first=False)
        self.drop=nn.Dropout(.08)
        self.unary=nn.Linear(40,1)
        self.votes=nets.mlp(40*3+16,40,4)
        self.good=nets.mlp(50+16+40,32,1)
        self.register_buffer('id',t.eye(5));self.register_buffer('idx',t.tensor([4,0,3,2,1]) if mode.endswith('_fake') else t.arange(5))
    def forward(self,c,d,z):
        n,b=c.shape[:2]
        ctx=self.ctx(c)
        v=t.cat([d,ctx[:,:,None].expand(-1,-1,5,-1),self.id[None,None].expand(n,b,-1,-1)],3)
        x=self.enc(v)
        hist,_=self.gru(x.reshape(n,b*5,24).contiguous())
        h=t.cat([x,self.drop(hist.reshape(n,b,5,16))],3)
        pool=h.amax(2)
        common=t.cat([ctx,h.mean(2),pool],2)[:,:,None].expand(-1,-1,5,-1)
        base=self.unary(h).squeeze(-1)+z[:,:,:,0]/10+.14*z[:,:,:,1]
        votes=self.votes(t.cat([h,common],3))+base.unsqueeze(3)
        if self.mode.endswith('_flat'):lp=votes.mean(3).log_softmax(2)
        else:
            lp=circuit.reason(circuit.split_logits(votes.reshape(n*b,5,4),self.idx),self.idx.argsort()).reshape(n,b,5)
        pb=self.good(t.cat([c,ctx,pool],2)).squeeze(2)
        return lp,pb
def normalized(xs,st):
    c,d=[((x-m)/sd).clamp(-5,5) for x,(m,sd) in zip(xs[:2],st['norm'])]
    mode='compact' if st['mode'].startswith('recurrent_small') else 'full'
    if st['mode']=='recurrent_old':mode='base'
    if st['mode']=='recurrent_nolow':mode='nodct'
    return tuple(x.reshape(25,-1,*x.shape[1:]) for x in nets.masked(c,d,xs[2],mode))
def fit(banks,persons,mode,seed):
    t.manual_seed(seed)
    # Concatenate on trials, preserving the 25-step trajectory of every query.
    xs=[]
    for j in range(4):
        a=[banks[s][j] for s in persons]
        xs.append(t.cat([x.reshape(25,3600,*x.shape[1:]) for x in a],1).flatten(0,1))
    st=dict(seed=seed,persons=persons,mode=mode,norm=[(x.mean(0),x.std(0).clamp_min(.04)) for x in xs[:2]])
    c,d,z=normalized(xs,st)
    label=t.arange(200,device='cuda').repeat(c.size(1)//200)
    ok=(xs[3].reshape(25,-1)==label[None,:]//5).float()
    y=(label%5)[None].expand(25,-1)
    net=Sequence(mode).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.0034,weight_decay=.08,fused=True)
    trace=[]
    for epoch in range(15):
        if epoch==11:opt.param_groups[0]['lr']=.00085
        err=0
        for ix in t.randperm(len(label),device='cuda').split(384):
            opt.zero_grad(set_to_none=True)
            lp,pb=net(c[:,ix],d[:,ix],z[:,ix])
            ll=fn.binary_cross_entropy_with_logits(pb,ok[:,ix])+(fn.nll_loss(lp.flatten(0,1),y[:,ix].flatten(),reduction='none')*ok[:,ix].flatten()).mean()
            ll.backward()
            t.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            err+=ll.detach()*len(ix)
        trace.append(float(err/len(label)))
    st.update(model=net.state_dict(),loss=trace)
    return st
@t.inference_mode()
def infer(st,data):
    net=Sequence(st['mode']).cuda()
    net.load_state_dict(st['model']);net.eval()
    c,d,z=normalized(data,st);out=[]
    for a,v,x in zip(c.split(512,1),d.split(512,1),z.split(512,1)):
        lp,pb=net(a,v,x)
        out.append(t.cat([lp,pb.sigmoid().unsqueeze(2)],2))
    ans=t.cat(out,1)
    for k in (1,4,10,19):
        lp,pb=net(c[:k,:37],d[:k,:37],z[:k,:37])
        t.testing.assert_close(ans[:k,:37,:5],lp,atol=.003,rtol=.002)
        t.testing.assert_close(ans[:k,:37,5],pb.sigmoid(),atol=.002,rtol=.002)
    return ans.cpu().numpy()
def run(mode,stage):
    start=time.time()
    banks={} if stage=='test' else {s:nets.features(s) for s in nets.ALL}
    for s in (list(range(6,16)) if stage=='test' else [1,2,3,4,5,0]):
        persons=[k for k in nets.ALL if k!=s]
        if stage=='test':banks={s:nets.features(s)}
        outs=[]
        for seed in nets.SEEDS:
            key=nets.path(mode,[s] if 1<=s<=5 else [],seed)
            if key.exists():st=t.load(key,map_location='cuda',weights_only=True)
            else:
                assert s<6 and not (ROOT/'lock.json').exists()
                st=fit(banks,persons,mode,seed);t.save(st,key)
            assert set(st['persons'])==set(persons) and s not in st['persons']
            if s:outs.append(infer(st,banks[s]))
            print(mode,s,seed,round(st['loss'][-1],5),round(time.time()-start,2),round(t.cuda.max_memory_allocated()/1.e9,2),flush=True)
        if s:write_np(nets.dest(s,mode),np.stack(outs))
if __name__=='__main__':run(*sys.argv[1:])
