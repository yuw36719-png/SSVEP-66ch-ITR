"""Learning calibrated pairwise comparisons on sensor-innovation evidence. Subject-disjoint prediction heads."""
from armix5 import *
import nets,pairnet
from torch import nn
from torch.nn import functional as fn
SEEDS=(263,433)
t.backends.cuda.matmul.allow_tf32=True
def loaded(s):
    guard5(s)
    b=pairnet.features(s)
    z,c,dist=[],[],[]
    for j in range(len(ARSET)):
        with np.load(path(s,j)) as a:
            z.append(a['d']);c.append(a['c']);dist.append(a['dist'])
    return enrich(b,np.stack(z),np.stack(c),np.stack(dist))
def enrich(b,v,c,dist):
    gs=b[3].reshape(25,-1).long()
    g=gs.cpu().numpy();n=g.shape[1]
    a=np.arange(25)[:,None];block=np.arange(n)//200
    nm=np.arange(5);broad=np.ones_like(g,dtype='f')
    stats=calibrated(None,v,c,5)
    common=np.concatenate([np.arcsinh(q/np.array([1,2,2,.35,10,4,10,4,3,1,.2],'f')) for q in c],2)
    rep=[]
    for q in v:
        z=np.arcsinh(q/np.array([4,4,4,6,4,4,4,4,1.,1.,3.,1.,.5],'f'))
        rep.append(z)
    dmean=dist.mean(0)
    i=a.clip(0,24)
    facts=[]
    scale=[]
    for off in [0,3,9,20]:
        W=dmean[np.minimum(i+off,24),block,g]
        facts.append(np.log1p(W.clip(0)))
        scale.extend([W.mean(-1),W[...,4],W[...,nm,[2,3,0,1,4]],np.where(np.eye(5),np.inf,W).min(-1)])
    h=np.stack(scale,-1)
    complexity=np.log1p(h.mean(2))
    common=np.concatenate([common,complexity[:,:,::4]],2)
    dr=np.concatenate(rep+[np.log1p(h),np.arcsinh(stats[...,None]/3.)],3)
    u=t.cat([b[0].reshape(25,n,-1),gpu(common)],2)
    d=t.cat([b[1].reshape(25,n,5,-1),gpu(dr)],3)
    skip=t.cat([b[2].reshape(25,n,5,-1),gpu(stats[...,None]).clamp(-36,36)],3)
    links=t.cat([b[4].reshape(25,n,5,5,3),gpu(np.stack(facts,-1))-2.],4)
    return [u,d,skip,gs,links]
def selection(mode):
    if mode.startswith('small_'):mode='duel'
    cm=np.ones(87,bool);dm=np.ones(276,bool)
    if mode!='high':
        dm[77:151]=False;dm[208:220]=False
        dm[[151+i for i in [2,4,5,6,12,13,14,16,19,21,22,23,29,30,31,33,36,38,39,40]]]=False
    if mode in ['simple','lite','duel','fast','clip','typed']:
        for k in [0,1,2]:
            dm[[220+k*13+i for i in [2,3,4,6,9,12]]]=False
            cm[[50+k*11+i for i in [2,4,8,9,10]]]=False
    if mode in ['novel','lite']:
        dm[16:220]=False;cm[25:50]=False
    if mode=='noar':dm[220:]=False;cm[50:]=False
    return t.as_tensor(cm,device='cuda'),t.as_tensor(dm,device='cuda')
def transform(bank,state):
    c,d,z,g,edges=bank
    mode=state['mode'];cm,dm=selection(mode)
    normalized=[((x-mu)/sd).clamp(-5.,5.) for x,(mu,sd) in zip([c,d],state['stats'])]
    if mode=='noar':z=z*gpu([1.,1.,0.]);edges=edges*gpu([1.,1.,1.,0.,0.,0.,0.])
    if mode in ['novel','lite']:z=z*gpu([1.,0.,1.]);edges=edges*gpu([0.,0.,0.,1.,1.,1.,1.])
    return [normalized[0][:,:,cm].contiguous(),normalized[1][:,:,:,dm].contiguous(),z,g,edges]
class Duel(nn.Module):
    def __init__(self,state):
        super().__init__()
        mode=self.mode=state['mode']
        c,d=[int(h.sum()) for h in selection(mode)]
        if mode.startswith('small_'):self.mode=mode=mode[6:]
        w=18 if mode!='fast' else 10
        self.context=nets.mlp(c,32,15)
        self.embed=nets.mlp(d+15+5,56,24)
        self.memory=nn.GRU(24,w)
        self.drop=nn.Dropout(.12)
        self.read=nets.mlp(3*(w+24)+15,36,12)
        self.group=nets.mlp(c+15+w+24,34,1)
        self.compare=nets.mlp(12*2+3+7+3,24,1)
        self.register_buffer('eye',t.eye(5))
        a=t.tensor([4,0,3,2,1]) if mode=='wrong' else t.arange(5)
        i=a[:,None];j=a[None]
        self.register_buffer('relation',t.stack([((i-j).abs()==2)&(i<4)&(j<4),((i-j)%2==1)&(i<4)&(j<4),((i==4)^(j==4))],2).float())
    def forward(self,c,d,z,g,edges):
        l,n=c.shape[:2]
        x=self.context(c)
        u=self.embed(t.cat([d,x[:,:,None].expand(-1,-1,5,-1),self.eye.expand(l,n,-1,-1)],3))
        r,_=self.memory(u.flatten(1,2).contiguous())
        unit=t.cat([u,self.drop(r.reshape(l,n,5,-1))],3)
        maximum=unit.amax(2)
        pool=t.cat([x,maximum,unit.mean(2)],2)
        a=self.read(t.cat([unit,pool[:,:,None].expand(-1,-1,5,-1)],3))
        joint=self.group(t.cat([c,x,maximum],2)).squeeze(-1)
        base=a[...,0]+z[...,0]*.072+z[...,1]*.065+z[...,2]*.218
        if self.mode=='noar':base=a[...,0]+z[...,0]/9+.16*z[...,1]
        p=a[:,:,:,None].expand(-1,-1,-1,5,-1)
        rel=self.relation.expand(l,n,-1,-1,-1)
        if self.mode=='untyped':rel=t.zeros_like(rel)
        if self.mode=='nodist':edges=edges*0
        diff=(z[:,:,:,None]-z[:,:,None,:])/5
        dv=t.asinh(diff)
        if self.mode=='direct':
            # Equal parameter count. A unary readout sees only pooled context, without a typed comparison or pair loss.
            pooled=a.mean(2,keepdim=True).expand_as(a)
            vals=t.cat([a,pooled,t.zeros_like(a[...,:3]),edges.mean(3),t.asinh((z-z.mean(2,keepdim=True))/5.)],3)
            unary=self.compare(vals).squeeze(-1)+base
            return unary.log_softmax(2),joint,unary[:,:,:,None]-unary[:,:,None,:]
        u=self.compare(t.cat([p,p.transpose(2,3),rel,edges,dv],4)).squeeze(-1)+base[:,:,:,None]
        odds=u-u.mT
        if self.mode=='flat':logp=u.mean(3).log_softmax(2)
        elif self.mode in ['simple','clip','full_simple']:logp=odds.mean(3).log_softmax(2)
        else:logp=fn.logsigmoid(odds).sum(3).log_softmax(2)
        return logp,joint,odds
def fit(banks,train,mode,seed,epochs=15):
    t.manual_seed(seed)
    seq=[t.cat([banks[s][i] for s in train],1) for i in range(5)]
    state=dict(donors=train,mode=mode,seed=seed,stats=[(x.mean((0,1)),x.std((0,1)).clamp_min(.05)) for x in seq[:2]])
    feats=transform(seq,state)
    y=t.arange(200,device='cuda').repeat(len(train)*18)
    known=(feats[3].long()==y[None]//5).float()
    a=(y%5)[None].expand(25,-1)
    model=Duel(state).cuda()
    opt=t.optim.AdamW(model.parameters(),lr=.0035,weight_decay=.115,fused=True)
    trace=[]
    for epoch in range(epochs):
        if epoch==epochs-4:opt.param_groups[0]['lr']=.00082
        error=0.
        for ix in t.randperm(len(y),device='cuda').split(480):
            opt.zero_grad(set_to_none=True)
            lp,b,odds=model(*(x[:,ix] for x in feats))
            target=a[:,ix];mask=known[:,ix]
            nll=-lp.gather(-1,target[...,None]).squeeze(-1)
            rr=odds.gather(2,target[:,:,None,None].expand(-1,-1,1,5)).squeeze(2)
            aux=(fn.softplus(-rr).sum(-1)-.69314718)/4.
            loss=fn.binary_cross_entropy_with_logits(b,mask)+((nll+(0. if model.mode=='direct' else .40)*aux)*mask).mean()
            loss.backward();t.nn.utils.clip_grad_norm_(model.parameters(),2.4);opt.step()
            error+=loss.detach()*len(ix)
        trace.append(float(error/len(y)))
    state.update(model=model.state_dict(),loss=trace,parameters=sum(p.numel() for p in model.parameters()))
    return state
@t.inference_mode()
def infer(st,bank):
    net=Duel(st).cuda();net.load_state_dict(st['model']);net.eval()
    xs=transform(bank,st)
    z=[]
    for i in range(0,3600,512):
        lp,pb,odds=net(*(x[:,i:i+512] for x in xs))
        assert (odds+odds.mT).abs().max()<.00001
        z.append(t.cat([lp,pb.sigmoid()[...,None]],2))
    result=t.cat(z,1)
    lp=net(*(x[:6,:17] for x in xs))[0]
    t.testing.assert_close(lp,result[:6,:17,:5],atol=.01,rtol=.005)
    return result.cpu().numpy()
def output(s,mode):return C/('dev' if s<=5 else 'final')/f'duel_{mode}_{s:02}.npy'
def run(modes,stage):
    tic=time.time()
    banks={s:loaded(s) for s in range(1,6)} if stage=='fit' else {}
    for s in ([1,2,3,4,5,0] if stage=='fit' else range(6,16)):
        hold=s if s<=5 else 0
        train=[k for k in range(1,6) if k!=s]
        if stage=='test':guard5(s);banks={s:loaded(s)}
        for mode in modes:
            out=[]
            for seed in SEEDS:
                p=C/f'weights/duel_{mode}_{hold}_{seed}.pt'
                if not p.exists():
                    assert stage=='fit' and not (C/'fixed_lock.json').exists()
                    st=fit(banks,train,mode,seed)
                    t.save(st,p.with_suffix('.part'));p.with_suffix('.part').replace(p)
                st=t.load(p,weights_only=True,map_location='cuda')
                assert st['donors']==train and s not in train
                if s:out.append(infer(st,banks[s]))
                print(mode,s,seed,round(st['loss'][-1],6),st['parameters'],round(time.time()-tic,2),flush=True)
            if s:write_np(output(s,mode),np.stack(out))
if __name__=='__main__':run(sys.argv[2:],sys.argv[1])
