"""One recurrent inference system per complete trial. Conditional margins from disjoint calibrations,
instantaneous responses, harmonic covariance and causal increments supply the candidate and duel features.
"""
from blend5 import *
import slices5 as slices
from torch import nn
from torch.nn import functional as fn
import duel5
def extension(s,p):
    # Per-candidate and pairwise validation distributions, estimated on 16-block supports.
    with np.load(pace.path_pace(s)) as file:st=dict(file)
    i=np.arange(25)[:,None];b=np.arange(3600)//200
    a=[]
    rows=[]
    for name in ['M','V','bias','gap']:
        x=st[name]
        if name in ['M','V']:x=np.log1p(x.clip(0.))
        elif name=='bias':x=np.arcsinh(x/1.5)
        for k in [0,9]:
            y=x[np.minimum(i+k,24),b,p]
            rows.append(y)
            a.extend([y.mean(-1),y[...,4]])
    for name in ['hit','expected','rescue','lost']:
        x=st[name]
        for k in [0,10]:
            y=x[np.minimum(i+k,24),b,p]
            a.extend([y,x.mean(2)[np.minimum(i+k,24),b]])
    den=st['hit'].mean((2,3))
    mu=st['expected'].mean((2,3))
    context=np.stack([den[i,b],mu[i,b],den[np.minimum(i+9,24),b],mu[np.minimum(i+9,24),b],
                      den[24,b]+i*0,mu[24,b]+i*0],-1)
    return gpu(np.stack(a,-1)),gpu(np.stack(rows,-1)),gpu(context)
def data(s):
    t.backends.cuda.matmul.allow_tf32=True
    c,d,z,g,links=duel5.loaded(s)
    cm,dm=duel5.selection('duel')
    a,k,ctx=extension(s,g.cpu().numpy())
    c=c[:,:,cm];d=d[:,:,:,dm]
    y=np.load(covpath(s))
    cor=gpu(y.transpose(1,2,3,0,4).reshape(25,3600,5,-1))
    q=gpu(.55*y[0]+.45*y[1])
    skip=.145*q[...,0]+.132*q[...,4]+.05*q[...,12]
    with np.load(C/f'cache/readout{s:02}.npz') as file:
        pers=gpu(np.stack([file[n] for n in ['temp','soft','rich','net','base']],-1))
    add,prior,ids=slices.material(s,False)
    pos=t.as_tensor(ids,device='cuda');tm=t.arange(25,device='cuda')[:,None]+3
    subepoch=add[pos,tm]
    h=prior[pos,tm].clamp(-35.,35.)
    ps=.5*(pers[...,2]+pers[...,3])
    c=t.cat([c,ctx],2)
    d=t.cat([d,t.asinh(cor/2.),t.asinh(pers/2.),a,subepoch],3)
    z=t.cat([z,h.unsqueeze(-1),skip.clamp(-8,8).unsqueeze(-1),ps.clamp(-8,8).unsqueeze(-1)],3)
    edges=t.cat([links,k],4)
    assert all(t.isfinite(x).all() for x in [c,d,z,g,edges])
    return [c,d,z,g,edges]
def choose(bank,mode):
    if mode.startswith('short_'):mode='short'
    c,d,z,g,L=bank
    if mode=='noepochs':
        d=d[...,:-66];z=z*gpu([1.,1.,1.,0.,1.,1.])
    if mode=='nopers':
        c=c[...,:-6];d=t.cat([d[...,:-(66+32+5)],d[...,-66:]],-1)
        z=z*gpu([1.,1.,1.,1.,1.,0.]);L=L[...,:7]
    if mode=='short':
        c=c[...,:-6]
        d=t.cat([d[...,:-103],d[...,-66:-42],d[...,-6:]],-1)
        z=z*gpu([1.,1.,1.,1.,1.,0.]);L=L[...,:7]
    if mode=='nonoise':
        d=t.cat([d[...,:-(66+32+5+26)],d[...,-103:]],-1)
        z=z*gpu([1.,1.,1.,1.,0.,1.])
    return [c,d,z,g,L]
class Proof(nn.Module):
    def __init__(self,st):
        super().__init__()
        self.mode=mode=st['mode']
        if mode.startswith('short_'):self.mode=mode=mode[6:]
        c,d,l=st['dims']
        self.ctx=nets.mlp(c,32,14)
        self.embed=nets.mlp(d+14+5,56,24)
        self.mem=nn.GRU(24,16)
        self.drop=nn.Dropout(.15)
        self.read=nets.mlp(3*40+14,40,12)
        self.block=nets.mlp(40+14+c,32,1)
        self.relation=nets.mlp(24+l+3+6,24,1)
        self.register_buffer('id',t.eye(5))
        k=t.tensor([3,0,4,2,1]) if mode=='shuffle' else t.arange(5)
        left=k[:,None];right=k[None,:];both=(left<4)&(right<4)
        self.register_buffer('rel',t.stack([both&((left-right).abs()==2),both&((left-right).abs()%2==1),(left==4)^(right==4)],2).float())
        self.register_buffer('coef',t.tensor([.060,.043,.194,.073,1.02,.30]))
    def forward(self,c,d,z,g,links):
        steps,n=c.shape[:2]
        h=self.ctx(c)
        local=self.embed(t.cat([d,h[:,:,None].expand(-1,-1,5,-1),self.id.expand(steps,n,-1,-1)],3))
        x,_=self.mem(local.flatten(1,2).contiguous())
        u=t.cat([local,self.drop(x.reshape(steps,n,5,-1))],3)
        top=u.amax(2)
        common=t.cat([top,u.mean(2),h],2)
        w=self.read(t.cat([u,common[:,:,None].expand(-1,-1,5,-1)],3))
        pb=self.block(t.cat([top,c,h],2)).squeeze(2)
        base=w[...,0]+(z*self.coef).sum(-1)
        tab=w[:,:,:,None].expand(-1,-1,-1,5,-1)
        rel=self.rel[None,None].expand(steps,n,-1,-1,-1)
        if self.mode=='untyped':rel=t.zeros_like(rel)
        if self.mode=='nodist':links=t.zeros_like(links)
        if self.mode=='direct':
            pooled=w.mean(2,keepdim=True).expand_as(w)
            vals=t.cat([w,pooled,t.zeros_like(w[...,:3]),links.mean(3),t.asinh((z-z.mean(2,keepdim=True))/4.)],3)
            unary=self.relation(vals).squeeze(-1)+base
            return unary.log_softmax(2),pb,unary[:,:,:,None]-unary[:,:,None,:]
        diff=(z[:,:,:,None]-z[:,:,None,:])
        value=self.relation(t.cat([tab,tab.transpose(2,3),rel,links,t.asinh(diff/4)],4)).squeeze(-1)+base[:,:,:,None]
        odds=value-value.mT
        if self.mode=='mean':lp=odds.mean(3).log_softmax(2)
        elif self.mode=='flat':lp=value.mean(3).log_softmax(2)
        elif self.mode=='fuzzy':lp=(-fn.softplus(-odds).square().mean(3).sqrt()*2.).log_softmax(2)
        else:lp=fn.logsigmoid(odds).sum(3).log_softmax(2)
        return lp,pb,odds
def normalize(feats,st):
    out=list(feats)
    for i,(m,sd) in zip([0,1,4],st['norm']):out[i]=((feats[i]-m)/sd).clamp(-5.,5.)
    return out
def fit(banks,donors,mode,seed,epochs=15):
    t.manual_seed(seed)
    seq=choose([t.cat([banks[s][i] for s in donors],1) for i in range(5)],mode)
    dim=[seq[i].size(-1) for i in [0,1,4]]
    st=dict(mode=mode,seed=seed,donors=donors,dims=dim,norm=[(seq[i].mean((0,1)),seq[i].std((0,1)).clamp_min(.05)) for i in [0,1,4]])
    c,d,z,g,L=normalize(seq,st)
    model=Proof(st).cuda()
    labels=t.arange(200,device='cuda').repeat(18*len(donors))
    y=(labels%5)[None,:].expand(25,-1)
    patch=(labels[None,:]//5==g).float()
    step=t.arange(25,device='cuda').float()
    wt=(1.22-.46*(step/24.))[:,None] if mode=='early' else 1.
    opt=t.optim.AdamW(model.parameters(),lr=.0031,weight_decay=.15,fused=True)
    trace=[]
    for ep in range(epochs):
        if ep==epochs-4:opt.param_groups[0]['lr']=.0008
        cost=0.
        for i in t.randperm(len(labels),device='cuda').split(480):
            opt.zero_grad(set_to_none=True)
            lp,b,odds=model(c[:,i],d[:,i],z[:,i],g[:,i],L[:,i])
            right=y[:,i];ok=patch[:,i]
            match=-lp.gather(2,right[:,:,None]).squeeze(-1)
            duels=odds.gather(2,right[:,:,None,None].expand(-1,-1,1,5)).squeeze(2)
            aux=(fn.softplus(-duels).sum(-1)-.69314718)/4.
            loss=fn.binary_cross_entropy_with_logits(b,ok)+((match+(0. if model.mode=='direct' else .36)*aux)*wt*ok).mean()
            loss.backward();t.nn.utils.clip_grad_norm_(model.parameters(),2.2)
            opt.step();cost+=loss.detach()*len(i)
        trace.append(float(cost/len(labels)))
    st.update(model=model.state_dict(),params=sum(w.numel() for w in model.parameters()),loss=trace)
    return st
@t.inference_mode()
def infer(st,bank):
    model=Proof(st).cuda();model.load_state_dict(st['model']);model.eval()
    seq=normalize(choose(bank,st['mode']),st)
    outputs=[]
    for i in range(0,3600,480):
        lp,pb,odds=model(*(x[:,i:i+480] for x in seq))
        assert (odds+odds.mT).abs().max()<1.e-6
        outputs.append(t.cat([lp,pb.sigmoid()[...,None]],2))
    ans=t.cat(outputs,1)
    x=model(*(a[:9,:23] for a in seq))[0]
    t.testing.assert_close(x,ans[:9,:23,:5],atol=.008,rtol=.006)
    return ans.cpu().numpy()
def run(stage,modes):
    t.backends.cuda.matmul.allow_tf32=True
    banks={s:data(s) for s in range(1,6)} if stage=='fit' else {}
    tic=time.time()
    for s in ([1,2,3,4,5,0] if stage=='fit' else range(6,16)):
        if stage=='test':guard5(s);banks={s:data(s)}
        donors=[k for k in range(1,6) if k!=s]
        for m in modes:
            out=[]
            for seed in [435,806]:
                pick=s if s<=5 else 0
                path=C/f'weights/ctx_{m}_{pick}_{seed}.pt'
                if not path.exists():
                    assert stage=='fit' and not (C/'fixed_lock.json').exists()
                    st=fit(banks,donors,m,seed)
                    t.save(st,path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)
                st=t.load(path,map_location='cuda',weights_only=True)
                assert st['donors']==donors and s not in donors
                if s:out.append(infer(st,banks[s]))
                print(m,s,seed,st['params'],round(st['loss'][-1],5),round(time.time()-tic,1),flush=True)
            if s:write_np(output(s,'ctx_'+m),np.stack(out))
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
