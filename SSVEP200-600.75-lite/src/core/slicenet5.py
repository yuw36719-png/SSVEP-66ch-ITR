"""A recurrent likelihood correction on five-sample innovation increments, fitted on known donor patches."""
from slices5 import *
import nets
class Trace(nn.Module):
    def __init__(self,mode,n):
        super().__init__()
        self.mode=mode
        w=18 if mode!='tiny' else 10
        self.register_buffer('identity',t.eye(5))
        self.encode=nets.mlp(n+5,48,24)
        self.track=nn.GRU(24,w)
        self.out=nets.mlp(2*(24+w),28,3)
        self.group=nets.mlp(24+w,16,1)
        self.d=nn.Dropout(.13)
    def forward(self,x,z):
        n,l=x.shape[:2]
        y=self.encode(t.cat([x,self.identity.expand(n,l,5,-1)],3))
        h,_=self.track(y.transpose(0,1).flatten(1,2).contiguous())
        f=t.cat([y,self.d(h.view(l,n,5,-1).transpose(0,1))],3)
        ctx=f.amax(2)
        coef=self.out(t.cat([f,ctx.unsqueeze(2).expand(-1,-1,5,-1)],3))
        a=self.group(ctx).tanh()
        if self.mode=='inc':
            lastprev=t.cat([t.zeros_like(z[:,:1]),z[:,:-1]],1)
            increments=z-lastprev
            current=increments*(1+.65*t.tanh(coef[...,1]))+.33*coef[...,2]
            v=current.cumsum(1)*(.97+.67*a)+coef[...,0]
        else:
            v=z*(.92+.58*a)+coef[...,0]+.27*coef[...,1]*z.clamp(-4.,4.)
        return v.log_softmax(2)
def train(data,donors,mode,seed):
    t.manual_seed(seed)
    X,z=[t.cat([data[s][i] for s in donors]) for i in [0,1]]
    mu=X.mean((0,1,2));sd=X.std((0,1,2)).clip(.04)
    x=((X-mu)/sd).clip(-6,6)
    n=x.size(3)
    model=Trace(mode,n).cuda()
    y=t.arange(len(x),device='cuda')%5
    opt=t.optim.AdamW(model.parameters(),lr=.0033,weight_decay=.13,fused=True)
    history=[]
    for ep in range(19):
        if ep==14:opt.param_groups[0]['lr']=.00075
        cost=0.
        for i in t.randperm(len(x),device='cuda').split(448):
            opt.zero_grad(set_to_none=True)
            lp=model(x[i],z[i])[:,3:]
            error=fn.nll_loss(lp.reshape(-1,5),y[i,None].expand(-1,25).reshape(-1))
            error.backward()
            t.nn.utils.clip_grad_norm_(model.parameters(),2)
            opt.step();cost+=error.detach()*len(i)
        history.append(float(cost/len(x)))
    return dict(mode=mode,donors=donors,seed=seed,model=model.state_dict(),loss=history,mu=mu,sd=sd)
@t.inference_mode()
def infer(st,data):
    a,z,ids=data
    net=Trace(st['mode'],a.size(3)).cuda();net.load_state_dict(st['model']);net.eval()
    x=((a-st['mu'])/st['sd']).clip(-6,6)
    lp=t.cat([net(X,Y)[:,3:] for X,Y in zip(x.split(512),z.split(512))])
    t.testing.assert_close(lp[:15,:7],net(x[:15,:10],z[:15,:10])[:,3:],atol=.005,rtol=.002)
    out=lp.cpu().numpy()[ids,np.arange(25)[:,None]]
    assert out.shape==(25,3600,5)
    return out
def outpath(s,mode):return C/('dev' if s<=5 else 'final')/f'trace_{mode}_{s:02}.npy'
def run(stage,modes):
    tic=time.time();t.backends.cuda.matmul.allow_tf32=True
    base={s:material(s,True) for s in range(1,6)} if stage=='fit' else {}
    for s in ([1,2,3,4,5,0] if stage=='fit' else range(6,16)):
        if s:obs=material(s,False)
        trainset=[a for a in range(1,6) if a!=s]
        omit=s if s<=5 else 0
        for mode in modes:
            outputs=[]
            for seed in [285,171]:
                path=C/f'weights/trace_{mode}_{omit}_{seed}.pt'
                if not path.exists():
                    assert stage=='fit' and not (C/'fixed_lock.json').exists()
                    st=train(base,trainset,mode,seed)
                    t.save(st,path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)
                st=t.load(path,map_location='cuda',weights_only=True)
                assert st['donors']==trainset and s not in st['donors']
                if s:outputs.append(infer(st,obs))
                print('trace',s,mode,seed,round(st['loss'][-1],5),round(time.time()-tic,1),flush=True)
            if s:write_np(outpath(s,mode),np.stack(outputs))
def check(modes):
    import quality5 as qual
    for s in range(1,6):
        b=qual.expand5(s);o=b['o'];y=b['y']
        adj=qual.alternatives(y)['plain']*1.13
        rows=[]
        for key in [*modes,'+'.join(modes)]:
            lp=np.mean([np.load(outpath(s,k)).mean(0) for k in key.split('+')],0)
            for weight in [0.,.11,.22,.35,.58]:
                for personal in [.0,.42]:
                    z=(1-weight)*(b['z']+adj)+weight*lp+personal*b['prior']
                    v=(1-weight)*(b['v']+adj)+weight*lp
                    p=softmax(z,axis=2)
                    d=v.argmax(2);h=5*o['p']+d
                    r=qual.scorefunc(b['b'],o,d,p,b['pb'],v)
                    rows+=qual.ratecurves(s,h,r,b['base'],dict(method=key,w=weight,personal=personal),np.arange(.3,1.2,.025).round(3))
        pd.DataFrame(rows).to_csv(C/f'dev/traceperf{s}.csv',index=False)
    qual.summary('traceperf',['method','w','personal','q'])
if __name__=='__main__':
    if sys.argv[1]=='check':check(sys.argv[2:])
    else:run(sys.argv[1],sys.argv[2:])
