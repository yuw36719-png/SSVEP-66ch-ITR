"""Calibration of conditional evidence with each participant's own out-of-pair responses."""
from judge5 import *
import personal5 as pers
t.backends.cuda.matmul.allow_tf32=False
def reorder(a):
    return gpu(a).transpose(2,3).flatten(1,2) if a.shape[1]==17 else gpu(a).reshape(25,18,200,*a.shape[2:]).permute(1,2,0,*range(3,a.ndim+1))
def stack(rows):
    dl=[];cl=[]
    for d,c in rows:dl.append(reorder(d));cl.append(reorder(c))
    return dl,cl
def training(s):
    X=stack(pers.inner(s,j) for j in [0,1])
    test=stack(pers.outer(s,j) for j in [0,1])
    g=np.broadcast_to(np.arange(3400)%200//5,(18,3400)).copy()
    g=gpu(g)[:,:,None].expand(-1,-1,25)
    seen=gpu(old_data(s,['patch'])[0]).view(25,18,200).permute(1,2,0)
    return (*X,g),(*test,seen)
def stats(ds,cs,g):
    k=g.shape
    ms=gpu(MS)
    tau=(ms/250.-1.).reshape(1,1,-1,1)
    wt=(275./(ms+125.))**.36
    def blend(x):
        return (.36*x[...,0]+.24*x[...,1]+.24*x[...,4]+.16*x[...,3])*wt[None,None,:,None]
    v=.62*blend(ds[0])+.38*blend(ds[1])
    base=.52*v
    q=sum(cs)/len(cs)
    data=dict(tau=tau,base=base,q=q,g=g,ds=ds,cs=cs,sta=(ds[0]+ds[1])*.5)
    return data
def design(b,key,ix):
    d,c,base,q,g,ave=[b[h] for h in ['ds','cs','base','q','g','sta']]
    d=[v[:,ix] for v in d];c=[v[:,ix] for v in c];s=base[:,ix];q=q[:,ix];g=g[:,ix];m=ave[:,ix]
    tau=b['tau'];pos=t.eye(5,device=s.device)
    enc=pos.expand(*s.shape,5)
    power=t.log(q[...,0].clamp(.35,5.))[...,None]
    z=s.clamp(-15.,15.)
    score=z/3.;f=t.asinh(score);vv=(g%8-3.5)/3.5;hh=(g//8-2)/2.
    covariates=[score,score*tau,f,f*tau,score*power,z.abs()/7.,f*q[...,1,None].clamp(-1.,1.),
         score*(q[...,2,None].clamp_min(1.).log()-3.)*.4]
    loc=.62*enc
    if key in ['position','rich','small']:
        for a in [vv,hh]:
            covariates.append(f*a[...,None])
        loc=t.cat([loc,enc*.3*tau[...,None],.17*enc*vv[...,None,None],.17*enc*hh[...,None,None]],-1)
    if key in ['position','rich']:
        loc=t.cat([loc,enc*f[...,None]*.24],-1)
    if key in ['contrast','rich','small']:
        for vv in d:
            for col in [0,1,2,3,4,5,6,7,8]:
                alpha=[5.,5.,5.,5.,5.,1.,1.,4.,2.][col]
                covariates.append(t.asinh(vv[...,col]/alpha)*.55)
        covariates.extend([f*t.log1p(m[...,7].clamp_min(.0))*.4,
           t.log1p(m[...,7].clamp_min(.0))*.4,m[...,8].clip(-5.,5.)*.35,
           ((d[0][...,0]-d[1][...,0])/5.).clamp(-3.,3.),
           ((z-z.amax(3,keepdim=True))/5.).clamp(-3.,3.)])
    x=t.cat([t.stack(covariates,-1),loc],-1)
    return x,s
def forward(weights,x):
    shape=x.shape
    v=x.flatten(1,-2)
    if len(weights)==1:delta=v@weights[0]
    else:
        h=t.nn.functional.silu(v@weights[0]+weights[1])
        delta=h@weights[2]+v@weights[3]
    return ctr(delta.reshape(*shape[:-1]))
def fit(train,test,key,reg,seed=119):
    t.manual_seed(seed)
    n=design(train,key,slice(1))[0].size(-1)
    nn=18
    L=[t.zeros(nn,n,1,device='cuda')]
    if key=='small':
        L=[t.randn(nn,n,12,device='cuda')*.14,t.zeros(nn,1,12,device='cuda'),t.zeros(nn,12,1,device='cuda')]+L
    weights=[t.nn.Parameter(v) for v in L]
    opt=t.optim.AdamW(weights,lr=.024,weight_decay=.18,fused=True)
    truth=(t.arange(3400,device='cuda')%5)
    trace=[]
    for ep in range(13):
        nll=0.
        if ep==8:opt.param_groups[0]['lr']=.005
        if ep==11:opt.param_groups[0]['lr']=.002
        for ix in t.randperm(3400,device='cuda').split(425):
            opt.zero_grad(set_to_none=True)
            x,s=design(train,key,ix)
            delta=forward(weights,x)
            target=truth[ix][None,:,None].expand(18,-1,25)
            cost=t.nn.functional.cross_entropy((s+delta).reshape(-1,5),target.reshape(-1))
            # No sums of activations across folds, 18 unrelated parameter matrices optimized together.
            prob=s.softmax(3)
            penalty=((delta-(delta*prob).sum(-1,keepdim=True)).square()*prob).sum(3).mean()
            loss=(cost+reg*penalty)*18
            loss.backward();opt.step()
            nll+=cost.detach()*len(ix)
        trace.append(float(nll/3400))
    with t.no_grad():
        x,s=design(test,key,slice(None))
        dv=forward(weights,x)
        out=[a.permute(2,0,1,3).reshape(25,3600,5).cpu().numpy() for a in [s,dv]]
    return out,dict(mode=key,reg=reg,weights=[v.detach().cpu() for v in weights],loss=trace,seed=seed)
TASKS={'temp':('temp',.05),'pos':('position',.055),'rich':('rich',.065),'soft':('rich',.28),'net':('small',.095)}
def compute(s):
    guard5(s)
    tic=time.time()
    train,test=[stats(*z) for z in training(s)]
    vals={};parameters={}
    for key,task in TASKS.items():
        (base,x),st=fit(train,test,*task)
        vals['base']=base;vals[key]=x;parameters[key]=st
        print(s,key,round(st['loss'][-1],4),round(time.time()-tic,1),round(t.cuda.max_memory_allocated()/1.e9,1),flush=True)
    save_npz(C/f'cache/readout{s:02}.npz',**vals)
    t.save(parameters,C/('dev' if s<=5 else 'final')/f'personal_{s:02}.pt')
def eval5(s):
    b,o,base=assemble(s);x=getpred(s,'duel+full')
    h0,z0,pb,v0=pool(o,x,.23,.04,.34,boost=.30)
    rows=[]
    with np.load(C/f'cache/readout{s:02}.npz') as f:
        for key in ['none',*TASKS]:
            for weight in ([0] if key=='none' else [.2,.45,.72]):
                h=h0
                if weight:
                    ht=(v0+weight*f[key]).argmax(2)
                    z=softmax(np.log(z0.clip(1.e-7))+weight*f[key],axis=2)
                else:ht=h;z=z0
                risk=scorefunc(b,o,ht,z,pb,v0)
                rows+=ratecurves(s,5*o['p']+ht,risk,base,dict(method=key,w=weight),
                       np.arange(.10,1.101,.025).round(3))
    pd.DataFrame(rows).to_csv(C/f'dev/pers{s}.csv',index=False)
if __name__=='__main__':
    for s in map(int,sys.argv[1:]):
        if not (C/f'cache/readout{s:02}.npz').exists():compute(s)
        if s<=5:eval5(s)
    if len(list((C/'dev').glob('pers?.csv')))==5:summary('pers',['method','w','q'])
