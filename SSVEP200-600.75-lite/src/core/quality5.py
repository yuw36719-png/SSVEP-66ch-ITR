"""Evaluate uncertainty-specific revisions to directional evidence using training residuals."""
from fisher5 import *
import harmonic5 as harmonic
def analyses(fit,x,p,ms):
    a,k,ix,g,v,obs,r,lda=prep(fit,x,ms,p)
    confs=[('many',.22,.4,.59),('many',.04,.4,.86),('screen',.18,.4,.63)]
    trf=list(items(fit,x,ms,p,confs))
    fisher=[v for _,v,z in trf]
    basis=harmonic.tones(k,fit[0]['dt'],3,style=1)
    harm=harmonic.quad(basis,r,obs,ix,g)
    cov=[harm[k] for k in ['globalc','pos','patch','local','reg','rel']]
    # The grouped dictionary has independent, common, and directional tangent vectors.
    part=hypotheses(v)['full']
    q=covbank(part,obs,r,ix,g)
    latent=[q[k] for k in ['pooled','dir','patch','shrink']]
    return t.stack(fisher+cov+latent,-1)
def covpath(s):return C/f'cache/cov{s:02}.npy'
@t.inference_mode()
def execute(s):
    guard5(s)
    if covpath(s).exists():return
    tic=time.time();x=gpu(eeg(s))
    g=t.as_tensor(old_data(s,['patch'])[0].astype('int64').reshape(25,18,200),device='cuda')
    slices=[]
    for j in [0,1]:
        res=[]
        for blocks in [list(range(9)),list(range(9,18))]:
            fit=fullfit(x,blocks,j)
            v=[analyses(fit,x,g[i],int(ms)) for i,ms in enumerate(MS)]
            res.append(t.stack(v))
            del fit
        slices.append(t.cat(res,1).flatten(1,2))
        print('cov',s,j,round(time.time()-tic,1),round(t.cuda.max_memory_allocated()/1.e9,1),flush=True)
    out=t.stack(slices)
    assert t.isfinite(out).all()
    write_np(covpath(s),out.cpu().numpy())
def expand5(s):
    b,o,base=assemble(s)
    x=getpred(s,'duel+full')
    d,p,pb,v=pool(o,x,.23,.04,.34,boost=.3)
    z=np.log(p.clip(1.e-10))
    a=np.load(covpath(s))
    w=np.array([.55,.45],dtype='f')[:,None,None,None,None]
    y=(a*w).sum(0)
    with np.load(C/f'cache/readout{s:02}.npz') as f:
        prior=.5*f['rich']+.5*f['net']
    return dict(b=b,o=o,base=base,x=x,d=d,p=p,pb=pb,v=v,z=z,y=y,prior=prior)
def alternatives(y):
    q=dict(fisher=y[...,0]*.32,rich=y[...,1]*.18,screen=y[...,2]*.34,globalc=y[...,3]*.31,harm=y[...,6]*.29,
           pos=y[...,4]*.16,latent=y[...,12]*.20,patch=y[...,11]*.20)
    q['mix']=.46*q['fisher']+.10*q['rich']+.22*q['pos']+.22*q['latent']
    q['plain']=.56*q['fisher']+.44*q['harm']
    return q
def evaluate5(s):
    data=expand5(s)
    b,o,base,z,pb,v,y=[data[k] for k in ('b','o','base','z','pb','v','y')]
    rows=[]
    for name,q in alternatives(y).items():
        for scale in [.60,1.13]:
            for w in [0.,.50]:
                d=(v+scale*q+.55*w*data['prior']).argmax(2)
                p=softmax(z+scale*q+w*data['prior'],axis=2)
                r=scorefunc(b,o,d,p,pb,v)
                rows+=ratecurves(s,o['p']*5+d,r,base,dict(method=name,weight=scale,prior=w),np.arange(-.25,1.01,.05).round(4))
    pd.DataFrame(rows).to_csv(C/f'dev/qual{s}.csv',index=False)
if __name__=='__main__':
    for s in map(int,sys.argv[1:]):
        execute(s)
        if s<=5:evaluate5(s)
    if len(list((C/'dev').glob('qual?.csv')))==5:summary('qual',['method','weight','prior','q'])
