"""Time-dependent decision rules. Prediction and stopping functions never accept labels."""
from core import *
from scipy.special import ndtr
import nets
def base(s):
    fields=['patch','z','pr','q','risk','base','c']
    b=dict(zip(fields,old_data(s,fields)))
    b['patch']=b['patch'].astype(int)
    b['old']=np.load(prior_dir(s)/f'wide_{s}.npy').mean(0)
    with np.load(ROOT/f'cache/res{s:02}.npz') as f:
        v=f['v']
        b['skip']=v[:,:,:,[1,7,10,11,18,24,27,28,35,41]].mean(-1)
        b['dist']=f['dist'].clip(0.)
        b['aux']=v[:,:,:,[6,9,13,23,26,30,40,43]]
    return b
def pred(s,mode,seed=None,outer=None):
    a=np.load(nets.dest(s,mode,outer))
    return a.mean(0) if seed is None else a[seed]
def blend(b,u,old=.0,stat=.20,response=.0,cb=0.,temp=1.0):
    # Equal log pooling across seeds, ordinary pooling of the group reliability.
    lp=(1.-old)*u[...,:5]+old*b['old'][...,:5]
    pb=(1.-old)*u[...,5]+old*b['old'][...,5]
    raw=(1-stat-response)*lp+stat*b['z']/3+response*b['skip']*.5
    raw[:,:,4]+=cb
    d=raw.argmax(-1)
    p=softmax(lp/temp,axis=-1)
    return d,p,pb
def errortypes(d,p,pb):
    pc=take(p,d)*pb
    cen=pb*np.where(d==4,p[:,:,:4].sum(-1),p[:,:,4])
    opp=pb*np.where(d==4,0.,take(p,(d+2)%4))
    orth=(pb-pc-cen-opp).clip(0.)
    return pc,1-pb,cen,orth,opp
def personal(b,d):
    # Calibration-only trajectories of pairwise separation. Later *training* prefixes are allowed.
    dist=b['dist']
    i=np.arange(len(d))[:,None];block=np.arange(d.shape[1])//200
    p=b['patch']
    def get(j):return dist[np.clip(j,0,24),block,p,d]
    current=get(i)
    past=get(i-3);future=get(i+4)
    local=(future-past)/np.maximum(1,np.minimum(i+4,24)-np.maximum(i-3,0))[...,None]
    global_slope=(get(i*0+20)-get(i*0+1))/19
    speed=(.50*global_slope+.50*local).clip(.05,12)
    return current,speed,global_slope
def gainprob(d,p,pb,speed,scale):
    # Conditional pairwise normal model of the value of more measurements.
    # Scores approximate the positive improvement in a binary choice with current posterior odds.
    chosen=take(p,d)[...,None].clip(1.e-6)
    ratio=np.log(chosen/p.clip(1.e-7))
    dv=np.sqrt((scale*speed).clip(.01))
    val=p*ndtr(.5*dv-ratio/dv)-chosen*ndtr(-.5*dv-ratio/dv)
    val=np.maximum(val,0)
    val=np.where(d[...,None]==np.arange(5),0,val)
    return pb*val.sum(-1)
def factors(b,d,p,pb,geometry=False):
    pc,err,cen,orth,opp=errortypes(d,p,pb)
    plain=err+cen+orth+opp
    cost=1.3*err+.72*cen+1.18*orth+1.32*opp
    e=b['pr'][:,:,0];q=b['q']
    t=MS[:len(d),None]/250-1
    base=np.log((b['risk']+.001)/q)
    v=base+.65*np.log((cost+.002)/(e+.002))-.18*t
    # Alternative posterior calibrations shift the degree of personalization / reliance on the old risk model.
    belief=np.log((cost+.002)/.10)
    a=np.log((plain+.002)/.10)
    fs=dict(axis=v,uniform=base+.65*np.log((plain+.002)/(e+.002))-.18*t,
            posterior=belief-.24*t,likelihood=a-.24*t,even=(v+belief-.24*t)*.5,
            straight=base+np.log((cost+.002)/(e+.002))-.28*t,
            alt=(base+.80*np.log((cost+.002)/(e+.002)))*.67+.33*belief-.31*t,
            urgent=(v+.18*t)*.5+.50*a-.5*t)
    if geometry:
        current,speed,glob=personal(b,d)
        h=gainprob(d,p,pb,speed,1.2)+.90*err
        early=gainprob(d,p,pb,speed,3.)+.95*err
        ratio=np.log((h+.002)/.036)
        late=np.log((early+.002)/.075)
        fs.update(look=ratio,look2=late,lookmix=.35*ratio+.65*v,
                  lookmix2=.45*late+.55*v,lookbelief=.55*late+.45*belief-.1*t,
                  lookuni=(late+fs['uniform'])*.5)
    return pc,fs
def outcome(b,u,cfg):
    keys=['old','stat','response','cb','temp']
    d,p,pb=blend(b,u,**{k:cfg[k] for k in keys if k in cfg})
    name=cfg['policy']
    pc,fs=factors(b,d,p,pb,name.startswith('look'))
    v=fs[name]
    return 5*b['patch']+d,pc,v,first(v,cfg['threshold'])
def configs():
    return [(0.,0.,0.),(0.,.22,0.),(0.,.40,0.),(.25,.15,0.),(.30,.28,.12),(.45,.15,.22),(.65,.15,.20),(.0,.15,.18)]
def explore(s,mode):
    u=pred(s,mode);b=base(s);rows=[]
    ref,ti,conf=prev(s)[0]
    refit,refac,refms=score(ref,ti)
    h,p,r,k=outcome(b,b['old'],dict(stat=.5,threshold=-.15,policy='axis'))
    assert np.array_equal(k,ti) and np.array_equal(h[k,A],ref)
    for old,stat,res in configs():
        d,p,pb=blend(b,u,old,stat,res)
        h=5*b['patch']+d
        pc,fs=factors(b,d,p,pb,True)
        labelacc=(h[ti,A]==Y).mean()
        for name,v in fs.items():
            for threshold in np.arange(-.8,.651,.05).round(3):
                at=first(v,threshold)
                y=h[at,A]
                it,ac,ms=score(y,at)
                rows.append([s,mode,old,stat,res,name,threshold,it,ac,ms,it-refit,100*(ac-refac),ms-refms,100*(labelacc-refac)])
    return pd.DataFrame(rows,columns='sid mode old stat response policy threshold itr acc ms di da dt labels'.split())
def rollup(a,keys):
    g=a.groupby(keys)
    d=g[['itr','acc','ms','di','da','dt','labels']].mean()
    for k in ['di','da']:
        d[k+'_min']=g[k].min()
        d[k+'_sd']=g[k].std()
    d['safe']=d.di-.25*d.di_sd
    return d.reset_index().sort_values('safe',ascending=False)
def summarize(mode):
    a=pd.concat([explore(s,mode) for s in range(1,6)])
    d=rollup(a,list(a.columns)[1:7])
    a.to_csv(ROOT/f'dev/stops_{mode}.csv.gz',index=False)
    d.to_csv(ROOT/f'dev/stopmean_{mode}.csv',index=False)
    print(mode,flush=True)
    for query in ['da>=0','da>=.7 and di_min>=0','da>=1.2 and da_min>=-.25']:
        print(query,d.query(query).drop_duplicates('policy').head(4).round(4).to_string(index=False),flush=True)
if __name__=='__main__':
    for mode in sys.argv[1:]:summarize(mode)
