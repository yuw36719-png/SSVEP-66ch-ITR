"""Patient-independent weights are absent here. Only a shared, development-selected formula and subject-specific fits.
Programmatic separation of score construction from later comparison to the previous models.
"""
from pool5 import *
@dataclass(frozen=True)
class Individual:
    tdca:float=.24
    skip:float=.14
    logtemp:float=.0
    pos:float=0.
    drift:float=.0
    calibrate:float=.56
    label:float=.0
    state:float=.24
    prior:float=.24
    cov:float=1.
    power:float=.16
    gap:float=.43
    block:float=1.
    val:float=.76
    pace:float=.57
    balance:float=.13
    temp:float=1.
    time:float=.24
    threshold:float=.85
def data0(s):
    guard5(s)
    cols=['patch','z','pr','q','risk','c']
    b=dict(zip(cols,old_data(s,cols)))
    b['patch']=b['patch'].astype(int)
    with np.load(ROOT/f'cache/res{s:02}.npz') as f:
        v=f['v'];b['skip']=v[:,:,:,[1,7,10,11,18,24,27,28,35,41]].mean(-1)
        b['dist']=f['dist'].clip(.0)
    ds=[];cs=[];geom=[];full=[]
    for j in range(3):
        with np.load(path(s,j)) as f:
            ds.append(f['d']);cs.append(f['c']);geom.append(f['dist']);full.append(f['full'])
    ds=np.stack(ds);cs=np.stack(cs)
    a=calibrated(None,ds,cs,5)
    obs=cs[:,:,:,0].mean(0).clip(.55,2.6)
    old=dict(ar=a*.52,qrel=obs,p=b['patch'],geom=np.mean(geom,0))
    raw=(.5*full[0]+.3*full[1]+.2*full[2]).reshape(25,3600,40,5)
    x=raw.amax(3) if hasattr(raw,'amax') else raw.max(3)
    p=old['p']
    ext=take(x,p)-np.max(np.where(np.arange(40)==p[...,None],-np.inf,x),2)
    slope=(275./(MS[:,None]+125.))**.36
    ar=ext*slope*.51
    old['arblock']=ar.clip(-15.,15.)
    y=np.load(covpath(s))
    signal=alternatives(.55*y[0]+.45*y[1])['plain']
    # Indices 6,7,11:17 are personal regressors or pure single-query covariance.
    # No donor columns, neural transfer scores or old donor-calibrated outputs are used.
    a=np.load(file_changes(s),mmap_mode='r')
    cols=[6,7,11,12,13,14,15,16]
    w=(.65*a[0,...,cols]+.35*a[1,...,cols])
    assert w.shape==(8,25,3600,5)
    personal=.46*w[0]+.54*w[1]
    local=.46*w[2]+.30*w[5]+.24*w[6]
    with np.load(C/f'cache/readout{s:02}.npz') as f:
        fitted=.45*f['net']+.55*f['rich']
    with np.load(pace.path_pace(s)) as f:
        fac=(1.-f['hit']-f['expected']).mean((0,2,3))/.04
    fac=fac.clip(-2.4,2.4)[A//200][None,:]
    return dict(b=b,o=old,fac=fac,st={},dist={},prior=personal,local=local,signal=signal,individual=fitted)
def own_post(row,c):
    o=row['o'];b=row['b']
    v=c.tdca/3*b['z']+c.skip*.50*b['skip']+(1.-c.tdca-c.skip)*o['ar']
    p0=row['individual']
    weight=(275./(MS[:,None,None]+125.))**c.drift
    z=(v+c.cov*row['signal']+c.state*row['local']+c.prior*row['prior'])*weight
    z[:,:,4]+=c.pos
    # Only single-trial energy adjusts posterior scale.
    temp=c.temp*o['qrel']**c.power
    z1=(z+c.calibrate*p0)/temp[...,None]
    gp=b['c'][:,:,2]
    odds=(1.-c.gap)*(4.95*gp-.42)+c.gap*(o['arblock']-.60)
    pb=expit(c.block*odds)
    return (z+c.label*p0).argmax(2),softmax(z1,axis=2),pb,z
def own(row,c):
    post=own_post(row,c);d,p,pb,v=post
    r=dynamics(row,post,Policy(pace=c.pace,val=c.val,balance=c.balance,time=c.time))
    h=5*row['o']['p']+d
    return h,take(p,d)*pb,r,first(r,c.threshold),d,p,pb,v
def variants():
    q=Individual()
    yield 'default',q
    for k,seq in dict(tdca=[0.,.11,.18,.31,.45],skip=[0.,.08,.23,.34],pos=[-.16,-.08,.08,.16],
         drift=[-.4,-.22,-.09,.14,.3],calibrate=[0.,.24,.38,.80,1.,1.28],label=[-.15,.21,.42],
         state=[0.,.12,.35,.55],prior=[0.,.12,.36,.52],cov=[0.,.4,.76,1.3,1.68],
         power=[-.1,0.,.36,.64,1.],gap=[0.,.19,.32,.58,.77,1.],block=[.65,.8,1.34,1.7],
         val=[0.,.22,.42,.56,.91,1.],pace=[.27,.4,.78,1.12,1.55],balance=[-.22,0.,.24,.44],
         temp=[.78,.90,1.1,1.22,1.46],time=[-.12,0.,.1,.4,.57]).items():
        for v in seq:yield k,replace(q,**{k:v})
    for a,c in [(.24,.14),(.08,.12),(.16,.27),(.36,.07)]:
        for w in [.54,.84]:
            for tune in [.0,.75]:
                for strength in [.68,1.25]:
                    yield 'combo',replace(q,tdca=a,skip=c,val=w,calibrate=tune,cov=strength)
def ownsearch(opts,tag):
    out=C/f'dev/{tag}_list.json'
    q=list(opts);data=json.dumps([dict(key=k,params=asdict(item)) for k,item in q],indent=2)
    if out.exists():assert data==out.read_text()
    else:out.write_text(data)
    for s in range(1,6):
        dest=C/f'dev/{tag}{s}.csv'
        if dest.exists():continue
        row=data0(s)
        o=old5(s);at=first(o['r'],.25)
        base=o['h'][at,A],at
        rows=[]
        for i,(name,c) in enumerate(q):
            h,pc,r,*_=own(row,c)
            rows+=ratecurves(s,h,r,base,dict(id=i,key=name),np.arange(-.15,1.85,.025).round(4))
        pd.DataFrame(rows).to_csv(dest,index=False)
        print(tag,s,len(rows),flush=True)
    report(tag)
if __name__=='__main__':ownsearch(variants(),'own')
