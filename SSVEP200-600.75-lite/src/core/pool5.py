"""Full probability field and permission to switch patch. Different posterior calibration for confidence and decisions."""
from cross5 import *
import all5,retina5
ANCHOR=Cross(template='fusion',w=.255)
@dataclass(frozen=True)
class Whole:
    cfg:Cross=ANCHOR
    support:float=.52
    other:float=1.
    local:float=.0
    timely:float=.0
    power:float=1.
def from_dict(d):
    item=d.copy()
    cfg=item.pop('cfg').copy()
    return Whole(Cross(cfg=Policy(**cfg.pop('cfg')),**cfg),**item)
def field(x,g):
    idx=(np.arange(len(g))[:,None],np.arange(g.shape[1]),g)
    # Full precision on the other 195 labels even if current patch has almost unit mass.
    z=x[idx].astype('float64')
    lp=log_softmax(z,axis=-1)
    y=x.reshape(*g.shape,200).copy()
    y.reshape(*x.shape)[idx]=-np.inf
    rival=y.argmax(2)
    gp=logsumexp(z,axis=-1);out=logsumexp(y,axis=-1)
    top=np.exp(np.minimum(0.,take(y,rival)-out))
    pb=expit(gp-out)
    return dict(pb=pb,lp=lp,rival=rival,share=top)
def add_field(row):
    f=np.load(all5.out(row['s']))
    row['field']=field(f,row['o']['p'])
def transfer(y):
    names=json.loads((C/'assets/transfer_features.json').read_text())
    a=dict(zip(names,np.moveaxis(y,-1,0)))
    q=a['auxiliary']
    a['blend']=q-.12*a['norm']
    a['prior']=.68*q+.32*a['project']
    a['shrink']=.82*q+.10*a['project']+.08*a['partial']
    a['marg']=.60*q+.40*a['marginal']
    return a
def add_transfer(row):
    y=np.load(retina5.link_path(row['s']))
    a=transfer(.66*y[0]+.34*y[1])
    row['trans'].update(a)
    u=row['trans']
    for f in ['auxiliary','shrink','blend','marg','four','gaze']:
        u[f+'_self']=.75*u[f]+.25*u['selfproj']
    for f in ['weak6','weak24','weak66','physical6','physical24','physical66','aux6','aux24','aux66']:
        for v in [.08,.27]:
            u[f'add_{f}_{v}']=a['auxiliary']+v*a[f]
def wholedata(s,links=True):
    row=crossdata(s)
    add_field(row)
    if links:add_transfer(row)
    return row
def full_posterior(row,cf):
    d,p,pb,v=post(row,cf.cfg)
    return combine(row,cf,d,p,pb,v)
def combine(row,cf,d,p,pb,v):
    f=row['field'];g=row['o']['p']
    pb=(1.-cf.support)*pb+cf.support*f['pb']
    if cf.power!=1.:
        pb=expit(cf.power*(np.log(pb.clip(1.e-10))-np.log((1.-pb).clip(1.e-10))))
    if cf.local:
        v=(1.-cf.local)*v+cf.local*f['lp']
        d=v.argmax(2)
        p=softmax((1.-cf.local)*np.log(p.clip(1.e-12))+cf.local*f['lp'],axis=2)
    raw=take(p,d)*pb
    best=(1.-pb)*f['share']
    switch=best>cf.other*take(softmax(v,axis=-1),d)*pb if cf.other>0 else np.zeros_like(raw,bool)
    h=np.where(switch,f['rival'],g*5+d)
    confidence=np.where(switch,best,raw)
    r=dynamics(row,(d,p,pb,v),cf.cfg.cfg)
    if cf.timely:
        r=r+cf.timely*np.log((1.002-confidence)/(1.002-raw))
    return h,confidence,r,first(r,cf.cfg.cfg.q),d,p,pb,v
def grid200():
    for support in [.0,.3,.5,.72,1.]:
        for sharp in [.82,1.,1.28]:
            for switch in [-1.,1.]:
                yield 'mix' if switch>0 else 'keep',Whole(support=support,other=switch,power=sharp)
    for w in [.46,.78]:
        for mode in [.0,.07,.17,.36]:
            for k in [1.,1.92]:
                for v in [.0,1.,2.2]:yield 'local',Whole(support=w,local=mode,other=k,timely=v)
def gridlayout():
    for name in ['auxiliary','four','none','random','diag','gaze','vertical','horizontal','nolag','blend','prior','marg','shrink','auxiliary_self',
                 'blend_self','shrink_self','marg_self','four_self','gaze_self']:
        for w in [.16,.25,.34]:
            for u in [.14,.235]:
                yield name,Whole(replace(ANCHOR,template=name,w=w,u=u))
    for f in ['weak6','weak24','weak66','physical6','physical24','physical66','aux6','aux24','aux66']:
        for v in [.08,.27]:yield f,Whole(replace(ANCHOR,template=f'add_{f}_{v}'))
    yield 'baseline',Whole()
def devsearch(tag,seq,qs,links=True):
    models=list(seq)
    out=C/f'dev/{tag}_list.json'
    text=json.dumps([dict(key=k,params=asdict(cf)) for k,cf in models],indent=1)
    if out.exists():assert text==out.read_text()
    else:out.write_text(text)
    tic=time.time()
    for s in range(1,6):
        path=C/f'dev/{tag}{s}.csv'
        if path.exists():continue
        row=wholedata(s,links);rows=[]
        for i,(name,cf) in enumerate(models):
            h,pc,r,at,d,p,pb,v=full_posterior(row,cf)
            rows+=ratecurves(s,h,r,row['base'],dict(id=i,key=name),qs)
        pd.DataFrame(rows).to_csv(path.with_suffix('.new'),index=False)
        path.with_suffix('.new').replace(path)
        print(tag,s,len(rows),round(time.time()-tic,1),flush=True)
    report(tag)
if __name__=='__main__':
    key=sys.argv[1]
    devsearch(key,grid200() if key=='whole' else gridlayout(),np.arange(.2,1.39,.025).round(3),key!='whole')
