"""Additional invariant transfer and current-trial adaptive likelihood. Maps are fitted on known donor data."""
from revised5 import *
@dataclass(frozen=True)
class Cross:
    cfg:Policy=REF
    template:str='mix'
    w:float=.24
    state:str='mix'
    u:float=.20
    probability:float=1.
    cap:float=4.
    level:float=.0
    phase:float=.0
def changes(y):
    vals=dict(zip(CHANGES,np.moveaxis(y,-1,0)))
    a=vals
    center=.39*a['shared']+.16*a['near']+.23*a['own']+.22*a['paired']
    mat=.45*a['full66']+.33*a['lagged']+.22*a['segments']
    transfer={'mix':center,'simple':.5*a['noise']+.5*a['proj'],'conditional':.50*a['paired']+.5*a['proj'],
              'personal':.55*a['self']+.45*a['selfproj'],'fusion':.76*center+.24*a['selfproj'],
              'shift':center-.14*a['shared_overlap'],'general':.5*a['shared']+.5*a['own'],
              'scramble':a['shuffled'],'control':a['amplitude']*0}
    adjust={'mix':mat,'all':.6*a['full66']+.4*a['local66'],'local':.58*a['lagged']+.42*a['segments'],
            'conservative':.34*a['mid']+.32*a['low11']+.34*mat,'naive':a['amplitude']}
    for d in [transfer,adjust]:
        d.update(vals)
    return transfer,adjust
def crossdata(s,use=True):
    r=sources(s)
    if use:
        y=np.load(file_changes(s))
        m=.65*y[0]+.35*y[1]
        r['trans'],r['state']=changes(m)
    r['last']={}
    return r
def correct(v,p,u,c):
    # Add only a contrast, with node-wise bounded effects in very noisy cases.
    if c.cap:u=c.cap*np.tanh(u/c.cap)
    v=v+u
    w=np.log(p.clip(1.e-12))+u*c.probability/c.cfg.temp
    if c.level:
        e=np.log((MS[:len(w),None,None]+120.)/280.)
        w*=np.exp(-e*c.level)
    return v,softmax(w,axis=-1)
def post(row,c):
    if row['last'].get('cf')!=c.cfg:
        row['last']=dict(cf=c.cfg,result=posterior(row,c.cfg))
    d,p,pb,v=row['last']['result']
    u=c.w*row['trans'][c.template]+c.u*row['state'][c.state]
    if c.phase:u=u*np.exp(c.phase*np.log(285./(MS[:,None,None]+130.)))
    v,p=correct(v,p,u,c)
    return v.argmax(2),p,pb,v
def answer(row,c):
    d,p,pb,v=post(row,c)
    h=row['o']['p']*5+d
    r=dynamics(row,(d,p,pb,v),c.cfg)
    return h,take(p,d)*pb,r,first(r,c.cfg.q),d,p,pb,v
def grid():
    c=Cross()
    for name in ['mix','shared','self','conditional','personal','simple','fusion','general','scramble','shift','proj','near','paired','noise','own','profile']:
        for w in [.135,.255,.37]:yield name,replace(c,template=name,w=w)
    for name in ['mix','all','lagged','segments','local','low11','full66','mid','naive','local66','conservative']:
        for u in [.10,.215,.32]:yield 'noise_'+name,replace(c,state=name,u=u)
    for w in [0.,.15,.26,.36]:
        for u in [0.,.125,.25]:
            yield 'combined',replace(c,w=w,u=u)
    for k,vals in dict(probability=[.0,.4,.75,1.33,1.65],cap=[.0,.55,1.2,2.2],phase=[-.65,-.32,.28,.56,.92],level=[-.28,-.12,.10,.22,.40]).items():
        for v in vals:yield k,replace(c,**{k:v})
def scan(tag,seq,qs):
    options=list(seq)
    out=C/f'dev/{tag}_list.json'
    text=json.dumps([dict(key=k,params=asdict(cf)) for k,cf in options],indent=1)
    if out.exists():assert text==out.read_text()
    else:out.write_text(text)
    tic=time.time()
    for s in range(1,6):
        path=C/f'dev/{tag}{s}.csv'
        if path.exists():continue
        bank=crossdata(s);rows=[]
        for i,(name,cf) in enumerate(options):
            h,pc,r,at,d,p,pb,v=answer(bank,cf)
            rows+=ratecurves(s,h,r,bank['base'],dict(id=i,key=name),qs)
        pd.DataFrame(rows).to_csv(path.with_suffix('.new'),index=False)
        path.with_suffix('.new').replace(path)
        print(tag,s,len(rows),round(time.time()-tic,1),flush=True)
    report(tag)
if __name__=='__main__':scan('cross',grid(),np.arange(.15,1.55,.025).round(4))
