"""Causally combine transfer evidence, per-person calibration, and waiting value.
All scoring functions take predicted patches and learned constants. The scoring grid runs on S1-5 only.
"""
from quality5 import *
import pace5 as pace
from dataclasses import dataclass,asdict,replace
@dataclass(frozen=True)
class Policy:
    head:str='duel+full'
    previous:float=.23
    innovation:float=.34
    support:float=.30
    signal:str='plain'
    coefficient:float=1.12
    extra:float=.0
    personal:float=.44
    posterior:str='ensemble'
    personal_label:float=.0
    temp:float=1.
    bias:float=.0
    history:float=.0
    speed:str='real'
    geom:float=.46
    pace:float=.50
    fee:float=.011
    val:float=.78
    severity:str='axis'
    balance:float=.10
    time:float=.09
    prob:float=.0
    block:float=1.
    q:float=.92
def sources(s):
    b,o,base=assemble(s)
    with np.load(C/f'cache/readout{s:02}.npz') as a:pers=dict(a)
    pers['ensemble']=.48*pers['net']+.52*pers['rich']
    pers['softnet']=.65*pers['soft']+.35*pers['net']
    a=np.load(covpath(s))
    y=.55*a[0]+.45*a[1];alts=alternatives(y)
    alts.update(none=np.zeros_like(y[...,0]),sep=.125*y[...,0]+.12*y[...,4]+.040*y[...,12],
                early=.12*y[...,0]+.09*y[...,1]+.09*y[...,6],
                fullq=.09*y[...,0]+.09*y[...,1]+.07*y[...,4]+.08*y[...,8]+.073*y[...,12],
                univ=.10*y[...,0]+.06*y[...,2]+.12*y[...,7]+.10*y[...,9])
    with np.load(pace.path_pace(s)) as a:st=dict(a)
    reliability=(1.-st['hit']-st['expected']).mean((0,2,3))/.04
    fac=reliability.clip(-2.4,2.4)[np.arange(3600)//200][None,:]
    return dict(s=s,b=b,o=o,base=base,pers=pers,corr=alts,st=st,fac=fac,heads={},dist={})
def getx(sources,name):
    if name not in sources['heads']:
        sources['heads'][name]=getpred(sources['s'],name)
    return sources['heads'][name]
def posterior(bank,cf):
    b,o=bank['b'],bank['o']
    x=getx(bank,cf.head)
    share=cf.previous
    lp=(1.-share)*x[:,:,:5]+share*o['raw']
    pb=(1.-share)*x[:,:,5]+share*o['pb']
    if cf.block!=1.:
        tot=pb**cf.block;pb=tot/(tot+(1-pb).clip(0.)**cf.block)
    raw=.52*o['ar']
    corr=cf.coefficient*bank['corr'][cf.signal]
    personal=bank['pers'][cf.posterior]
    if cf.extra:
        if 'trace' not in bank:
            bank['trace']=np.mean([np.load(C/('dev' if bank['s']<=5 else 'final')/f'trace_{k}_{bank["s"]:02}.npy').mean(0) for k in ['inc','resid']],0)
        extra=cf.extra*bank['trace']
    else:extra=0.
    v=(1.-cf.extra)*((.96-cf.innovation)*lp+.04*o['z']+cf.innovation*raw+corr)+extra+cf.personal_label*personal
    logits=(1.-cf.extra)*((1.-cf.support)*lp+cf.support*raw+corr)+extra+cf.personal*personal
    if cf.history:
        score=np.zeros_like(v)
        state=np.zeros_like(v[0])
        for j in range(len(score)):
            if j:
                same=o['p'][j]==o['p'][j-1]
                state=np.where(same[:,None],.45*state+.55*center(v[j-1]),0.)
                score[j]=state
        v+=cf.history*score
        logits+=cf.history*score
    v[:,:,4]+=cf.bias;logits[:,:,4]+=cf.bias
    p=softmax(logits/cf.temp,axis=-1)
    return v.argmax(2),p,pb,v
def dynamics(bank,post,cf):
    b,o=bank['b'],bank['o']
    d,p,pb,v=post
    if cf.geom:
        if cf.speed not in bank['dist']:
            bank['dist'][cf.speed]=pace.progression(o,bank['st'],cf.speed)
        b=dict(b,dist=(1.-cf.geom)*b['dist']+cf.geom*bank['dist'][cf.speed])
    config=dict(DEFAULT,quality='dp_'+str(cf.fee),duration=cf.pace,weight=cf.val,severity=cf.severity,time=cf.time)
    w=option.value(b,d,p,pb,config)
    raw=option.rule(b,d,p,pb,w,config)
    pc=take(p,d)*pb
    if cf.prob:
        firstpass=np.log((1.-pc+.002)/.10)-.16*(MS[:,None]/250.-1.)
        raw=(1.-cf.prob)*raw+cf.prob*firstpass
    raw+=cf.balance*bank['fac']
    return raw
def predict5(bank,cf):
    post=posterior(bank,cf)
    d,p,pb,v=post
    h=bank['o']['p']*5+d
    risk=dynamics(bank,post,cf);at=first(risk,cf.q)
    return h,take(p,d)*pb,risk,at,d,p,pb,v
def candidates():
    base=Policy()
    for key in ['none','fisher','rich','harm','pos','latent','mix','plain','sep','early','fullq','univ']:
        for coeff in ([0.] if key=='none' else [.72,1.14,1.50]):
            for w in [0.,.50]:
                yield 'signal',replace(base,signal=key,coefficient=coeff,personal=w)
    for attr,values in dict(previous=[0.,.10,.36,.52],innovation=[.08,.19,.44,.58,.72],
        support=[0.,.14,.48,.63,.80],personal=[0.,.22,.65,.86],
        personal_label=[-.12,.14,.30,.53],temp=[.75,.88,1.12,1.28],bias=[-.14,-.06,.06,.14],
        history=[-.22,-.10,.08,.21],speed=['fisher','relative','raw','emp','person'],
        geom=[0.,.78,1.],pace=[.24,.35,.74,1.12],fee=[.006,.017,.024],
        val=[.0,.25,.46,.63,.91,1.],severity=['uniform','center','patch'],
        balance=[-.15,0.,.22,.32],time=[-.35,-.12,.0,.24,.42],
        prob=[-.3,.23,.5,.8,1.],block=[.63,.84,1.24,1.56],posterior=['net','rich','softnet','soft','temp'],
        head=['simple','duel','full','lite','duel+full+simple+lite','simple+duel+full']).items():
        for v in values:yield attr,replace(base,**{attr:v})
    yield 'anchor',base
def report(tag):
    frames=pd.concat([pd.read_csv(C/f'dev/{tag}{s}.csv') for s in range(1,6)])
    h=frames.groupby(['id','key','q'])[['itr','acc','ms','di','da','dt','label_gain','mean_fixed_gain']].mean()
    h0=frames.groupby(['id','key','q'])[['da','di']].min()
    h['worst_da']=h0.da;h['worst_di']=h0.di
    h=h.reset_index()
    h['pooled']=h.groupby('id').itr.transform(lambda x:x.rolling(5,center=True,min_periods=1).mean())
    h=h.sort_values('pooled',ascending=False)
    h.to_csv(C/f'dev/{tag}_mean.csv',index=False)
    for floor in [.0,.5,.88]:
        ret=h[h.da>=floor].drop_duplicates('key').iloc[:5]
        print(ret[['id','key','q','itr','acc','ms','di','da','pooled','worst_da']].round(4).to_string(index=False))
def search(tag,seq,qs):
    options=list(seq)
    out=C/f'dev/{tag}_list.json'
    text=json.dumps([dict(key=k,params=asdict(cf)) for k,cf in options],indent=1)
    if out.exists():assert text==out.read_text()
    else:out.write_text(text)
    tic=time.time()
    for s in range(1,6):
        path=C/f'dev/{tag}{s}.csv'
        if path.exists():continue
        bank=sources(s);rows=[]
        for i,(name,cf) in enumerate(options):
            h,pc,r,at,d,p,pb,v=predict5(bank,cf)
            rows+=ratecurves(s,h,r,bank['base'],dict(id=i,key=name),qs)
        pd.DataFrame(rows).to_csv(path.with_suffix('.new'),index=False)
        path.with_suffix('.new').replace(path)
        print(tag,s,len(rows),round(time.time()-tic,1),flush=True)
    report(tag)
if __name__=='__main__':search('blend',candidates(),np.arange(.05,1.7,.035).round(3))
