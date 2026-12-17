"""All 5 original thresholds crossed with the 4 prespecified transfer variants, diagnostic only."""
from stats5 import *
import lopo5,datetime
TAGS=['main','templates14','heads14','both14']
STOPS={'cautious':.45,'conservative':.70,'main':.85,'fast':1.00,'sprint':1.18}
LOCK=C/'transfer_grid_lock.json'
def source():
    keys=['TRANSFER_GRID.md','fixed_lock.json','secondary_lock.json','lopo5.py','transfer_grid6.py','stats5.py','score5.py']
    keys += [f'expanded/expanded{s:02}.npz' for s in range(1,16)]
    return {k:sha(C/k) for k in keys}
def file(s):return C/f'decisions/grid{s:02}.npz'
def lock():
    assert sha(C/'TRANSFER_GRID.md')=='8affff76c2459b3f77008b59047c3e22c9c23db7ca77658cfaebcc0c79dd541b'
    assert not LOCK.exists() and not any(file(i).exists() for i in range(1,16))
    assert all(variants(BASE)[n]==edit(BASE,dict(q=q)) for n,q in STOPS.items())
    z=dict(created=datetime.datetime.now(datetime.timezone.utc).isoformat(),modes=TAGS,thresholds=STOPS,source=source(),
            use='Post hoc sensitivity only. No selection of models or threshold.')
    LOCK.write_text(json.dumps(z,indent=2)+'\n')
    print('threshold sensitivity',sha(LOCK))
def estimate(s):
    md=json.loads(LOCK.read_text())
    assert md['source']==source() and md['modes']==TAGS and md['thresholds']==STOPS
    assert not file(s).exists()
    a=wholedata(s);y=np.load(lopo5.templatepath(s))
    v=.66*y[0]+.34*y[1];template=v[...,0]+.27*v[...,1]
    key=BASE.cfg.cfg.head
    head=np.mean([np.load(lopo5.temp(t,s)).mean(0) for t in key.split('+')],0)
    records=[]
    for tag in TAGS:
        row=dict(a,last={})
        if tag in ('templates14','both14'):row['trans']={BASE.cfg.template:template}
        if tag in ('heads14','both14'):row['heads']={key:head}
        h,p,r,_=full_posterior(row,BASE)[:4]
        records.append((h,p,r))
    h,p,r=[np.stack(z) for z in zip(*records)]
    q=np.array(list(STOPS.values()),dtype=r.dtype)
    assert h.shape==p.shape==r.shape==(4,25,3600) and np.isfinite(p).all() and np.isfinite(r).all()
    t0=np.stack([[first(x,u) for u in q] for x in r])
    lab=h[np.arange(4)[:,None,None],t0,A]
    tm=MS[t0]
    assert (np.diff(t0,axis=1)<=0).all()
    with np.load(package(s)) as old:
        indices=[old['models'].tolist().index(u) for u in STOPS]
        assert np.array_equal(old['pred'][indices],lab[0]) and np.array_equal(old['ms'][indices],tm[0])
    with np.load(lopo5.EX/f'expanded{s:02}.npz') as ext:
        assert np.array_equal(ext['pred'],lab[:,2]) and np.array_equal(ext['ms'],tm[:,2])
    save_atomic(file(s),models=np.array(TAGS),policies=np.array(list(STOPS)),q=q,h=h.astype('u1'),r=r,
                p=p.astype('f'),pred=lab.astype('u1'),ms=tm.astype('u2'))
    print('grid stored',s,r.dtype,flush=True)
def collect():
    rows=[];summ=[];pairs=[]
    for s in range(1,16):
        with np.load(package(s)) as z:
            j=z['models'].tolist().index('prior')
            prior=(z['pred'][j],z['ms'][j],z['confidence'][j])
        with np.load(file(s)) as f:
            z=dict(f)
        for part,b in [('all18',slice(None)),('last',slice(-200,None))]:
            a=assess(Y[b],prior[0][b].astype(int),prior[1][b].astype(int),prior[2][b])
            rows.append(dict(sid=s,model='prior',policy='prior',threshold=np.nan,part=part,**a))
            for i,name in enumerate(TAGS):
                for j,(policy,q) in enumerate(STOPS.items()):
                    y=z['pred'][i,j].astype(int);ms=z['ms'][i,j].astype(int);t0=ms//20-1
                    a=assess(Y[b],y[b],ms[b],z['p'][i,t0,A][b])
                    rows.append(dict(sid=s,model=name,policy=policy,threshold=q,part=part,**a))
    df=pd.DataFrame(rows)
    for part,v in df.groupby('part'):
        for scope,ids in GROUPS.items():
            detail=v[v.sid.isin(ids)]
            def pick(n,t):return detail[(detail.model==n)&(detail.policy==t)].sort_values('sid')
            old=pick('prior','prior');primary=pick('main','main')
            for n in TAGS:
                for pol,q in STOPS.items():
                    a=pick(n,pol);plain=pick('main',pol)
                    assert a.sid.tolist()==plain.sid.tolist()==ids
                    key=dict(part=part,scope=scope,model=n,policy=pol,threshold=q)
                    z=dict(**key,subjects=len(ids),trials=a.trials.sum())
                    for k in KEYS:
                        z[k]=a[k].sum() if k in COUNT else a[k].mean()
                    for ref,b in [('prior',old),('main',primary),('matched',plain)]:
                        for metric in ['itr','acc','ms','center','periphery']:
                            x=(a[metric].to_numpy()-b[metric].to_numpy())*(100 if metric in RATE else 1)
                            z[ref+'_'+metric]=x.mean()
                            if metric in ['acc','itr']:z[ref+'_'+metric+'_wins']=int((x>0).sum())
                            if scope=='history' and not ((n=='main' and ref=='matched') or (n=='main' and pol=='main' and ref=='main')):
                                pairs.append(dict(**key,ref=ref,metric=metric,**ci(x)))
                    summ.append(z)
    aggregate=pd.DataFrame(summ);tests=pd.DataFrame(pairs);tests['holm15']=np.nan
    for m in ['itr','acc']:
        t=tests[(tests.ref=='matched')&(tests.part=='all18')&(tests.metric==m)].sort_values('p')
        assert len(t)==15
        tests.loc[t.index,'holm15']=np.minimum(1.,np.maximum.accumulate(t.p.to_numpy()*np.arange(15,0,-1)))
    write('grid_subjects',df);write('grid_summary',aggregate);write('grid_paired',tests)
    print(aggregate.query("scope=='history' and part=='all18'")[['model','threshold','itr','acc','ms','hits','main_itr','main_acc']].round(5).to_string(index=False))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='lock':lock()
    elif mode=='measure':
        for s in map(int,sys.argv[2:]):estimate(s)
    elif mode=='report':collect()
    else:raise KeyError(mode)
