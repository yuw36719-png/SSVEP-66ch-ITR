"""Paired subject-level reporting. Never fit a classifier or choose a threshold here."""
from core import *
from itertools import product
T=ROOT/'tables'
TRACK=['old_fast','old_primary','main','sprint','conservative','new_labels','new_time',
       'pair_flat','pair_scramble','pair_untyped','pair_nodist','without_dp','constant_speed','uniform','hierarchy','all200']
DETAIL=['old_fast','old_primary','main','sprint','conservative','new_labels','new_time','pair_flat','pair_scramble','without_dp']
PROPORTION=['acc','center','periphery','within','patch','limit']
SIGNAL=['cross','same','opposite','orthogonal','center_miss','false_center','hits']
COLS=['itr','acc','ms','serial','period','pure','f1','ece','p50','p90','p95','center_ms','periphery_ms']+PROPORTION[1:]+SIGNAL
def save(a,name):
    if not isinstance(a,pd.DataFrame):a=pd.DataFrame(a)
    a.to_csv(T/(name+'.csv'),index=False)
def groups(a,keys,cols):
    g=a.groupby(keys)[cols].agg(['mean','std'])
    g.columns=['_'.join(z) for z in g.columns]
    return g.reset_index()
def assess(y,h,ms,q):
    y=y.astype(int);h=h.astype(int);g=h//5==y//5
    hit=h==y;ctr=y%5==4;ret=h%5==4
    opp=g&~ctr&~ret&(np.abs(h%5-y%5)==2)
    orth=g&~ctr&~ret&~opp&~hit
    cm=g&ctr&~ret;fc=g&~ctr&ret
    assert np.all(hit.astype(int)+(~g)+opp+orth+cm+fc==1)
    return dict(**metrics(y,h,q,ms),hits=hit.sum(),within=hit[g].mean(),patch=g.mean(),center=hit[ctr].mean(),
                periphery=hit[~ctr].mean(),center_ms=ms[ctr].mean(),periphery_ms=ms[~ctr].mean(),
                cross=(~g).sum(),same=(g&~hit).sum(),center_miss=cm.sum(),false_center=fc.sum(),
                opposite=opp.sum(),orthogonal=orth.sum(),limit=(ms==500).mean(),p50=np.median(ms),
                p90=np.percentile(ms,90),p95=np.percentile(ms,95))
def cohort(s):return 'dev' if s<=5 else 'history'
def records():
    subjects=[];sequential=[];trials=[];changes=[];fixed=[];conf=[];direction=[];byblock=[];proof=[]
    for s in range(1,16):
        path=folder(s)
        f=np.load(path/f'decisions{s:02}.npz');names=f['models'].tolist()
        assert np.array_equal(f['truth'],Y)
        assert len(set(names))==len(names)
        data={m:(f['pred'][j].astype(int),f['ms'][j].astype(int),f['confidence'][j]) for j,m in enumerate(names)}
        assert all(np.isin(tm,MS).all() for _,tm,_ in data.values())
        row=dict(sid=s,block=A//200+1,target=Y+1)
        ref=data['old_fast']
        fixed.append(pd.read_csv(path/f'fixed{s:02}.csv').assign(cohort=cohort(s)))
        proof.append(pd.read_csv(path/f'proof{s:02}.csv.gz'))
        for name,(h,tm,pr) in data.items():
            meta=dict(sid=s,model=name,cohort=cohort(s))
            r=assess(Y,h,tm,pr)
            subjects.append({**meta,**r})
            sequential.append({**meta,**assess(Y[-200:],h[-200:],tm[-200:],pr[-200:])})
            if name not in TRACK:continue
            if name in DETAIL:
                row[name+'_pred']=h+1;row[name+'_ms']=tm;row[name+'_conf']=pr
            hit=h==Y;orr=ref[0]==Y
            changes.append(dict(**meta,rescue=sum(hit&~orr),loss=sum(~hit&orr),
                       earlier=(tm<ref[1]).sum(),later=(tm>ref[1]).sum(),equal=(tm==ref[1]).sum(),
                       mean_saved=(ref[1]-tm).mean(),changed=(h!=ref[0]).sum()))
            g=h//5==Y//5
            matrix=np.bincount(Y[g]%5*5+h[g]%5,minlength=25).reshape(5,5)
            for j in range(5):
                ok=Y%5==j
                direction.append(dict(**meta,direction=j,acc=hit[ok].mean(),hits=int(hit[ok].sum()),n=int(ok.sum()),
                        within=hit[ok&g].mean(),ms=tm[ok].mean(),cross=int((ok&~g).sum())))
                conf.extend(dict(**meta,truth=j,pred=k,count=int(matrix[j,k])) for k in range(5))
            if name in DETAIL:
                for k in range(18):
                    ii=slice(200*k,200*k+200)
                    byblock.append(dict(**meta,block=k+1,hits=hit[ii].sum(),ms=tm[ii].mean(),acc=hit[ii].mean()))
        trials.append(pd.DataFrame(row))
    subjects,seq,changes=pd.DataFrame(subjects),pd.DataFrame(sequential),pd.DataFrame(changes)
    save(subjects,'subjects');save(seq,'lastblock')
    save(groups(seq,['cohort','model'],COLS),'lastblock_summary')
    save(groups(subjects,['cohort','model'],COLS),'summary')
    save(groups(subjects,['model'],COLS),'all15')
    save(pd.concat(trials),'trials')
    save(pd.concat(proof),'proofs')
    save(changes,'changes');save(byblock,'blocks')
    cf=pd.DataFrame(conf);save(cf,'confusions')
    save(cf.groupby(['cohort','model','truth','pred'],as_index=False)['count'].sum(),'confusion_sum')
    ds=pd.DataFrame(direction);save(ds,'directions')
    save(groups(ds,['cohort','model','direction'],['acc','ms','hits','within','cross']),'direction_summary')
    tt=pd.concat(fixed,ignore_index=True)
    save(tt,'fixed')
    save(groups(tt,['cohort','model','ms'],['acc','itr','serial','within','f1','ece','hits','center','periphery','patch']),'fixed_summary')
    return subjects,seq,changes
SIGNS=np.array(list(product([-1.,1.],repeat=10)))
IX=np.random.default_rng(20261213).integers(10,size=(50000,10))
def intervals(x):
    assert len(x)==10
    mu=x.mean();sd=x.std(ddof=1)
    lo,hi=np.percentile(x[IX].mean(1),[2.5,97.5])
    p=(np.abs(SIGNS@x/10.)>=abs(mu)-1.e-10).mean()
    return dict(delta=mu,lo=lo,hi=hi,sd=sd,dz=mu/sd if sd>0. else np.nan,p=p,
                positive=int((x>1.e-10).sum()),negative=int((x<-1.e-10).sum()),minimum=x.min(),maximum=x.max(),
                leave_one_min=((x.sum()-x)/9).min(),leave_one_max=((x.sum()-x)/9).max())
def paired(df,seq):
    rows=[]
    def make(data,scope,tag,base,cols):
        for k in cols:
            scale=100 if k in PROPORTION else 1
            vals=(data[k,tag]-data[k,base]).to_numpy()*scale
            rows.append(dict(scope=scope,model=tag,baseline=base,metric=k,**intervals(vals)))
    d=df[df.cohort=='history'].pivot(index='sid',columns='model',values=COLS)
    assert list(d.index)==list(range(6,16))
    last=seq[seq.cohort=='history'].pivot(index='sid',columns='model',values=COLS)
    for tag in d['itr'].columns:
        if tag!='main':make(d,'history','main',tag,['itr','acc','ms','within','same','serial','period','f1','ece'])
    for tag in ['sprint','conservative','new_labels','new_time','old_primary','new_head_old_rule','old_head_new_rule','no_label_blend','all200']:
        make(d,'history',tag,'old_fast',['itr','acc','ms','within','same','serial','period'])
    make(d,'history','main','old_fast',[k for k in COLS if k not in ['itr','acc','ms','within','same','serial','period','f1','ece']])
    for tag in ['main','sprint','conservative']:
        make(last,'B18',tag,'old_fast',['itr','acc','ms','serial','within'])
    e=pd.DataFrame(rows)
    # Secondary ablation family. Compute Holm-adjusted p-values for 10 ITR comparisons.
    controls=['pair_flat','pair_scramble','pair_untyped','pair_nodist','pair','uniform','constant_speed','without_dp','hierarchy','old_head_new_rule']
    c=e[(e.scope=='history')&(e.model=='main')&(e.metric=='itr')&e.baseline.isin(controls)].sort_values('p')
    assert len(c)==len(controls)
    e.loc[c.index,'holm']=np.minimum(1,np.maximum.accumulate(c.p.to_numpy()*np.arange(len(c),0,-1)))
    save(e,'paired')
    by=pd.DataFrame(index=d.index)
    for tag in TRACK:
        for k in ['itr','acc','ms','hits','same','within','serial','period','cross']:
            by[tag+'_'+k]=d[k,tag]
            if tag in ('main','sprint','conservative'):by[tag+'_d'+k]=(d[k,tag]-d[k,'old_fast'])*(100 if k in PROPORTION else 1.)
    save(by.reset_index(),'by_subject')
    return e
def evaluate():
    lock=lockcheck()
    df,last,changes=records()
    pairs=paired(df,last)
    hist=df[df.cohort=='history']
    g=hist.groupby('model')
    results=g[['acc','ms','itr','serial','period','within','f1','ece']].mean()
    results['hits']=g.hits.sum()
    assert results.loc['old_fast','hits']==31871 and results.loc['old_primary','hits']==32108
    assert abs(results.loc['old_fast','itr']-530.51436)<1.e-4
    assert abs(results.loc['old_primary','itr']-527.83934)<1.e-4
    y=results.loc['old_fast']
    for k in ['acc','ms','itr','hits','serial','period','within']:
        results['d_'+k]=(results[k]-y[k])*(100 if k in PROPORTION else 1.)
    results['meets_fast']=(results.hits>=31871)&(results.itr>y.itr)
    results['meets_both']=results.meets_fast&(results.hits>=32108)
    save(results.reset_index(),'headline')
    print(results.loc[['old_fast','old_primary','main','sprint','conservative','new_labels','new_time']].round(5).to_string())
    print(pairs.query('model=="main" and baseline=="old_fast" and scope=="history"').head(5).round(5).to_string(index=False))
if __name__=='__main__':evaluate()
