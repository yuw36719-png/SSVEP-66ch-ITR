"""Frozen trial outcomes -> subject-level comparisons. No further fitting."""
from score5 import *
from stats4 import assess,cohort
from itertools import product
from functools import lru_cache
T=C/'tables'
GROUPS=dict(development=list(range(1,6)),history=list(range(6,16)),all=list(range(1,16)))
KEYS=['itr','acc','ms','cross','same','within','f1','ece','serial','period','pure','hits','center','periphery','patch',
      'center_miss','false_center','opposite','orthogonal','limit','p50','p90','p95','center_ms','periphery_ms']
RATE=['acc','within','f1','ece','center','periphery','patch','limit','fixed_at_main','fixed_at_prior']
COUNT=['same','cross','center_miss','false_center','orthogonal','opposite','hits','trials','rescue','loss','earlier','later',
       'correct_earlier','correct_later','changed','rescue_earlier','loss_earlier','switch','switch_help','switch_harm','main_hits','prior_hits']
TRACK=['main','prior','statistical','individual','conservative','fast','direct','flat','shuffled','untyped','nodist','mean',
       'new_time','new_labels','no_transfer','no_cov','no_trace','no_fisher','no_200','no_wait']
def write(name,x):
    if not isinstance(x,pd.DataFrame):x=pd.DataFrame(x)
    dest=T/name
    if not dest.suffix:dest=dest.with_suffix('.csv')
    x.to_csv(dest,index=False)
@lru_cache(maxsize=5)
def samplers(n):
    signs=np.asarray(list(product([-1,1],repeat=n)),dtype='f8')
    index=np.random.default_rng(20261213).integers(n,size=(100000,n))
    return signs,index
def ci(x):
    x=np.array(x,dtype='f8');n=len(x)
    signs,index=samplers(n);mu=x.mean();sd=x.std(ddof=1)
    p=(np.abs(signs@x/n)>=abs(mu)-1.e-10).mean()
    lo,hi=np.percentile(x[index].mean(1),[2.5,97.5])
    return dict(mean=mu,lo=lo,hi=hi,p=p,dz=(mu/sd if sd>1.e-12 else np.nan),sd=sd,positive=int((x>1.e-9).sum()),
          negative=int((x<-1.e-9).sum()),least=x.min(),most=x.max(),leave_min=((x.sum()-x)/(n-1)).min(),leave_max=((x.sum()-x)/(n-1)).max())
def changes(base,h,tm):
    y0,t0=base
    ok=h==Y;prior=y0==Y
    return dict(rescue=int((ok&~prior).sum()),loss=int((~ok&prior).sum()),changed=int((h!=y0).sum()),
        earlier=int((tm<t0).sum()),later=int((tm>t0).sum()),correct_earlier=int((ok&prior&(tm<t0)).sum()),
        correct_later=int((ok&prior&(tm>t0)).sum()),rescue_earlier=int((ok&~prior&(tm<t0)).sum()),
        loss_earlier=int((~ok&prior&(tm<t0)).sum()))
def principal(df):
    rows=[]
    for label,ids in GROUPS.items():
        x=df[df.sid.isin(ids)]
        base=x[x.model=='prior'].sort_values('sid')
        for tag,a in x.groupby('model'):
            z=a.sort_values('sid')
            assert list(z.sid)==list(base.sid)==ids
            row=dict(scope=label,model=tag,subjects=len(ids))
            for key in [*KEYS,'trials','fixed_at_main','fixed_at_prior',*changes((Y,A),Y,A).keys(),'main_hits','prior_hits']:
                if key not in z or z[key].isna().all():continue
                agg='sum' if key in COUNT else 'mean'
                row[key]=z[key].agg(agg)
                if key in KEYS or key.startswith('fixed_at_'):
                    row['d_'+key]=(row[key]-base[key].agg(agg))*(100. if key in RATE else 1.)
            row.update(acc_sd=z.acc.std(),itr_sd=z.itr.std(),ms_sd=z.ms.std(),itr_se=z.itr.sem(),
               wins=int((z.itr.to_numpy()>base.itr.to_numpy()).sum()),acc_wins=int((z.acc.to_numpy()>base.acc.to_numpy()).sum()),
               acc_losses=int((z.acc.to_numpy()<base.acc.to_numpy()).sum()),at_least_previous=row['hits']>=base.hits.sum(),
               over571=row['itr']>571.7435025649313,over579=row['itr']>579.5541367997843)
            rows.append(row)
    return pd.DataFrame(rows)
def data5(ids):
    subjects=[];last=[];trials=[];fixed=[];directions=[];mat=[];blocks=[];switches=[];time=[];traces=[];edit_count=[]
    for s in ids:
        ref=pd.read_csv(sb.U/f'baseline/S{s:02}.csv').query("arm=='winner'").sort_values(['block','target'])
        assert np.array_equal(ref.target.to_numpy()-1,Y) and np.array_equal(ref.block.to_numpy(),A//200+1)
        with np.load(package(s)) as f:a=dict(f)
        with np.load(detail(s)) as f:m=dict(f)
        with np.load(folder(s)/f'decisions{s:02}.npz') as f:old=dict(f)
        with np.load(folder(s)/f'stream{s:02}.npz') as f:r=dict(f)
        names=a['models'].tolist();assert len(names)==len(set(names))==66
        annotations={k:(a['pred'][j].astype(int),a['ms'][j].astype(int),a['confidence'][j]) for j,k in enumerate(names)}
        primary,main_ms=annotations['main'][:2]
        prev,prev_ms=annotations['prior'][:2]
        at=main_ms//20-1;pat=prev_ms//20-1
        assert np.array_equal(at,first(m['risk'],BASE.cfg.cfg.q)) and np.array_equal(pat,first(r['r'],.25))
        assert np.array_equal(primary,m['h'][at,A])
        for key,what in [('prior_care','conservative'),('prior_fast','sprint'),('direction','old_primary'),('direction_fast','old_fast')]:
            j=old['models'].tolist().index(what)
            annotations[key]=old['pred'][j].astype(int),old['ms'][j].astype(int),old['confidence'][j]
        annotations.update(statistical=(ref.pred.to_numpy()-1,ref.ms.to_numpy(),ref.confidence.to_numpy()),
            new_labels=(m['h'][pat,A].astype(int),prev_ms,m['confidence'][pat,A]),
            new_time=(r['h'][at,A].astype(int),main_ms,r['confidence'][at,A]))
        record=dict(sid=s,block=A//200+1,target=Y+1,group=m['group'][at,A].astype(int)+1,
              position=m['direction'][at,A].astype(int)+1,block_p=m['prob_group'][at,A],risk=m['risk'][at,A])
        primary_local=5*m['group'][at,A].astype(int)+m['direction'][at,A].astype(int)
        changed=primary_local!=primary
        switches.append(dict(sid=s,switch=changed.sum(),switch_help=(changed&(primary==Y)).sum(),
               switch_harm=(changed&(primary_local==Y)).sum(),still_wrong=(changed&(primary!=Y)&(primary_local!=Y)).sum()))
        for tag,(h,tm,c) in annotations.items():
            meta=dict(sid=s,model=tag,cohort=cohort(s))
            assert np.isin(tm,MS).all() and np.isfinite(c).all()
            item=dict(**meta,**assess(Y,h,tm,c),**changes((prev,prev_ms),h,tm))
            if tag in names:
                j=names.index(tag)
                for name,arr in [('main',a['on_main']),('prior',a['on_prior'])]:
                    vals=arr[j].astype(int)==Y
                    item['fixed_at_'+name]=vals.mean();item[name+'_hits']=vals.sum()
                for i,t0 in enumerate(MS):
                    hit=a['fixed_hits'][j,i];ok=a['fixed_block'][j,i]
                    fixed.append(dict(**meta,ms=t0,hits=hit,acc=hit/3600.,patch=ok/3600.,
                        within=hit/max(int(ok),1),cross=3600-int(ok),same=int(ok)-int(hit),
                        itr=60000*bits(hit/3600.)/(500+t0),serial=60000*bits(hit/3600.)/(640+t0)))
            subjects.append(item)
            last.append(dict(**meta,**assess(Y[-200:],h[-200:],tm[-200:],c[-200:])))
            if tag not in TRACK:continue
            if tag in ['main','prior','statistical','conservative','fast','individual','direct','flat','new_time','new_labels']:
                record[tag+'_pred']=h+1;record[tag+'_ms']=tm;record[tag+'_p']=c
            correct=h==Y;inside=h//5==Y//5
            for j in range(5):
                sel=Y%5==j;ok=sel&inside
                directions.append(dict(**meta,direction=j,hits=(correct&sel).sum(),n=sel.sum(),ms=tm[sel].mean(),
                    acc=correct[sel].mean(),within=correct[ok].mean(),cross=(sel&~inside).sum()))
                for z in range(6):
                    mask=ok&(h%5==z) if z<5 else sel&~inside
                    mat.append(dict(**meta,truth=j,pred=z,count=mask.sum()))
            for j in range(18):
                sel=slice(200*j,200*(j+1));n=correct[sel].sum()
                blocks.append(dict(**meta,block=j+1,acc=n/200.,hits=n,ms=tm[sel].mean(),itr=60000*bits(n/200.)/(500+tm[sel].mean())))
            for t0 in MS:
                sel=tm==t0
                time.append(dict(**meta,ms=t0,n=sel.sum(),hits=(sel&correct).sum(),acc=correct[sel].mean() if sel.any() else np.nan,
                                cum=(tm<=t0).mean(),same=(sel&~correct&inside).sum(),cross=(sel&~inside).sum()))
        for stage,comp in [('earlier',main_ms<prev_ms),('same',main_ms==prev_ms),('later',main_ms>prev_ms)]:
            for key,x,y in [('main',primary,main_ms),('prior',prev,prev_ms),('main_at_prior',m['h'][pat,A],prev_ms),('prior_at_main',r['h'][at,A],main_ms)]:
                hit=x==Y;inside=x//5==Y//5
                edit_count.append(dict(sid=s,stage=stage,model=key,n=comp.sum(),hits=(hit&comp).sum(),same=(~hit&comp&inside).sum(),
                    cross=(~inside&comp).sum(),ms_sum=y[comp].sum()))
        trials.append(pd.DataFrame(record))
        traces.append(pd.read_csv(T/f'proof{s:02}.csv'))
    return [pd.DataFrame(u) for u in [subjects,last,fixed,directions,mat,blocks,switches,time,edit_count]]+[pd.concat(trials),pd.concat(traces)]
def paired(df,sl):
    rows=[]
    for scope,ids in GROUPS.items():
        d=df[df.sid.isin(ids)].set_index(['model','sid']).sort_index()
        for name in d.index.levels[0]:
            if name==sl:continue
            if scope!='history' and name not in ['prior','statistical','individual']:continue
            for key in ['itr','acc','ms','within','serial','period','same','cross','f1','ece','fixed_at_main','fixed_at_prior','center','periphery']:
                if key not in df:continue
                diff=d.loc[sl,key].to_numpy()-d.loc[name,key].to_numpy()
                if not np.isfinite(diff).all():continue
                rows.append(dict(scope=scope,model=sl,baseline=name,metric=key,**ci(diff*(100. if key in RATE else 1.))))
    u=pd.DataFrame(rows)
    for k in ['itr','fixed_at_main','acc']:
        ix=u[(u.scope=='history')&(u.metric==k)&u.baseline.isin(HEADS)].sort_values('p')
        if len(ix):
            assert len(ix)==6
            u.loc[ix.index,'holm6']=np.minimum(1.,np.maximum.accumulate(ix.p.to_numpy()*np.arange(6,0,-1)))
    return u
def attr(df):
    data=[]
    for s,z in df.groupby('sid'):
        h=z.set_index('model')
        for metric in ['itr','acc','same','cross','ms']:
            q=h[metric]* (100. if metric=='acc' else 1.)
            net=.5*(q.main-q.new_time+q.new_labels-q.prior)
            timing=.5*(q.main-q.new_labels+q.new_time-q.prior)
            assert abs(net+timing-(q.main-q.prior))<1.e-7
            data.append(dict(sid=s,metric=metric,total=q.main-q.prior,labels=net,timing=timing,
                      label_at_old=q.new_labels-q.prior,label_at_new=q.main-q.new_time))
    return pd.DataFrame(data)
def menus(ids):
    rows=[];paired_=[];header=[]
    for s in ids:
        df=pd.read_csv(C/f'decisions/menu{s:02}.csv')
        for menu,z in df.groupby('menu'):
            a=menu5.old(menu,s);z=z.sort_values(['block','target'])
            assert np.array_equal(z[['block','n','target']].to_numpy(),a[['block','n','target']].to_numpy())
            for b,q in z.groupby('block'):assert set(q.pred)<=set(q.target) and len(q)==int(q.n.iloc[0])
            for tag,record in [('challenge',z),('published',a)]:
                h=record.pred.to_numpy();y=a.target.to_numpy();k=record.ms.to_numpy()//20-1
                rows.append(dict(sid=s,menu=menu,model=tag,trials=len(z),
                    **menu5.measure(z.n.to_numpy(),y,h,k),rescue=((y==h)&(y!=a.pred.to_numpy())).sum(),
                    lost=((y!=h)&(y==a.pred.to_numpy())).sum()))
    f=pd.DataFrame(rows)
    for menu,h in f.groupby('menu'):
        for scope,ii in GROUPS.items():
            g=h[h.sid.isin(ii)]
            a=g[g.model=='published'].sort_values('sid');z=g[g.model=='challenge'].sort_values('sid')
            s=dict(menu=menu,scope=scope,n=len(z),trials=z.trials.sum(),hits=z.hits.sum(),base_hits=a.hits.sum(),
                rescue=z.rescue.sum(),lost=z.lost.sum())
            for col in ['itr','ms','acc','serial','period']:
                s[col]=z[col].mean();s['base_'+col]=a[col].mean()
                x=(z[col].to_numpy()-a[col].to_numpy())*(100 if col=='acc' else 1)
                s['d_'+col]=x.mean()
                paired_.append(dict(menu=menu,scope=scope,metric=col,**ci(x)))
            header.append(s)
    return f,pd.DataFrame(header),pd.DataFrame(paired_)
def run():
    guard5(6)
    ids=list(range(1,16))
    df,seq,fixed,dir0,matrix,blocks,switches,timer,matched,trials,proof=data5(ids)
    outputs=dict(subjects=df,lastblock=seq,fixed=fixed,directions=dir0,confusion=matrix,blocks=blocks,
        switched=switches,stops=timer,earlier_later=matched,proof_audit=proof,**{'trials.csv.gz':trials})
    for name,u in outputs.items():write(name,u)
    z=principal(df);last=principal(seq)
    write('headline',z);write('lastblock_summary',last)
    write('paired',paired(df,'main'));write('lastblock_paired',paired(seq,'main'))
    write('attribution',attr(df))
    me,mh,mp=menus(ids)
    write('oldmenu5_subjects',me);write('oldmenu5_summary',mh);write('oldmenu5_paired',mp)
    wide=df[df.sid>5].pivot(index='sid',columns='model',values=['itr','ms','acc','same','cross','hits','within','serial','period','f1','ece'])
    table=pd.DataFrame(index=wide.index)
    for metric in ['itr','acc','ms','hits','same','cross','within','serial','period','f1','ece']:
        for name in ['prior','main','individual','conservative','fast','statistical']:
            table[metric+'_'+name]=wide[metric,name]
        table['d_'+metric]=(wide[metric,'main']-wide[metric,'prior'])*(100 if metric in RATE else 1.)
    write('by_subject',table.reset_index())
    for title,u in [('history',z),('B18',last)]:
        print(title,u[(u.scope=='history')&u.model.isin(TRACK)][['model','itr','acc','ms','d_itr','d_acc','hits','same','cross']].round(5).to_string(index=False))
    print('matched',mh.round(5).to_string(index=False),flush=True)
if __name__=='__main__':run()

