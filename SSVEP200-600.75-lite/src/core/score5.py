"""Locked statistical comparison on exactly 18 x 200 trials per subject. No outcome-dependent model choice.
Every branch produces a complete stream. Retain all primary time points and every branch's autonomous and yoked response.
"""
from graphgrid5 import *
from own5 import Individual, own, data0
import menu5
from collections import OrderedDict
HEADS=OrderedDict(
    direct='ctx_direct+ctx_short_direct+small_direct+direct',
    flat='ctx_flat+ctx_short_flat+small_flat+flat',
    shuffled='ctx_shuffle+ctx_short_shuffle+small_wrong+wrong',
    untyped='ctx_untyped+ctx_short_untyped+small_untyped+untyped',
    nodist='ctx_nodist+ctx_short_nodist+small_nodist+nodist',
    mean='ctx_mean+ctx_short_mean+small_simple+full_simple')
GHEADS=['proof','short','flat','wrong','untyped','raw','nodist','mean']
def variants(base):
    arms=OrderedDict(main=base,conservative=edit(base,dict(q=.70)),fast=edit(base,dict(q=1.00)),
        cautious=edit(base,dict(q=.45)),sprint=edit(base,dict(q=1.18)))
    for name,mode in HEADS.items():arms[name]=edit(base,dict(head=mode))
    for name,mode in dict(ctx='ctx_all',ctx_noepochs='ctx_noepochs',ctx_nonoise='ctx_nonoise',ctx_nopers='ctx_nopers',
         ctx_fuzzy='ctx_fuzzy',duel_full='full',duel_noar='noar',duel='duel',duel_lite='lite',
         graph='g_proof+g_short',**{'graph_'+k:'g_'+k for k in GHEADS}).items():
        arms[name]=edit(base,dict(head=mode))
    for key,delta in dict(no_trace=dict(extra=0.),no_fisher=dict(coefficient=0.),
            no_geometry=dict(geom=0.),uniform=dict(severity='uniform'),no_timing=dict(time=0.),
            no_balance=dict(balance=0.),no_wait=dict(val=0.),only_wait=dict(val=1.),
            no_previous_head=dict(previous=0.),no_ar_skip=dict(innovation=0.,support=0.),
            no_personal_timing=dict(balance=0.,val=1.),plain_head=dict(previous=1.)).items():
        arms[key]=edit(base,delta)
    for key,delta in dict(no_transfer=dict(w=0.),no_cov=dict(u=0.),no_both=dict(w=0.,u=0.),
        transfer_wrong=dict(template='random'),transfer_wrong_id=dict(template='scramble'),
        transfer_diag=dict(template='diag'),no_lag=dict(template='nolag'),no_weak=dict(template='auxiliary'),
        no_neighborhood=dict(template='none'),self_prior=dict(template='personal')).items():
        arms[key]=edit(base,{},delta)
    for key,delta in dict(no_reassignment=dict(other=-1.),no_200=dict(other=-1.,support=0.),
            block_200=dict(support=1.),direction_200=dict(support=1.,local=1.)).items():
        arms[key]=edit(base,{},{},delta)
    return arms
def package(s):
    return C/'decisions'/f'fixed{s:02}.npz'
def detail(s):
    return C/'decisions'/f'stream{s:02}.npz'
def primary_stream(row,cf):
    h,pc,r,at,d,p,pb,v=full_posterior(row,cf)
    top=row['o']['p']
    main=dict(h=h.astype('u1'),confidence=pc,risk=r,at=at.astype('u1'),direction=d.astype('u1'),
        posterior=p,prob_group=pb,logits=v,group=top.astype('u1'),rival=row['field']['rival'].astype('u1'),
        share=row['field']['share'],head=getx(row,cf.cfg.cfg.head),old_pair=row['o']['raw'],old_pb=row['o']['pb'],
        old_z=row['o']['z'],ar=row['o']['ar'],trace=row['trace'],corr=row['corr'][cf.cfg.cfg.signal],
        state=row['state'][cf.cfg.state],transfer=row['trans'][cf.cfg.template],global_pb=row['field']['pb'])
    assert np.isfinite(np.stack([pc,r,pb])).all() and np.allclose(p.sum(2),1.,atol=1.e-5)
    assert np.all(h>=0) and np.all(h<200) and pc.max()<=1.00005
    return main
def save_atomic(dest,**kw):
    tmp=dest.with_suffix('.part.npz')
    np.savez_compressed(tmp,**kw);tmp.replace(dest)
def matched200(s,stream):
    # Repeat the previously locked policy on fixed old menus as a secondary sensitivity check.
    menu5.check()
    assert sha(C/f'ref/locks/S{s:02}.json')==json.loads((C/'ref/lock_hashes.json').read_text())[f'S{s:02}']
    locks=json.loads((C/f'ref/locks/S{s:02}.json').read_text())
    x,v,_=sb.rep.read(sb.S,s,'outer')
    prob=stream['prob_group'];g=stream['group'].astype(int)
    maps=np.load(all5.out(s)).astype('f8')
    key=(np.arange(25)[:,None],A,g)
    maps[key]=-np.inf
    maps=softmax(maps,axis=(2,3))*(1.-prob)[...,None,None]
    maps[key]=prob[...,None]*stream['posterior']
    assert np.allclose(maps.sum((2,3)),1.,atol=1.e-5)
    raw=maps.reshape(25,18,200,200)
    results=[]
    for m in menu5.MENUS:
        ref=menu5.old(m,s)
        for j,q in ref.groupby('block'):
            h=j-1;f=locks[h];ids=q.target.to_numpy()-1
            assert set(f['outer_fit'])==set(range(1,19))-{j}
            if m=='fine_fused':assert np.array_equal(np.sort(np.array(f['ids'])-1),ids)
            z=sb.m.correct(x[:,h],v[:,h],ids,f['position'],.22,.8)
            leader,H=sb.per.per_query_features(z,ids)
            e,r=sb.m.risks(H,np.array(f['risk'],'f'))
            z0=raw[:,h][:,:,ids]
            p=z0/z0.sum(2,keepdims=True).clip(1.e-30)
            stat=log_softmax(z[:,:,ids]/3,axis=2)
            pp=take(p,(.65*np.log(p.clip(1.e-7))+.35*stat).argmax(2))
            cost=np.log((r+.001)/.051)+.75*(np.log((1.-pp+.002)/.075)-np.log((e+.001)/.075))-.24*(MS[:,None]/250.-1.)
            k=first(cost,-.10)
            pred=ids[p.argmax(2)[k,ID]]
            results.append(pd.DataFrame(dict(sid=s,menu=m,block=j,n=len(q),target=ids+1,pred=pred[ids]+1,ms=MS[k[ids]])))
    pd.concat(results).to_csv(C/f'decisions/menu{s:02}.csv',index=False)
def evaluate(s,lock):
    start=time.time();guard5(s)
    cf=from_dict(lock['primary'])
    assert asdict(BASE)==asdict(cf)
    arms=variants(cf)
    assert lock['variants']=={name:asdict(v) for name,v in arms.items()}
    row=wholedata(s)
    stream=primary_stream(row,cf)
    primary_at=stream['at'].astype(int);prior_at=row['base'][1]
    assert np.array_equal(primary_at,first(stream['risk'],cf.cfg.cfg.q))
    (C/'decisions').mkdir(exist_ok=True)
    save_atomic(detail(s),**stream)
    def consume(name,h,pc,r,at,*args):
        assert 0<=h.min() and h.max()<200 and np.isfinite(pc).all()
        pred=h[at,A]
        ti=MS[at]
        pack[name]=dict(pred=pred.astype('u1'),ms=ti.astype('u2'),confidence=pc[at,A].astype('f'),
              on_main=h[primary_at,A].astype('u1'),on_prior=h[prior_at,A].astype('u1'),
              conf_on_main=pc[primary_at,A].astype('f'),fixed_hits=(h==Y).sum(1).astype('u2'),
              fixed_within=((h!=Y)&(h//5==Y//5)).sum(1).astype('u2'),
              fixed_block=(h//5==Y//5).sum(1).astype('u2'))
    pack=OrderedDict()
    for name,config in arms.items():consume(name,*full_posterior(row,config))
    # Eliminate the old learned directions including their four-percent residual. Keep the same statistical score.
    pure=dict(row,o=dict(row['o'],z=center(row['b']['z']/3.)),last={})
    for k in ['main',*HEADS]:
        consume('isolated_'+k,*full_posterior(pure,edit(arms[k],dict(previous=0.))))
    for seed_index in range(2):
        averages=np.mean([np.load(output(s,k))[seed_index] for k in cf.cfg.cfg.head.split('+')],0)
        r=dict(row,heads={cf.cfg.cfg.head:averages},last={})
        consume('seed'+str(seed_index+1),*full_posterior(r,cf))
    consume('individual',*own(data0(s),Individual(**lock['individual'])))
    o=row['o']
    consume('prior',o['h'],o['confidence'],o['r'],prior_at)
    with np.load(folder(s)/f'decisions{s:02}.npz') as q:
        j=q['models'].tolist().index('main')
        assert np.array_equal(pack['prior']['pred'],q['pred'][j]) and np.array_equal(pack['prior']['ms'],q['ms'][j])
    assert np.array_equal(pack['main']['pred'],stream['h'][primary_at,A])
    # No labels used for decisions. Save all comparisons before printing any outcomes.
    save_atomic(package(s),models=np.asarray(list(pack)),**{k:np.stack([p[k] for p in pack.values()]) for k in pack['main']})
    print('fixed',s,len(pack),score(pack['main']['pred'],primary_at),round(time.time()-start,1),flush=True)
    matched200(s,stream)
if __name__=='__main__':
    lock=json.loads((C/'fixed_lock.json').read_text())
    for s in map(int,sys.argv[1:]):evaluate(s,lock)

