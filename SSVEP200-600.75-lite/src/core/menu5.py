"""Same-menu paired replays for both historical benchmarks. Retain the exact old per-trial command lists."""
from core import *
import decide as dec,option
from scipy.special import xlogy
C=Path(__file__).resolve().parent
R=ROOT
MENUS=['plain_fixed','fine_fused']
def measure(n,y,h,at):
    e=(h!=y).astype('f8');q=e.mean();ms=MS[at].mean()
    B=(np.log2(n)-e*np.log2(n-1)).mean()+(xlogy(q,q)+xlogy(1-q,1-q))/np.log(2)
    return dict(itr=60000*B/(500+ms),acc=1-q,ms=ms,serial=60000*B/(640+ms),period=60*B,hits=int((h==y).sum()))
def old(menu,s):
    a=pd.read_csv(C/f'ref/{menu}.csv.gz').query('sid==@s').sort_values(['block','target']).reset_index(drop=True)
    assert a.groupby('block').n.first().sum()==len(a) and a.block.nunique()==18
    assert not a.duplicated(['block','target']).any()
    return a
def verify():
    rows=[]
    for j,m in enumerate(MENUS):
        for s in range(1,16):
            d=old(m,s)
            keys=(d.block.to_numpy()-1)*200+d.target.to_numpy()-1
            assert (np.diff(keys)>0).all() and (d.ms%20==0).all()
            for _,f in d.groupby('block'):
                assert set(f.pred)<=set(f.target) and f.n.nunique()==1 and len(f)==int(f.n.iloc[0])
            rows.append(dict(menu=m,sid=s,trials=len(d),**measure(d.n.to_numpy(),d.target.to_numpy(),d.pred.to_numpy(),d.ms.to_numpy()//20-1)))
    a=pd.DataFrame(rows)
    for m,rate,n in zip(MENUS,[571.7435025649313,579.5541367997843],[22480,21420]):
        d=a[a.menu==m]
        assert abs(d.itr.mean()-rate)<1e-7 and d.trials.sum()==n
        print(m,'reference',d.itr.mean(),d.acc.mean(),d.trials.sum(),flush=True)
    a.to_csv(C/'tables/reference.csv',index=False)
def check():
    lock=json.loads((C/'menu_lock.json').read_text())
    for k,v in lock['files'].items():assert sha(C/k)==v,k
    return lock
def prepare(s):
    if s>5:check()
    assert sha(C/f'ref/locks/S{s:02}.json')==json.loads((C/'ref/lock_hashes.json').read_text())[f'S{s:02}']
    locks=json.loads((C/f'ref/locks/S{s:02}.json').read_text())
    x,v,_=sb.rep.read(sb.S,s,'outer')
    b=dec.base(s)
    with np.load(folder(s)/f'stream{s:02}.npz') as f:
        pb=f['pb'];p=f['post']
    u=np.load(folder(s)/f'joint{s:02}.npy').reshape(25,3600,200)
    maps=softmax(u,axis=-1).reshape(25,3600,40,5)
    gr=b['patch'];i=np.arange(25)[:,None];ix=(i,A,gr)
    own=maps[ix].sum(-1)
    maps[ix]=0.
    pb=.70*pb+.30*own
    maps*=((1-pb)/maps.sum((2,3)).clip(1.e-22))[:,:,None,None]
    maps[ix]=pb[:,:,None]*p
    raw=maps.reshape(25,18,200,200)
    assert np.allclose(raw.sum(-1),1.,atol=3.e-5)
    for m in MENUS:
        d=old(m,s)
        scores=[]
        for j,group in d.groupby('block'):
            h=j-1;f=locks[h];ids=group.target.to_numpy()-1
            assert f['block']==j and set(f['outer_fit'])==set(range(1,19))-{j}
            if m=='fine_fused':assert np.array_equal(np.sort(np.array(f['ids'])-1),ids)
            # The allowed classes are a fixed fold property. All 200 query signals are scored separately.
            z=sb.m.correct(x[:,h],v[:,h],ids,f['position'],.22,.8)
            leader,H=sb.per.per_query_features(z,ids)
            err,risk=sb.m.risks(H,np.array(f['risk'],'f'))
            jprior=raw[:,h][:,:,ids]
            pr=jprior/jprior.sum(-1,keepdims=True).clip(1.e-27)
            group0=(ids[pr.argmax(-1)]//5)
            prob=take(pr,pr.argmax(-1))
            stat=log_softmax(z[:,:,ids]/3,axis=-1)
            # Mask separately from the 200-way classifier, no validation labels in logits or policy input.
            fused=.65*np.log(pr.clip(1.e-7))+.35*stat
            v0=ids[fused.argmax(-1)]
            v1=ids[pr.argmax(-1)]
            v2=np.where(v1//5==leader//5,v0,leader)
            pp=take(pr,fused.argmax(-1))
            cnt=np.bincount(ids//5,minlength=40)
            q=pr.reshape(25,200,-1)
            ownmask=(ids//5==v0[...,None]//5)
            pblk=(ownmask*pr).sum(-1)
            other=np.where(ids==v0[...,None],0,pr).max(-1)
            static=np.exp(take(stat,fused.argmax(-1)))
            vals=[leader,v0,v1,v2,err,risk,prob,pp,pblk,other,cnt[leader//5],static,
                  1.-take(pr,np.searchsorted(ids,leader)),(v0!=leader).astype(float)]
            scores.append(np.stack(vals,2)[:,ids])
        out=np.concatenate(scores,1)
        k=first(out[...,5],np.float32(.05));idx=np.arange(len(k))
        if m=='fine_fused':
            assert np.array_equal(out[k,idx,0]+1,d.pred.to_numpy()) and np.array_equal(MS[k],d.ms.to_numpy())
        write_np(C/f'cache/{m}{s:02}.npy',out)
    print('menu features',s,flush=True)
def beliefs(z):
    lead,y,y1,y2,e,g,p,pp,pb,other,n,stat,miss,swap=np.moveaxis(z,-1,0)
    t0=MS[:,None]/250.-1
    r=np.log((g+.001)/.051);old=np.log((e+.001)/.075)
    raw=np.log((1-pp+.002)/.075)
    u=np.log((1-p+.002)/.075)
    cost=np.log((1-pp+.35*(1-pb)+.002)/.075)
    return [a.astype(int) for a in (lead,y,y1,y2)],dict(risk=r,merge=.5*r+.5*raw,soft=.33*r+.67*u,
           weight=.65*r+.35*cost-.26*t0,assess=r+.58*(cost-old)-.18*t0,
           correct=r+.75*(raw-old)-.24*t0,posterior=u-.24*t0,
           mixed=.4*r+.3*cost+.3*u-.3*t0,agreement=.65*r+.35*u+.28*swap-.25*t0,
           plain=old-.22*t0,limit=.80*r+.20*raw-.15*t0)
def decidemenu(d,y,at):
    ind=np.arange(len(d))
    return measure(d.n.to_numpy(),d.target.to_numpy()-1,y[at,ind],at)
def dev():
    rows=[]
    for m in MENUS:
        for s in range(1,6):
            d=old(m,s);n=d.n.to_numpy();target=d.target.to_numpy()-1;idx=np.arange(len(d))
            ref=measure(n,target,d.pred.to_numpy()-1,d.ms.to_numpy()//20-1)
            hs,b=beliefs(np.load(C/f'cache/{m}{s:02}.npy'))
            for name,x in b.items():
                for th in np.arange(-.95,1.201,.05).round(3):
                    at=first(x,th)
                    for j,h in enumerate(hs):
                        v=measure(n,target,h[at,idx],at)
                        rows.append(dict(menu=m,sid=s,label=j,policy=name,threshold=th,di=v['itr']-ref['itr'],
                                         da=(v['acc']-ref['acc'])*100,dt=v['ms']-ref['ms'],**v))
    df=pd.DataFrame(rows)
    df.to_csv(C/'dev/menu_grid.csv.gz',index=False)
    g=df.groupby(['menu','label','policy','threshold'])
    d=g[['di','da','dt','itr','acc','ms']].mean()
    d['lo']=g.di.min();d['min_acc']=g.da.min();d['sd']=g.di.std()
    d['utility']=d.di-.25*d.sd
    d=d.reset_index().sort_values('utility',ascending=False)
    d.to_csv(C/'dev/menu_select.csv',index=False)
    for m in MENUS:print(m,d.query('menu==@m and da>=.15').drop_duplicates('policy').head(6).round(4).to_string(index=False),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='dev':
        verify()
        for s in range(1,6):prepare(s)
        dev()
