"""Development screens compare fixed-unit modifications to the loss of a strong frozen starting point.
No query-dependent scaling across trials. Inputs below are [block, query, direction].
"""
from blend5 import *
REF=Policy(head='ctx_all+ctx_short+duel+full',signal='plain',coefficient=1.13,
           extra=.14,personal=0.,val=.81,time=.23,q=.85)
def reference(s):
    assert s in range(1,6)
    bank=sources(s)
    h,pc,r,at,d,p,pb,v=predict5(bank,REF)
    return dict(p=bank['o']['p'],h=h,v=center(v),r=r-REF.q,at=at,
        z=center(np.log(p.clip(1.e-10))),pb=pb)
def compare(rows,s,ms,blocks,old,bank,method=0,weights=(.05,.12,.25,.45),delta=True):
    sel=(np.array(blocks)[:,None]*200+ID).ravel()
    j=ms//20-1
    ok=old['p'][j,sel]==Y[sel]//5;d=Y[sel]%5
    tight=(np.abs(old['r'][j,sel])<=1.4)&ok&(old['at'][sel]>=max(j-2,0))
    v=gpu(old['v'][j,sel]);z=gpu(old['z'][j,sel]);key=t.as_tensor(d,device='cuda')
    a=v.argmax(-1)==key;I=t.as_tensor(ok,device='cuda')
    L=t.as_tensor(tight,device='cuda')
    def measure(x,logit):
        y=x.argmax(-1)==key
        logp=logit.log_softmax(-1).gather(-1,key[None,:,None].expand(len(x),-1,1)).squeeze(-1)
        return (y&I).float().mean(-1),logp[:,I].mean(1),(logp*L).sum(1),((y.float()-a.float())*L).sum(1)
    ref=t.stack(measure(v[None],z[None]),1)
    for k in range(0,len(bank),48):
        names=list(bank)[k:k+48]
        x=ctr(t.stack([bank[name].reshape(-1,5) for name in names]))
        assert x.shape[1:]==v.shape and t.isfinite(x).all()
        solo=measure(x,x)[0]
        for w in weights:
            h=x*w
            coef=1. if delta else (1.-w)
            r=t.stack(measure(v*coef+h,z*coef+h),1)-ref
            data=t.cat([r,solo[:,None],x.std((1,2))[:,None]],1).cpu().numpy()
            for name,(gain,ll,hard,early,solo1,scale) in zip(names,data):
                rows.append([s,ms,method,name,w,100*gain,ll,hard,early,solo1,scale,tight.sum(),len(sel)])
def show(tag):
    df=pd.concat([pd.read_csv(p) for p in (C/'dev').glob(tag+'[1-5].csv')])
    fields=['method','name','w']
    agg=df.groupby(fields).agg({'gain':'mean','ll':'mean','hard':'sum','early':'sum','solo':'mean','scale':'mean','focus':'sum','n':'sum'})
    t0=df.groupby(fields+['s'])['ll'].mean().groupby(level=fields).min()
    agg['weak']=t0
    u=agg.reset_index().sort_values('ll',ascending=False)
    u.to_csv(C/f'dev/{tag}_mean.csv',index=False)
    print(u.drop_duplicates('name').head(10).round(5).to_string(index=False),flush=True)
    print(u.nlargest(6,'hard').round(5).to_string(index=False),flush=True)
@t.inference_mode()
def run(fn,tag,sids=None):
    t.backends.cuda.matmul.allow_tf32=False
    for s in sids or list(map(int,sys.argv[1:])):
        assert 1<=s<=5
        path=C/f'dev/{tag}{s}.csv'
        if path.exists():continue
        tic=time.time()
        old=reference(s)
        raw=gpu(eeg(s))
        p=t.as_tensor(old['p'].reshape(25,18,200),device='cuda')
        rows=fn(s,raw,old,p)
        df=pd.DataFrame(rows,columns='s ms method name w gain ll hard early solo scale focus n'.split())
        df.to_csv(path.with_suffix('.tmp'),index=False)
        path.with_suffix('.tmp').replace(path)
        print('probe',tag,s,len(rows),round(time.time()-tic,1),'s',round(t.cuda.max_memory_allocated()*1e-9,2),'GB',flush=True)
    show(tag)
if __name__=='__main__':show(sys.argv[1])
