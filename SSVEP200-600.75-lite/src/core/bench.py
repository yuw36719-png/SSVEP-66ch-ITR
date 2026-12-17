"""Pre-registered evaluation protocol lives separately. All architecture probing is restricted to S1-5."""
from core import *
import spatial as sp, response, impulse, encoding as enc, decide, fusion, option
C=Path(__file__).resolve().parent
def trids(blocks,device='cuda'):
    return t.as_tensor(np.stack([np.delete(np.arange(18),b) for b in blocks]),device=device)
def old5(s):
    b=decide.base(s)
    u=fusion.selected(s,'pair_product')
    raw=.75*u[:,:,:5]+.25*b['old'][:,:,:5]
    z=.85*raw+.15*b['z']/3
    with np.load(folder(s)/f'stream{s:02}.npz') as f:
        assert np.array_equal(f['h'],5*b['patch']+z.argmax(-1))
        path={k:f[k] for k in ['pb','confidence','r','h','post']}
    path.update(z=center(z),raw=center(raw),p=b['patch'])
    return path
def perms(y,prev,p,ok,at):
    raise NotImplementedError
def update(rows,s,ms,blocks,old,bank,cfg=0,weights=(.12,.30,.56),is_delta=False):
    sel=(np.array(blocks)[:,None]*200+ID).ravel()
    j=ms//20-1
    ok=old['p'][j,sel]==Y[sel]//5;d=Y[sel]%5
    # Matching an expected decoder decision surface is a secondary diagnostic only.
    tight=(np.abs(old['r'][j,sel]-.25)<=1.5)&ok&(first(old['r'][:,sel],.25)>=max(j-2,0))
    base=gpu(old['z'][j,sel]); key=t.as_tensor(d,device='cuda')
    a=base.argmax(-1)==key;I=t.as_tensor(ok,device='cuda')
    L=t.as_tensor(tight,device='cuda')
    pre=(a&I).float().mean().item()
    def measure(x):
        v=x.argmax(-1)==key
        loss=-x.log_softmax(-1).gather(-1,key[None,:,None].expand(len(x),-1,1)).squeeze(-1)
        return (v&I).float().mean(-1),loss[:,I].mean(1),((v.float()-a.float())*L).sum(1),((~a&v&I).float().sum(1)),((a&~v&I).float().sum(1))
    ll=measure(base[None])[1].item()
    for k in range(0,len(bank),40):
        names=list(bank)[k:k+40]
        x=t.stack([bank[name].reshape(-1,5) for name in names])
        assert x.shape[1:]==base.shape and t.isfinite(x).all()
        x=x-x.mean(-1,keepdim=True)
        ratio=base.std()/x.std((1,2)).clamp_min(.00001)
        solo=measure(x)[0]
        for w in weights:
            val=(base if is_delta else (1.-w)*base)+w*ratio[:,None,None]*x
            acc,nll,early,rescue,drop=measure(val)
            data=t.stack([acc,solo,nll,early,rescue,drop,ratio],1).cpu().numpy()
            for name,(a1,a2,m,t0,re,lo,rt) in zip(names,data):
                rows.append(dict(sid=s,ms=ms,cfg=cfg,tag=name,w=w,prev=pre,solo=a2,mix=a1,gain=(a1-pre)*100,loggain=ll-m,early=t0,focus=tight.sum(),n=len(sel),rescue=re,lost=lo,scale=rt))
def show(group,fields=['cfg','tag','w'],top=12):
    df=pd.concat([pd.read_csv(p) for p in (C/'dev').glob(group+'[1-5].csv')])
    agg=df.groupby(fields).agg({'prev':'mean','solo':'mean','mix':'mean','gain':'mean','loggain':'mean','early':'sum','focus':'sum','n':'sum','scale':'mean'})
    print(agg.nlargest(top,'loggain').round(5).to_string(),flush=True)
    print(agg.nlargest(min(top,6),'gain').round(5).to_string(),flush=True)
def run_probes(fn,tag,sids=None):
    for s in sids or list(map(int,sys.argv[1:])):
        assert s in range(1,6)
        path=C/f'dev/{tag}{s}.csv'
        if path.exists():continue
        start=time.time()
        old=old5(s)
        raw=gpu(eeg(s))
        patches=t.as_tensor(old['p'].reshape(25,18,200),device=raw.device)
        rows=fn(s,raw,old,patches);df=pd.DataFrame(rows)
        df.to_csv(path.with_suffix('.tmp'),index=False)
        path.with_suffix('.tmp').replace(path)
        print('dev',tag,s,len(rows),round(time.time()-start,1),'s',round(t.cuda.max_memory_allocated()*1e-9,2),'GB',flush=True)
    show(tag)
if __name__=='__main__':show(sys.argv[1])

