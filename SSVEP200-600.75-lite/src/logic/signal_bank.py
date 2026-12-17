"""Prefix-only extraction from previously reproduced 17-block score arrays. No labels used in feature computation."""
from pathlib import Path
import sys,os,json
R=Path(__file__).resolve().parent
U=Path(os.environ.get('NS200_BASE',R.parent/'ns200_20261213'))
assert U.is_dir()
sys.path.insert(0,str(U))
from study import np,pd,sha,bits,metrics,ID,F,PH,G,D
import reproduce as rep,model as m,wait_value as w
import personal_gate as per
from scipy.special import expit,logsumexp
S=Path(os.environ['SCORES200'])
MS=m.MS
def take(x,i):
    return np.take_along_axis(x,i[...,None],-1)[...,0]
def group(x,p):
    return m.patch_values(x.reshape(*p.shape,40,5),p)
def prev(x,f=.55):
    out=np.zeros_like(x)
    for j in range(1,len(x)):out[j]=f*out[j-1]+(1-f)*x[j-1]
    return out
def roll(x,n):
    y=np.zeros_like(x);y[n:]=x[:-n]
    return y
def contrast(x):
    return x-x.mean(-1,keepdims=True)
def gather(z,a):
    return np.take_along_axis(z,a,axis=-1)
def scores(x,v,fold):
    z=m.correct(x,v,ID,fold['position'],.22,.8)
    y,H=per.per_query_features(z,ID)
    pr=expit(H@np.array(fold['risk'],'f'))
    risk=pr[...,0]-.65*np.minimum(pr[...,0],pr[...,1])
    return z,y,pr,risk,H
def features(x,v,dist,fold):
    z,y,pr,risk,H=scores(x,v,fold)
    p=y//5
    shape=p.shape
    k=p[...,None]*5+np.arange(5)
    t=np.broadcast_to(np.log(MS[:len(x),None]/200),shape)
    q=np.full(shape,fold['q'])
    xsd=x.std(-1).clip(.0001);sd=xsd[...,None]
    xz=contrast(x)/sd;vz=contrast(v)/sd
    zg=group(z,p)
    lead=take(z,y)
    far=G!=p[...,None]
    peer=(ID!=y[...,None])&~far
    def gap(score,mask):
        return ((take(score,y)-np.where(mask,score,-np.inf).max(-1))/xsd).clip(-6,8)
    gp=gap(z,far);gs=gap(z,peer)
    glob=group(xz,p);loc=group(vz,p)
    # Neighbouring flickers and support for the same gaze position, across all patches.
    r=p//8;c=p%8
    ok=np.stack([c<7,r<4,c>0,r>0,np.zeros_like(c,bool)],2)
    nri=(p[...,None]+np.array([1,8,-1,-8,0])).clip(0,39)
    def neighbors(k):
        a=k.reshape(*shape,40,5)
        mean=a.mean(-1)
        bn=contrast(mean)/mean.std(-1,keepdims=True).clip(.01)
        near=gather(bn,nri)
        return np.where(ok,near,0),contrast(a.mean(-2)),take(bn,p),take(bn,p)-bn.max(-1)
    xn,xa,xp,xg=neighbors(xz);vn,va,vp,vg=neighbors(vz)
    # Training template Mahalanobis geometry; all pair distances exclude the outer block.
    idx=np.arange(5)
    geometry=[]
    for d in (dist[:2].mean(0),dist[2:].mean(0)):
        a=d.reshape(40,5,40,5)[np.arange(40),:,np.arange(40),:]
        scale=np.maximum(a.mean(),1e-4)
        ap=a[p]/scale
        geometry.extend([ap.mean(-1),ap[...,4],ap[...,idx,[2,3,0,1,4]],np.where(np.eye(5),np.inf,ap).min(-1)])
    # A bank for each grounded direction d of the current candidate patch.
    across=[]
    for k0 in [xz,vz]:
        a=k0.reshape(*shape,40,5)
        across.extend([contrast(a.std(-2)),contrast(a.max(-2))])
    a=contrast(zg); b=contrast(group(x,p));u=contrast(group(v,p))
    later=group(prev(xz,.75),p);prior=group(prev(vz,.75),p)
    history=[]
    for k0 in [xz,vz]:
        for lag in [1,3]:
            history.append(contrast(group(roll(k0,lag),p)))
    sel=np.eye(5)[y%5]
    raw=np.stack([a/4,b/4,u/4,a/sd,b/sd,u/sd,contrast(later),contrast(prior),
                 *history,xa*6,va*6,*across,xn,vn,ok,*geometry,sel],-1)
    common=np.stack([t,np.log(xsd/10),gp,gs,gap(x,far),gap(v,far),gap(x,peer),gap(v,peer),
              xp,vp,xg,vg,glob.std(-1),loc.std(-1),take(xz,y),take(vz,y),
              np.log(q/.09),pr[...,0],pr[...,1],risk,
              H[...,1],H[...,3],H[...,6],H[...,8],H[...,9],H[...,11],H[...,12],H[...,20],H[...,22],H[...,26],
              take(prev(xz,.63),y),take(prev(vz,.63),y)],-1)
    return dict(d=raw.clip(-8,8).astype('f'),c=common.clip(-8,8).astype('f'),patch=p.astype('u1'),z=a.astype('f'),
                base=y.astype('u1'),risk=risk,pr=pr,q=q.astype('f'),gates=np.stack([gp,gs,gap(x,far),gap(v,peer),gap(x,peer),gap(v,far),gap(x,far|peer),gap(v,far|peer)],-1).astype('f'))
def lockcheck():
    from portable import approved
    return approved(__file__)
def extract(s):
    if s>5:lockcheck()
    dest=R/f'cache/S{s:02}.npz'
    if dest.exists():return
    name=f'S{s:02}'
    check=json.loads((U/f'baseline/{name}_check.json').read_text())
    lf=U/f'baseline/{name}.json'
    assert sha(lf)==check['weights']
    folds=json.loads(lf.read_text())
    dist=[]
    for ms in MS:
        file=S/name/f'{ms}.npz'
        assert sha(file)==check['score_hashes'][str(ms)]
        if ms in (40,80,120,180,260):
            with np.load(file) as data:dist.append(data['dist'][:18])
    dist=np.stack(dist)
    x,v,_=rep.read(S,s,'outer')
    parts=[]
    for b,fold in enumerate(folds):
        assert fold['block']==b+1 and set(fold['outer'])==set(range(1,19))-{b+1}
        assert not set(fold['cal'])&set(fold['inner']) and set(fold['cal']+fold['inner'])==set(fold['outer'])
        a=features(x[:,b][:,ID],v[:,b][:,ID],dist[:,b],fold)
        if b==0:
            for n in (1,4,10,19):
                cut=features(x[:n,b][:,ID],v[:n,b][:,ID],dist[:,b],fold)
                for k in a:np.testing.assert_allclose(a[k][:n],cut[k],atol=1.e-4,rtol=1.e-4,err_msg=k)
        parts.append(a)
    obj={k:np.concatenate([p[k] for p in parts],1) for k in parts[0]}
    assert all(np.isfinite(a).all() for a in obj.values())
    j=np.arange(3600)
    end=w.stopping(obj['risk'],obj['q'])
    old=pd.read_csv(U/f'baseline/{name}.csv').query("arm=='winner'").sort_values(['block','target'])
    assert np.array_equal(old.pred,obj['base'][end,j]+1) and np.array_equal(old.ms,MS[end])
    tmp=dest.with_suffix('.part.npz')
    np.savez(tmp,**obj);tmp.replace(dest)
    print('verified 3600 decisions, 4 prefix checks',s,obj['d'].shape,flush=True)
if __name__=='__main__':
    for s in map(int,sys.argv[1:]):extract(s)
