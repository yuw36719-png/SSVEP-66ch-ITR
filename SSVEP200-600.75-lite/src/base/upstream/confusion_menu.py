"""A nested, within-patch subset optimizer using observed calibration confusions."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
from personal_gate import m, per_query_features, release, inner_position_sets
import numpy as np
import pandas as pd
from scipy.special import expit, xlogy

PROTOCOL=json.loads(Path(__file__).with_name("confusion_menu_protocol.json").read_text())
SIZES=PROTOCOL["sizes"]
DIAG=np.arange(200)
PATCH=DIAG//5
SAME=PATCH[:,None]==PATCH[None,:]
SUBSETS=[np.asarray(v,dtype=int) for k in range(1,6) for v in itertools.combinations(range(5),k)]


def cost_parts(x,v):
    mix=.78*x+.22*v
    # Per-query temperature and margin only on calibration examples with known true labels.
    # Positive entries mean that the rival frequently challenges the prompted target.
    center=np.diagonal(mix,axis1=-2,axis2=-1)[...,None]
    scale=.35*mix.std(-1,keepdims=True).clip(1e-5)
    error=expit((mix-center)/scale).mean(0)
    return .5*(error+error.swapaxes(-1,-2))


def scaled_prior(dist,observed):
    prior=m.energy(dist).astype(float)
    for mask in (SAME&~np.eye(200,dtype=bool),~SAME):
        val=prior[mask].mean()
        if val>1e-10:
            prior[mask]*=observed[mask].mean()/val
    np.fill_diagonal(prior,0.)
    return prior


def menu_path(observed,dist,empirical=True):
    observed=observed.copy()
    np.fill_diagonal(observed,0.)
    prior=scaled_prior(dist,observed)
    pool=np.stack([observed[i:i+5,i:i+5] for i in range(0,200,5)]).mean(0)
    edge=.7*observed+.3*prior if empirical else prior
    if empirical:
        for i in range(0,200,5):
            edge[i:i+5,i:i+5]=.5*observed[i:i+5,i:i+5]+.3*pool+.2*prior[i:i+5,i:i+5]
    # Additive competitor load approximates other active patches; a constant factor
    # represents the typical selected fraction during short-window operation.
    external=.35*np.where(SAME,0.,edge).sum(1)
    best=np.empty((40,5));sets={}
    for patch in range(40):
        ids=5*patch+np.arange(5)
        e=edge[np.ix_(ids,ids)]
        values=[float(np.triu(e[np.ix_(s,s)],1).sum()+external[ids[s]].sum()) for s in SUBSETS]
        for k in range(1,6):
            cost,ix=min((values[j],j) for j,s in enumerate(SUBSETS) if len(s)==k)
            best[patch,k-1]=cost
            sets[patch,k]=ids[SUBSETS[ix]]
    cost=np.full((41,201),np.inf)
    count=np.zeros((41,201),dtype="i1")
    cost[0,0]=0.
    for g in range(40):
        for k in range(1,6):
            candidate=cost[g,:201-k]+best[g,k-1]
            target=cost[g+1,k:]
            improve=candidate<target
            target[improve]=candidate[improve]
            count[g+1,k:][improve]=k
    out={}
    for n in SIZES:
        current=n
        parts=[]
        for g in range(40,0,-1):
            k=int(count[g,current])
            assert k in range(1,6)
            parts.append(sets[g-1,k]);current-=k
        ids=np.sort(np.concatenate(parts))
        assert current==0 and len(np.unique(ids))==n and len(np.unique(ids//5))==40
        out[n]=ids
    return out


def prepare_risk_training(x):
    features=[];labels=[]
    for menu in release.CALIBRATE:
        ids=release.UNIFORM[menu]
        pred,h=m.features(x,ids)
        features.append(h);labels.append(pred!=np.arange(len(ids)))
    return np.concatenate(features,axis=2),np.concatenate(labels,axis=2)


def peer_risk(h,errors,keep):
    ts=m.TIMES
    data=np.ascontiguousarray(h[ts][:,keep]).reshape(-1,h.shape[-1])
    y=np.stack([errors[ts][:,keep],errors[np.minimum(ts+4,24)][:,keep]],axis=-1)
    return m.fit_risk(data,y.reshape(-1,2).astype("f"))


def decode(x,v,ids,pos,w,q):
    corrected=m.correct(x[:,ids],v[:,ids],ids,pos,.22,.8)
    pred,h=per_query_features(corrected,ids)
    err,stat=m.risks(h,w)
    stop=stat<=np.float32(q)
    stop[-1]=True
    at=stop.argmax(0)
    ix=(at,np.arange(len(ids)))
    return pred[ix],m.MS[at],err[ix]


def utility(pred,ms,pr,ids):
    acc=.5*((pred==ids).mean()+1-pr.mean())
    err=1-acc;n=len(ids)
    bits=np.log2(n)+(xlogy(acc,acc)+xlogy(err,err/(n-1)))/np.log(2)
    return float(60000*bits/(500+ms.mean()))


def lock_group(inner,iv,dist,folds,group):
    blocks=np.arange(6*group,6*group+6)
    parts=cost_parts(inner[[1,3,5,7]][:,blocks],iv[[1,3,5,7]][:,blocks])
    geom=dist[:,18+group]
    position=inner_position_sets(inner,iv,blocks)
    features,errors=prepare_risk_training(inner[:,blocks])
    risk={};menus={}
    for a,b in itertools.combinations(range(6),2):
        keep=[j for j in range(6) if j not in (a,b)]
        risk[a,b]=peer_risk(features,errors,keep)
        menus[a,b]=menu_path(parts[keep].mean(0),geom)
    records=[]
    for b,block in enumerate(blocks):
        peers=[j for j in range(6) if j!=b]
        f=folds[block]
        assert set(f["calibration"])==set((blocks[peers]+1).tolist())
        assert set(f["inner_fit"])==set(range(1,19))-set((blocks+1).tolist())
        assert set(f["outer_fit"])==set(range(1,19))-{block+1}
        perf={n:[] for n in SIZES}
        for j in peers:
            key=tuple(sorted((b,j)))
            for n,ids in menus[key].items():
                yp,ms,pr=decode(inner[:,blocks[j]],iv[:,blocks[j]],ids,position[key],risk[key],.05)
                perf[n].append(utility(yp,ms,pr,ids))
        criterion={n:np.mean(a)-.5*np.std(a,ddof=1)/np.sqrt(5) for n,a in perf.items()}
        selected=max(SIZES,key=lambda n:criterion[n])
        empirical=parts[peers].mean(0)
        final=menu_path(empirical,dist[:,block])
        prior=menu_path(empirical,dist[:,block],False)
        records.append(dict(sid=f["sid"],block=int(block+1),calibration=f["calibration"],inner_fit=f["inner_fit"],
            outer_fit=f["outer_fit"],selected_n=selected,utility=criterion,
            menus={"dp_selected":(final[selected]+1).tolist(),"dp80":(final[80]+1).tolist(),
                   "prior_same_n":(prior[selected]+1).tolist(),"legacy":f["ids"]}))
    return records


def lock_subject(sid,args,root):
    folder=root/"locks";folder.mkdir(exist_ok=True,parents=True)
    inner,iv,dist=release.read(args.scores,sid,"inner")
    folds=json.loads((args.reference/"locks"/f"S{sid:02d}.json").read_text())
    records=[]
    for group in range(3):
        cp=folder/f"group{group}.json"
        if not cp.exists():
            rows=lock_group(inner,iv,dist,folds,group)
            tmp=cp.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows,separators=(",",":")));tmp.replace(cp)
        records.extend(json.loads(cp.read_text()))
    lock=folder/"menus.json"
    content=json.dumps(records,separators=(",",":"))
    if lock.exists() and lock.read_text()!=content:raise ValueError("Existing menu lock differs")
    lock.write_text(content)
    digest=hashlib.sha256(lock.read_bytes()).hexdigest()
    (folder/"sha256.txt").write_text(digest)
    print(f"S{sid:02d} menus frozen",flush=True)


def replay(sid,args,root,names=None):
    folder=root/"locks"
    lock=folder/"menus.json"
    assert hashlib.sha256(lock.read_bytes()).hexdigest()==(folder/"sha256.txt").read_text()
    menus=json.loads(lock.read_text())
    folds=json.loads((args.reference/"locks"/f"S{sid:02d}.json").read_text())
    outer,ov,_=release.read(args.scores,sid,"outer")
    records=[]
    for b,entry in enumerate(menus):
        assert entry["sid"]==sid and entry["block"]==b+1
        f=folds[b]
        w=np.asarray(f["risk"],"f")
        for name,command_ids in entry["menus"].items():
            if names is not None and name not in names:continue
            ids=np.asarray(command_ids)-1
            for q in (.05,.065):
                pred,ms,_=decode(outer[:,b],ov[:,b],ids,f["position"],w,q)
                records.append(pd.DataFrame(dict(sid=sid,block=b+1,name=name,q=q,n=len(ids),target=ids+1,pred=pred+1,ms=ms)))
    df=pd.concat(records,ignore_index=True)
    assert not df.duplicated(["sid","block","name","q","target"]).any()
    base=df[(df.name=="legacy")&(df.q==.05)].sort_values(["block","target"])
    ref=pd.read_csv(args.reference/"trials.csv.gz").query("sid==@sid").sort_values(["block","target"])
    for k in ("block","target","pred","ms","n"):np.testing.assert_array_equal(base[k],ref[k])
    df.to_csv(root/"trials.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame([dict(sid=sid,name=name,q=q,**release.measure(t)) for (name,q),t in df.groupby(["name","q"])]).to_csv(root/"metrics.csv",index=False)
    print(f"S{sid:02d} paired reference verified",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("scores","reference","out"):parser.add_argument("--"+k,required=True,type=Path)
    parser.add_argument("--ids",type=int,nargs="+",choices=range(1,6),required=True)
    args=parser.parse_args()
    for sid in args.ids:
        root=args.out/f"S{sid:02d}"
        if (root/"metrics.csv").exists():continue
        lock_subject(sid,args,root)
        replay(sid,args,root)

