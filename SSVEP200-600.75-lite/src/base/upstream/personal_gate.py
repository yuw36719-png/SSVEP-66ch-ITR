"""Calibrate stopping on independently cross-fitted corrected scores with a frozen personal menu."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
for flag in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"): os.environ[flag]="1"
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.special import expit
import model as m
import reproduce as release


def take(z,i):
    return np.take_along_axis(z,i[...,None],axis=-1)[...,0]


def per_query_features(x,ids):
    """Input contains arbitrary, independently supplied queries and all 200 candidate scores."""
    z=np.ascontiguousarray(x[...,ids])
    y,A,_,_=m.basic_features(z.copy(),ids)
    win=take(z,y)
    rival=z.copy()
    np.put_along_axis(rival,y[...,None],-np.inf,-1)
    alt=rival.argmax(-1)
    gap=win-take(z,alt)
    keep=np.zeros_like(gap)
    prior=np.zeros_like(z)
    for t in range(1,len(z)):
        keep[t]=np.where(y[t]==y[t-1],np.minimum(keep[t-1]+1,6),0)
        prior[t]=.58*prior[t-1]+.42*(z[t-1]-win[t-1,...,None])
    support=take(prior,y)
    hist=((support-take(prior,alt))/6).clip(-2,2)
    relative=((support-prior.max(-1))/5).clip(-3,0)
    dz=np.zeros_like(gap);back=np.zeros_like(gap);flip=np.zeros_like(gap)
    dz[1:]=take(z[:-1],y[1:])-take(z[:-1],alt[1:])
    back[2:]=take(z[:-2],y[2:])-take(z[:-2],alt[2:])
    flip[1:]=(y[1:]==alt[:-1])&(alt[1:]==y[:-1])
    slope=((gap-dz)/5).clip(-2,2)
    pool=x.reshape(*y.shape,40,5).mean(-1)
    peak=take(pool,ids[y]//5)
    scale=pool.std(-1).clip(1e-5)
    peakz=((peak-pool.mean(-1))/scale).clip(-3,5)-2
    diff=((peak-pool.max(-1))/scale).clip(-3,0)
    t=A[...,5];g=A[...,1];same=A[...,8]
    H=np.stack([hist,relative,keep/6,(dz/6).clip(-2,2),(back/7).clip(-2,2),
                slope,flip,hist*same,t*hist,g*relative,peakz,diff,peakz*same,diff*same,peakz*g],-1)
    return ids[y],np.concatenate([A,H.astype("f")],axis=-1)


def gate_features(x,v,ids,pos,legacy):
    z=m.correct(x,v,ids,pos,.22,.8)
    pred,H=per_query_features(z,ids)
    scores=z[...,ids]
    patch=pred//5
    siblings=(ids//5==patch[...,None])&(ids!=pred[...,None])
    others=ids//5!=patch[...,None]
    def margin(bank,mask):
        top=take(bank,pred)
        other=np.where(mask,bank[...,ids],-np.inf).max(-1)
        return np.where(mask.any(-1),((top-other)/bank.std(-1).clip(1e-5)).clip(-4,4),0)
    a=margin(x,siblings);b=margin(v,siblings);c=margin(z,others)
    d=margin(v,others)
    lag=np.zeros_like(b)
    if len(x)>1:
        chosen=pred[1:]
        ref=v[:-1,...,ids]
        best=np.where(siblings[1:],ref,-np.inf).max(-1)
        lag[1:]=np.where(siblings[1:].any(-1),((take(v[:-1],chosen)-best)/v[:-1].std(-1).clip(1e-5)).clip(-4,4),0)
    has=siblings.any(-1)
    T=H[...,5]
    F=np.stack([np.ones_like(b),T,a,b,c,d,lag,b-lag,has,b*c,b*T,c*T],axis=-1).astype("f")
    return pred,H@legacy,F


def residual_fit(features,logits,outcomes):
    f=features.reshape(-1,features.shape[-1]).astype(float)
    base=logits.reshape(-1,2).astype(float)
    y=outcomes.reshape(-1,2)
    weights=np.zeros((f.shape[-1],2))
    reg=120.*np.eye(f.shape[-1])
    reg[0,0]=8.
    for k in range(2):
        for _ in range(10):
            p=expit(base[:,k]+f@weights[:,k])
            grad=f.T@(y[:,k]-p)-reg@weights[:,k]
            curvature=f.T@(f*(p*(1-p))[:,None])+reg
            step=np.linalg.solve(curvature,grad)
            weights[:,k]+=step
            if abs(step).max()<1e-4:break
    return weights.astype("f")


def inner_position_sets(inner,local,blocks):
    # Every unordered pair of left-out peers needs only one four-peer position model.
    x,v=inner[:,blocks],local[:,blocks]
    labels=np.broadcast_to(np.arange(200),x.shape[:-1])
    L,A=m.representations(x,v,labels//5)
    out={}
    ts=m.TIMES
    for a,b in itertools.combinations(range(6),2):
        use=[i for i in range(6) if i not in (a,b)]
        out[(a,b)]=m.fit_position(A[ts][:,use],L[ts][:,use],(labels[ts][:,use]%5),A.shape[-1])
    return out


def recipes():
    items=[]
    for calibrated in (False,True):
        for mode in ("legacy","difference"):
            for q in (.035,.05,.065):
                name=f"{'recal' if calibrated else 'base'}_{mode}_{round(1000*q):03}"
                items.append(dict(name=name,calibrated=calibrated,mode=mode,q=q))
    return items


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("scores","reference","out"):parser.add_argument("--"+a,required=True,type=Path)
    parser.add_argument("--ids",nargs="+",required=True,type=int)
    parser.add_argument("--lock",type=Path)
    args=parser.parse_args()
    plans=recipes()
    if args.lock:
        lock=json.loads(args.lock.read_text())
        for n,h in lock["code"].items():
            assert hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()==h
        assert lock["eligible"] and set(args.ids)<=set(range(6,16))
        plans=[lock["winner"],next(p for p in plans if p["name"]=="base_legacy_050")]
        plans=list({p["name"]:p for p in plans}.values())
    elif not set(args.ids)<=set(range(1,6)):
        raise ValueError("Historical evaluation requires the frozen recipe.")
    expected=pd.read_csv(args.reference/"trials.csv.gz")
    for sid in args.ids:
        root=args.out/f"S{sid:02d}"
        root.mkdir(exist_ok=True,parents=True)
        if (root/"metrics.csv").exists():raise FileExistsError(root)
        inner,iv,_=release.read(args.scores,sid,"inner")
        outer,ov,_=release.read(args.scores,sid,"outer")
        lockfile=args.reference/"locks"/f"S{sid:02d}.json"
        assert hashlib.sha256(lockfile.read_bytes()).hexdigest()==json.loads((args.reference/"lock_hashes.json").read_text())[lockfile.stem]
        folds=json.loads(lockfile.read_text())
        records=[]
        for group in range(3):
            blocks=np.arange(6*group,6*group+6)
            leave_two=inner_position_sets(inner,iv,blocks) if any(p["calibrated"] for p in plans) else {}
            for b,block in enumerate(blocks):
                f=folds[block]
                assert f["sid"]==sid and f["block"]==block+1 and set(f["outer_fit"])==set(range(1,19))-{block+1}
                ids=np.asarray(f["ids"])-1
                peers=[j for j in range(6) if j!=b]
                assert set(f["calibration"])==set((blocks[peers]+1).tolist())
                assert set(f["inner_fit"])==set(range(1,19))-set((blocks+1).tolist())
                w=np.asarray(f["risk"],"f")
                residual=None
                if leave_two:
                    h=[];offset=[];outcomes=[]
                    for j in peers:
                        pos=leave_two[tuple(sorted((b,j)))]
                        pred,logit,features=gate_features(inner[:,blocks[j]][:,ids],
                            iv[:,blocks[j]][:,ids],ids,pos,w)
                        wrong=pred!=ids
                        ts=m.TIMES
                        h.append(features[ts]);offset.append(logit[ts])
                        outcomes.append(np.stack([wrong[ts],wrong[np.minimum(ts+4,24)]],axis=-1))
                    residual=residual_fit(np.stack(h),np.stack(offset),np.stack(outcomes))
                x=outer[:,block][:,ids];v=ov[:,block][:,ids]
                pred,logits,features=gate_features(x,v,ids,f["position"],w)
                if b==0:
                    y,h,feat=gate_features(x[:7,:1],v[:7,:1],ids,f["position"],w)
                    np.testing.assert_array_equal(y,pred[:7,:1])
                    np.testing.assert_allclose(h,logits[:7,:1],atol=4e-5,rtol=1e-5)
                    np.testing.assert_allclose(feat,features[:7,:1],atol=4e-5,rtol=1e-5)
                for plan in plans:
                    pr=expit(logits+features@residual) if plan["calibrated"] else expit(logits)
                    now,later=pr[...,0],pr[...,1]
                    scores=now-.65*np.minimum(now,later) if plan["mode"]=="legacy" else now-later
                    stop=scores<=np.float32(plan["q"]);stop[-1]=True
                    at=stop.argmax(0)
                    qpred=pred[at,np.arange(len(ids))]
                    records.append(pd.DataFrame(dict(sid=sid,block=block+1,n=len(ids),name=plan["name"],
                        target=ids+1,pred=qpred+1,ms=m.MS[at])))
        frame=pd.concat(records,ignore_index=True)
        key=["sid","block","target"]
        baseline=frame[frame.name=="base_legacy_050"].sort_values(key).reset_index(drop=True)
        ref=expected[expected.sid==sid].sort_values(key).reset_index(drop=True)
        for col in key+["pred","ms","n"]:
            np.testing.assert_array_equal(baseline[col],ref[col],err_msg=f"S{sid} {col} replay")
        assert not frame.duplicated(key+["name"]).any()
        frame.to_csv(root/"trials.csv.gz",index=False,compression={"method":"gzip","mtime":0})
        rows=[dict(sid=sid,name=k,**release.measure(t)) for k,t in frame.groupby("name")]
        pd.DataFrame(rows).to_csv(root/"metrics.csv",index=False)
        print(f"S{sid:02d} verified, {len(rows)} stopping recipes",flush=True)


if __name__=="__main__":main()

