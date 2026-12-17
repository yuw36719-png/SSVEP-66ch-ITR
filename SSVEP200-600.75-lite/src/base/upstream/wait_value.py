"""Learn the value of waiting one more check from independent calibration trajectories."""
import argparse
import hashlib
import json
from pathlib import Path
from personal_gate import m, per_query_features, release, inner_position_sets
from confusion_menu import prepare_risk_training, peer_risk, utility
import numpy as np
import pandas as pd
from scipy.special import expit,xlogy

QGRID=np.array([.025,.035,.045,.05,.055,.065,.075,.09,.12,.16],dtype="f")


def evidence(x,v,ids,pos,w):
    z=m.correct(x,v,ids,pos,.22,.8)
    pred,H=per_query_features(z,ids)
    pr=expit(H@w)
    risk=pr[...,0]-.65*np.minimum(pr[...,0],pr[...,1])
    t=H[...,5]
    base=np.stack([pr[...,0],pr[...,1],risk,risk**2,t,t*t,H[...,1],H[...,2],H[...,4],H[...,19]],axis=-1)
    sibling=(ids//5==pred[...,None]//5)&(ids!=pred[...,None])
    rivals=ids//5!=pred[...,None]//5
    def gap(bank,mask):
        target=np.take_along_axis(bank,pred[...,None],-1)[...,0]
        alt=np.where(mask,bank[...,ids],-np.inf).max(-1)
        return np.where(mask.any(-1),((target-alt)/bank.std(-1).clip(1e-6)).clip(-4,4),0)
    lg=gap(x,sibling);ll=gap(v,sibling);bc=gap(z,rivals);vc=gap(v,rivals)
    extra=np.stack([lg,ll,bc,vc,sibling.sum(-1),H[...,8],(lg*ll<0),ll*t,bc*t,
                    ll*pr[...,0],bc*pr[...,0]],axis=-1)
    return pred,pr,risk,np.concatenate([base,extra],-1).astype("f")


def stopping(risk,threshold):
    hit=risk<=threshold
    hit[-1]=True
    return hit.argmax(0)


def next_base(risk):
    # Each entry gives the first legacy stop *after* this look, ignoring prior stops.
    T,N=risk.shape
    nxt=np.full((T,N),T-1,dtype=np.int16)
    for t in range(T-3,-1,-1):
        nxt[t]=np.where(risk[t+1]<=.05,t+1,nxt[t+1])
    return nxt


def calibrate(examples,ids):
    target=ids
    baseline_results=[]
    curves=[]
    for pred,pr,risk,h in examples:
        at=stopping(risk,.05)
        ix=(at,np.arange(len(target)))
        baseline_results.append((pred[ix]==target,m.MS[at]))
        block=[]
        for q in QGRID:
            at=stopping(risk,q)
            ix=(at,np.arange(len(target)))
            block.append(utility(pred[ix],m.MS[at],pr[ix][...,0],target))
        curves.append(block)
    stats=np.asarray(curves)
    qhat=float(QGRID[np.argmax(stats.mean(0)-.5*stats.std(0,ddof=1)/np.sqrt(len(examples)))])
    good=np.concatenate([pair[0] for pair in baseline_results])
    p=(good.sum()+.95*8)/(len(good)+8)
    sec=np.concatenate([pair[1] for pair in baseline_results]).mean()/1000+.5
    n=len(ids)
    bits=np.log2(n)+(xlogy(p,p)+xlogy(1-p,(1-p)/(n-1)))/np.log(2)
    cost=float(np.clip((bits/sec)/np.log2((n-1)*p/(1-p)),.35,1.25))
    F=[];Y=[]
    for pred,pr,risk,h in examples:
        nr=next_base(risk)
        err=(pred!=target).astype("f")
        future=np.take_along_axis(err,nr,axis=0)
        wait=(nr-np.arange(len(m.MS))[:,None])*.020
        # Sign positive means the avoided error is worth the additional latency.
        residual=(err-future-cost*wait)-(risk-.05)
        F.append(h[:-1].reshape(-1,h.shape[-1]));Y.append(residual[:-1].ravel())
    x=np.concatenate(F).astype("d");y=np.concatenate(Y)
    mean=x.mean(0);scale=x.std(0).clip(.08)
    design=np.column_stack([np.ones(len(x)),((x-mean)/scale).clip(-5,5)])
    models={}
    looks=len(m.MS)-1
    for features in ("base","spatial"):
        d=11 if features=="base" else design.shape[-1]
        mat=design[:,:d];gram=mat.T@mat/looks;rhs=mat.T@y/looks
        for penalty in (20.,80.):
            reg=np.eye(d)*penalty;reg[0,0]=8
            coef=np.linalg.solve(gram+reg,rhs)
            models[features,penalty]=(mean[:d-1],scale[:d-1],coef)
    return models,cost,qhat


def predictions(ev,models,qhat):
    p,_,r,h=ev
    out={"legacy":stopping(r,.05),"threshold065":stopping(r,.065),"threshold_nested":stopping(r,qhat)}
    for (mode,penalty),(center,scale,w) in models.items():
        x=((h[...,:len(center)]-center)/scale).clip(-5,5)
        correction=w[0]+x@w[1:]
        for shrink in (.5,1.):
            out[f"{mode}_{int(penalty)}_{int(100*shrink)}"]=stopping(r-.05+shrink*correction,0.)
    return out


def run(sid,args):
    root=args.out/f"S{sid:02d}";root.mkdir(exist_ok=True,parents=True)
    if (root/"metrics.csv").exists():return
    inner,iv,_=release.read(args.scores,sid,"inner")
    outer,ov,_=release.read(args.scores,sid,"outer")
    path=args.reference/"locks"/f"S{sid:02d}.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((args.reference/"lock_hashes.json").read_text())[path.stem]
    folds=json.loads(path.read_text())
    for g in range(3):
        fp=root/f"decisions{g}.csv.gz"
        params=root/f"group{g}_parameters.json"
        if params.exists() and fp.exists():continue
        blocks=np.arange(6*g,6*g+6)
        pos=inner_position_sets(inner,iv,blocks)
        features,errors=prepare_risk_training(inner[:,blocks])
        risk={key:peer_risk(features,errors,[s for s in range(6) if s not in key]) for key in pos}
        logs=[];rows=[]
        for b,block in enumerate(blocks):
            f=folds[block]
            peers=[j for j in range(6) if j!=b]
            assert set(f["calibration"])==set((blocks[peers]+1).tolist())
            assert set(f["inner_fit"])==set(range(1,19))-set((blocks+1).tolist())
            assert set(f["outer_fit"])==set(range(1,19))-{block+1}
            for menu,ids in (("personal",np.asarray(f["ids"])-1),("200",np.arange(200))):
                examples=[]
                for j in peers:
                    key=tuple(sorted((j,b)))
                    examples.append(evidence(inner[:,blocks[j]][:,ids],iv[:,blocks[j]][:,ids],ids,pos[key],risk[key]))
                models,cost,qhat=calibrate(examples,ids)
                logs.append(dict(sid=sid,block=int(block+1),menu=menu,cost=cost,nested_q=qhat,
                     fit_blocks=f["calibration"],models={f"{mode}_{penalty}":[a.tolist() for a in arrays]
                     for (mode,penalty),arrays in models.items()}))
                z=evidence(outer[:,block][:,ids],ov[:,block][:,ids],ids,f["position"],np.asarray(f["risk"],"f"))
                if b==0:
                    # Changing query batch membership and truncating the future preserves observed features.
                    first=evidence(outer[:5,block][:,ids[:1]],ov[:5,block][:,ids[:1]],ids,f["position"],np.asarray(f["risk"],"f"))
                    for full,one in zip(z,first):np.testing.assert_allclose(one,full[:5,:1],atol=.0001,rtol=.0001)
                at=predictions(z,models,qhat)
                for name,stop in at.items():
                    pred=z[0][stop,np.arange(len(ids))]
                    rows.append(pd.DataFrame(dict(sid=sid,block=block+1,name=name,menu=menu,n=len(ids),
                          target=ids+1,pred=pred+1,ms=m.MS[stop])))
        params.write_text(json.dumps(logs,separators=(",",":")))
        temp=fp.with_name("decisions.partial.gz")
        pd.concat(rows,ignore_index=True).to_csv(temp,index=False,compression={"method":"gzip","mtime":0})
        temp.replace(fp)
        print(f"S{sid:02d} group {g} complete",flush=True)
    df=pd.concat([pd.read_csv(root/f"decisions{g}.csv.gz",dtype={"menu":str}) for g in range(3)])
    ref=pd.read_csv(args.reference/"trials.csv.gz").query("sid==@sid").sort_values(["block","target"])
    base=df[(df.menu=="personal")&(df.name=="legacy")].sort_values(["block","target"])
    for k in ("block","target","pred","ms","n"):np.testing.assert_array_equal(base[k],ref[k])
    pd.DataFrame([dict(sid=sid,menu=menu,name=name,**release.measure(t))
          for (menu,name),t in df.groupby(["menu","name"])]).to_csv(root/"metrics.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("scores","reference","out"):parser.add_argument("--"+k,required=True,type=Path)
    parser.add_argument("--ids",type=int,nargs="+",choices=range(1,6),required=True)
    args=parser.parse_args()
    for sid in args.ids:run(sid,args)

