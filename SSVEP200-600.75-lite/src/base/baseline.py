"""Re-estimate all full-200 inner risk/position heads and held-out stopping thresholds."""
from pathlib import Path
import sys,os,time,json,hashlib
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'upstream'))
import wait_value as w, reproduce as rep, model as m
import numpy as np,pandas as pd
from scipy.special import xlogy
from confusion_menu import prepare_risk_training,peer_risk
from personal_gate import inner_position_sets
OLD=R.parent/'spatial66_20261210'
S=Path(os.getenv('SCORES200') or R/'rebuilt')
OUT=R/'baseline'
OUT.mkdir(exist_ok=True)
ids=np.arange(200)
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def calibrate(s):
    x,v,d=rep.read(S,s,'inner')
    folds=[]
    for g in range(3):
        ix=np.arange(6)+6*g
        xx=x[:,ix];vv=v[:,ix]
        # Preserve original calibration mix and ordering for exact reproducibility.
        standard=rep.calibrate_group(s,g,xx,vv,d)
        pos=inner_position_sets(x,v,ix)
        a,b=prepare_risk_training(xx)
        rr={key:peer_risk(a,b,[j for j in range(6) if j not in key]) for key in pos}
        for i,f in enumerate(standard):
            examples=[]
            for j in range(6):
                if j==i:continue
                key=tuple(sorted((i,j)))
                examples.append(w.evidence(xx[:,j][:,ids],vv[:,j][:,ids],ids,pos[key],rr[key]))
            _,_,q=w.calibrate(examples,ids)
            assert f['block'] not in f['calibration']+f['inner_fit']+f['outer_fit']
            folds.append(dict(block=f['block'],risk=f['risk'],position=f['position'],q=q,inner=f['inner_fit'],cal=f['calibration'],outer=f['outer_fit']))
    return folds
def run(s):
    key=f'S{s:02}';dst=OUT/f'{key}.csv';lock=OUT/f'{key}.json'
    if dst.exists() and (OUT/f'{key}_check.json').exists():return
    if not lock.exists():
        folds=calibrate(s)
        lock.write_text(json.dumps(folds))
    folds=json.loads(lock.read_text())
    x,v,_=rep.read(S,s,'outer')
    rows=[]
    for b,f in enumerate(folds):
        pred,pr,r,_=w.evidence(x[:,b][:,ids],v[:,b][:,ids],ids,f['position'],np.asarray(f['risk'],'f'))
        for mode,q in [('winner',f['q']),('release',.05)]:
            t=w.stopping(r,q)
            rows.append(pd.DataFrame(dict(sid=s,block=b+1,arm=mode,target=ids+1,pred=pred[t,ids]+1,ms=m.MS[t],confidence=1-pr[t,ids,0])))
    res=pd.concat(rows)
    assert len(res)==7200 and not res.duplicated(['block','arm','target']).any()
    res.to_csv(dst,index=False)
    check=dict(s=s,weights=sha(lock),decisions=sha(dst),score_hashes={str(ms):sha(S/key/f'{ms}.npz') for ms in m.MS})
    if s>=6 and OLD.exists():
        ref=pd.read_csv(OLD/'historical'/key/'decisions.csv.gz')
        j=res.merge(ref[(ref.menu=='200') & ref.arm.isin(['winner','release'])],on=['sid','arm','block','target'],validate='1:1')
        assert len(j)==7200
        check['changed']=int(((j.ms_x!=j.ms_y)|(j.pred_x!=j.pred_y)).sum())
    (OUT/f'{key}_check.json').write_text(json.dumps(check))
    print(key,check,flush=True)
if __name__=='__main__':
    for s in ([int(u) for u in sys.argv[1:] if u.isdigit()] or range(1,16)):
        limit=time.time()+1000
        while not (S/f'S{s:02}/500.npz').is_file():
            if '--wait' not in sys.argv or time.time()>limit:raise FileNotFoundError(s)
            time.sleep(5)
        run(s)

