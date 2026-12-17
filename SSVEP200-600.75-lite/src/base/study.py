"""Shared protocols and subject-level outcomes. No label argument in scoring functions."""
from pathlib import Path
import sys,os,json,hashlib,time
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS']:os.environ[k]='1'
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'upstream'))
import numpy as np, pandas as pd, scipy
from scipy.special import softmax, log_softmax, xlogy
import raw_eeg,operators as op
OLD=R.parent/'spatial66_20261210'
DATA=Path(os.getenv('MING_OFFLINE') or json.loads((OLD/'run_config.json').read_text(encoding='utf-8-sig'))['data'])
P=R/'outputs'; P.mkdir(exist_ok=True)
W=R/'weights'; W.mkdir(exist_ok=True)
F=np.array([8+i%8+.2*(i//8) for i in range(40)])
PH=((5*(np.arange(40)%8)+np.arange(40)//8)*7%40)*np.pi/20
ID=np.arange(200);G=ID//5;D=ID%5
MONT={66:np.arange(66),32:np.r_[17:36,53:66],21:np.r_[17:36,59,63],9:np.r_[21,27:30,31:34,59,63],3:np.r_[31:34]}
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def eeg(s):return raw_eeg.read(DATA,s)
def zscore(x,axis=-1):
    return (x-x.mean(axis,keepdims=True))/x.std(axis,keepdims=True).clip(1e-6)
def bits(p,n=200):
    return np.log2(n)+(xlogy(p,p)+xlogy(1-p,(1-p)/(n-1)))/np.log(2)
def metrics(y,h,conf,ms,n=200):
    y,h,conf=map(np.asarray,(y,h,conf))
    p=(h==y).mean();t=float(np.mean(ms));b=60*bits(p,n)
    assert (h>=0).all() and (h<n).all() and np.isfinite(conf).all() and len(h)==len(y)
    f1=(2*np.bincount(y[h==y],minlength=n)/(np.bincount(y,minlength=n)+np.bincount(h,minlength=n)).clip(1)).mean()
    ece=np.abs(np.bincount(np.minimum(9,(10*conf).astype(int)),weights=(h==y).astype(float)-conf)).sum()/len(y)
    return dict(n=n,trials=len(y),acc=p,f1=f1,ece=ece,ms=t,itr=b/(.5+t*.001),pure=b/(t*.001),serial=b/(.64+t*.001),period=b)
def record(bank,name,score,ms,ids=ID,reps=12,extra=0,seed=0,**kw):
    assert score.ndim==2 and score.shape[1]==200 and np.isfinite(score).all()
    y=np.tile(ID,len(score)//200)
    h=score.argmax(-1);conf=softmax(score,axis=-1).max(-1)
    sel=np.isin(y,ids);hits=y==h
    oracle=score.reshape(-1,40,5)[np.arange(len(y)),y//5].argmax(1)==y%5
    ncal=len(ids)*reps+extra
    bank['rows'].append(dict(model=name,seed=seed,targets=len(ids),reps=reps,extra=extra,cal=ncal,cal_sec=ncal,
        seen=hits[sel].mean(),unseen=hits[~sel].mean() if (~sel).any() else np.nan,
        patch=(h//5==y//5).mean(),oracle=oracle.mean(),oracle_unseen=oracle[~sel].mean() if (~sel).any() else np.nan,
        **metrics(y,h,conf,ms),**kw))
    bank['pred'].append(h.astype('u1'));bank['conf'].append(conf.astype('f'))
    bank['mask'].append(np.isin(ID,ids))
def make():return dict(rows=[],pred=[],conf=[],mask=[])
def finish(bank,key,s):
    df=pd.DataFrame(bank.pop('rows'));df.insert(0,'sid',s)
    np.savez_compressed(P/f'{key}_{s:02}.npz',**bank)
    out=P/f'{key}_{s:02}.csv'
    df.to_csv(out.with_suffix('.partial'),index=False);out.with_suffix('.partial').replace(out)
    print(key,s,len(df),time.strftime('%H:%M:%S'),flush=True)
def guard(s):
    if s>5:
        lock=json.loads((R/'freeze.json').read_text())
        for file,val in lock['files'].items(): assert sha(R/file)==val,file
def run(fn,key):
    for s in map(int,sys.argv[1:]):
        guard(s)
        if not (P/f'{key}_{s:02}.csv').exists():fn(s)
def logits(x,temp=4):return zscore(x)*temp
def prefix(x,ms):return x[...,:35+ms//4]
def make_symbols():
    dx=np.array([36,0,-36,0,0])[D];dy=np.array([0,36,0,-36,0])[D]
    df=pd.DataFrame(dict(label=ID+1,patch=G+1,row=G//8+1,col=G%8+1,hz=F[G],phi_pi=PH[G]/np.pi,
        gaze=np.array(['right','down','left','up','center'])[D],dx=dx,dy=dy,
        approx_figS1_x=288+192*(G%8)+dx,approx_figS1_y=196+192*(G//8)+dy,
        nominal_relative_x=194*(G%8)+dx,nominal_relative_y=194*(G//8)+dy))
    df.to_csv(R/'targets.csv',index=False,float_format='%.4f')
    assert len(df.drop_duplicates(['hz','gaze']))==200
    names='OCB2h O2h PPO6h OCB2 PPO9h P5h OCB1h POOz P8h P10h PO10h POO1 P9h O1h P6h POO6h PPO7h P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2 CB1 CB2 PPOz P2h OCB1 PO9h PPO8h POO8 P7h POO9h P1h P4h POO2 PPO10h POO7 POO5h PPO5h POO10h P3h P9 P10 PPO3h PPO1h PPO2h PO9 PO5 PO1 PPO4h PO2 PO6 PO10 CBz'.split()
    assert len(set(names))==66
    path=R.parents[1]/'adaptive_sampling/.venv-reference/Lib/site-packages/mne/channels/data/montages/standard_1005.elc'
    lines=path.read_text().splitlines()
    coords={n:np.fromstring(x,sep=' ') for x,n in zip(lines[5:351],lines[352:])}
    xyz=np.array([coords.get(n,[np.nan]*3) for n in names])
    a=np.arange(66)
    table=pd.DataFrame(dict(row=a+1,verified_name='',measured_xyz='',hypothesis_S11=names,atlas_x_mm=xyz[:,0],atlas_y_mm=xyz[:,1],atlas_z_mm=xyz[:,2],
        region_guess=['occipital' if n.startswith(('O','CB')) else ('parieto-occipital' if 'O' in n else 'parietal') for n in names],
        **{f'layout{k}':np.isin(a,v) for k,v in MONT.items()}))
    table.to_csv(R/'electrodes.csv',index=False)
    dist=np.linalg.norm(xyz[:,None]-xyz[None],axis=-1)
    mirror=np.linalg.norm(xyz[:,None]*[-1,1,1]-xyz[None],axis=-1)
    np.savez(R/'relations.npz',SameFlicker=G[:,None]==G,SameFrequency=F[G,None]==F[G],SamePhase=PH[G,None]==PH[G],
        SameRelativePosition=D[:,None]==D,RelativeGaze=np.eye(5)[D],Harmonic=F[:,None]*np.arange(1,6),
        SpatialDistance_proxy=dist,AdjacentElectrode_proxy=(dist<25)&(dist>0),MirrorElectrode_proxy=mirror<10)
if __name__=='__main__':make_symbols()

