from pathlib import Path
import os, hashlib, json, datetime
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
C=Path(os.environ['C0'])
groups={'dev':range(1,6),'history':range(6,16),'all':range(1,16)}
ms=np.arange(20,501,20)
y=np.tile(np.arange(200),18)
a=np.arange(3600)
def sha(f):
 with open(f,'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def save(file,**kw):
 f=Path(file); tmp=f.with_suffix('.tmp.npz')
 np.savez(tmp,**kw);tmp.replace(f)
def itr(p,t):
 return 60000*(np.log2(200)+p*np.log2(max(1e-15,p))+(1-p)*np.log2(max(1e-15,1-p)/199))/(500+t)
def stat(h,m,yy=y):
 correct=h==yy
 same=h//5==yy//5
 ctr=yy%5==4
 p=correct.mean();t=m.mean()
 return dict(n=len(h),hits=int(correct.sum()),acc=p,ms=t,itr=itr(p,t),serial=itr(p,t+140),same=int((same&~correct).sum()),cross=int((~same).sum()),center=correct[ctr].mean(),outer=correct[~ctr].mean(),center_ms=m[ctr].mean(),limit=(m==500).mean())
def agg(df,keys):
 rows=[]
 for scope,ss in groups.items():
  u=df[df.sid.isin(ss)]
  if len(u.sid.unique())!=len(ss):continue
  for k,f in u.groupby(keys,sort=False):
   assert len(f)==len(ss) and f.sid.nunique()==len(ss)
   row=dict(scope=scope,**{q:f[q].iloc[0] for q in keys})
   for v in f:
    if v in keys or v=='sid':continue
    row[v]=f[v].sum() if v in ('hits','same','cross','n','gain','loss','held_gain','held_loss') else f[v].mean()
   rows.append(row)
 return pd.DataFrame(rows)
def basegrid(s):
 with np.load(C/f'decisions/grid{s:02}.npz') as f:
  j=f['models'].tolist().index('both14')
  return f['h'][j].astype(int),f['r'][j],f['p'][j]
def first(risk,q,step=1):
 z=risk[step-1::step]<=q
 z[-1]=True
 return (np.argmax(z,axis=0)+1)*step-1
def run():
 df=pd.read_csv(C/'tables/commands200.csv')
 assert len(df)==54000 and df.n.eq(200).all()
 rows=[]; files=[C/'tables/commands200.csv',C/'fixed_lock.json',C/'transfer_grid_lock.json',C/'tables/grid_summary.csv']
 sub=[]
 for s in range(1,16):
  u=df[df.sid==s].sort_values(['block','target'])
  assert np.array_equal(u.target.to_numpy(),y+1) and np.array_equal(u.block.to_numpy(),a//200+1)
  h,r,p=basegrid(s)
  assert h.shape==r.shape==p.shape==(25,3600) and (h>=0).all() and (h<200).all() and np.isfinite(r).all()
  k=first(r,.7)
  pred=h[k,a]
  assert (u.transfer_pred.to_numpy()==pred+1).all() and (u.transfer_ms.to_numpy()==ms[k]).all()
  files.append(C/f'decisions/grid{s:02}.npz')
  for mode,idx,hyp in [('grid20',k,pred),('grid100',first(r,.7,5),None),('hold100',k//5*5+4,pred),('fixed100',np.full(3600,4),None),('fixed200',np.full(3600,9),None)]:
   if hyp is None:hyp=h[idx,a]
   for name,b in [('all18',slice(None)),('last',slice(-200,None))]:
    rows.append(dict(sid=s,mode=mode,part=name,**stat(hyp[b],ms[idx][b],y[b])))
  g=y//5;d=y%5;dt=pred%5; same=pred//5==g; good=pred==y
  out=(g//8==0)|(g//8==4)|(g%8==0)|(g%8==7)
  kind=np.select([good,~same,d==4,dt==4,abs(d-dt)==2],['hit','cross','miss_center','false_center','opposite'],default='orthogonal')
  sub.append(pd.DataFrame(dict(sid=s,patch=g+1,position=d,estimate=dt,zone=np.where(out,'boundary','interior'),kind=kind,ms=ms[k],correct=good,confidence=p[k,a],slow=(ms[k]>200))))
 v=pd.DataFrame(rows)
 v.to_csv('tables/clock_subjects.csv',index=False)
 j=agg(v,['mode','part']);j.to_csv('tables/clock.csv',index=False)
 z=j[(j.part=='all18')&(j['mode']=='grid20')].set_index('scope')
 assert abs(z.loc['all','itr']-589.9502822850754)<1e-8 and z.loc['all','hits']==48815 and z.loc['history','hits']==32439
 err=pd.concat(sub,ignore_index=True)
 for scope,ids in groups.items():
  f=err[err.sid.isin(ids)]
  f.groupby(['kind']).agg(count=('ms','size'),ms=('ms','mean'),confidence=('confidence','mean')).to_csv('tables/errors_'+scope+'.csv')
  f.groupby(['zone','position']).agg(n=('ms','size'),accuracy=('correct','mean'),ms=('ms','mean'),slow=('slow','mean')).to_csv('tables/geometry_'+scope+'.csv')
  f.groupby(['sid','patch','position','estimate','kind']).agg(n=('ms','size'),ms=('ms','mean')).to_csv('tables/patches_'+scope+'.csv')
 lock=dict(created=datetime.datetime.now().astimezone().isoformat(),files={str(x):sha(x) for x in files+[Path(__file__)]})
 Path('locks/source.json').write_text(json.dumps(lock,indent=2))
 print(j[(j.part=='all18')][['scope','mode','hits','acc','ms','itr','center','center_ms']].to_string(index=False))
 print('PASS 54000 exact labels and times')
if __name__=='__main__':run()
