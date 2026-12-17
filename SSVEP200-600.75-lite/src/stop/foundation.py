"""Common definitions for the DGX-only 600 challenge. Only full-release metrics may use query labels."""
from pathlib import Path
import os,json,sys,hashlib,time,datetime
import numpy as np,pandas as pd
from scipy.special import softmax,logsumexp,expit
from scipy.stats import t as tdist
R=Path(__file__).resolve().parent;REF=Path(os.environ['EXP0']);C0=Path(os.environ['C0'])
DEV=list(range(1,6));HIST=list(range(6,16));ALL=DEV+HIST
GROUPS={'dev':DEV,'history':HIST,'all':ALL}
M=np.arange(20,501,20);Y=np.tile(np.arange(200),18);A=np.arange(3600)
T=np.arange(25)[:,None];D=np.arange(5);DI=['R','D','L','U','C']
def sha(f):
 with Path(f).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def load(f):
 with np.load(f,allow_pickle=False) as d:return dict(d)
def save(path,**data):
 p=Path(path);tmp=p.with_suffix('.part.npz')
 np.savez(tmp,**data);tmp.replace(p)
def stamp():return datetime.datetime.now().astimezone().isoformat()
def put(path,x):
 with Path(path).open('x') as h:json.dump(x,h,indent=2,sort_keys=True,ensure_ascii=False)
def read(path):return json.loads(Path(path).read_text())
def scopes(s):
 assert s in ALL
 from portable import approved
 approved(__file__)
def ids(s,group):return [v for v in group if v!=s]
def verify(kind):
 for key,h in read('locks/'+kind+'.json')['hash'].items():assert sha(key)==h,key
def itrate(p,w):
 u=np.asarray(p);a=np.maximum(u,1.e-14);b=np.maximum(1.-u,1.e-14)
 return 60000*(np.log2(200)+a*np.log2(a)+b*np.log2(b/199))/(500.+np.asarray(w))
def first(r,q=.7):
 ok=(r<=q);ok[-1,...]=True
 return np.argmax(ok,axis=0)
def ctr(z):return z-z.mean(-1,keepdims=True)
def take(x,k):return np.take_along_axis(x,k[...,None].astype(int),axis=-1)[...,0]
def old(s,tag='ext'):
 scopes(s)
 prefix=tag.removeprefix('pool_')
 if prefix=='old':prefix='ext'
 if tag.startswith('pool_'):
  d=load(REF/f'pred/{tag}_records{s:02}.npz');h,r=d['h'],d['r']
 else:
  with np.load(REF/f'pred/{prefix}_records{s:02}.npz') as a:
   h=a['h_'+tag];r=a['r_'+tag]
 k=first(r)
 return h.astype(int),r,k,h[k,A].astype(int)
def features(s):
 scopes(s)
 return load(REF/f'cache/full{s:02}.npz')
def views(s,tag='ext'):
 scopes(s)
 data=load(REF/f'pred/{tag}{s:02}.npz')
 assert data['donors'].tolist()==ids(s,ALL if tag=='ext' else DEV)
 return np.vstack([data['hier4'],data['hier5']])
def update(x,z):
 v,p=x['v'],x['p']
 a=.5*(z[:3].mean(0).astype('d')+z[3:].mean(0).astype('d'))
 b=ctr(v);l=np.log(p.clip(1.e-35))
 d=1.4*np.tanh((.93*a-b)/4.)
 p1=softmax(l+.45*d,axis=-1)
 p2=.8425*p+.1575*np.mean([softmax(l+4*np.tanh((.93*y.astype('d')-b)/4.),axis=-1) for y in z],axis=0)
 return v+d,p1,p2
def choose(x,v):
 d=v.argmax(-1);b=x['pb']
 return np.where((1-b)*x['share']>b*take(softmax(v,axis=-1),d),x['rival'],x['g']*5+d)
def stat(p,k,y=Y):
 assert len(p)==len(k)==len(y)
 good=p==y;acc=good.mean();ms=M[k].mean()
 same=p//5==y//5;d=y%5;j=p%5;center=d==4
 opp=(np.abs(d-j)==2)&~center&(j!=4)
 return dict(n=len(y),hits=int(good.sum()),itr=float(itrate(acc,ms)),acc=acc,ms=ms,serial=float(itrate(acc,ms+140)),
  cross=int((~same).sum()),inner=int((same&~good).sum()),miss=int((center&same&~good).sum()),false=int((~center&same&(j==4)).sum()),
  opp=int((same&opp).sum()),orth=int((same&~center&(j!=4)&~opp&~good).sum()),center=float(good[center].mean()),outer=float(good[~center].mean()),
  center_w=float(M[k[center]].mean()),limit=int((k==24).sum()))
def summarise(k,h,refk,refh):
 p=h[k,A];p0=refh[refk,A];good=p==Y;gold=p0==Y
 held=(h[refk,A]==Y);cross=(refh[k,A]==Y)
 q=stat(p,k);o=stat(p0,refk)
 return dict(**q,ditr=q['itr']-o['itr'],dms=q['ms']-o['ms'],dpp=100.*(q['acc']-o['acc']),
   net=q['hits']-o['hits'],gain=int((good&~gold).sum()),loss=int((~good&gold).sum()),early=int((k<refk).sum()),late=int((k>refk).sum()),
   held_net=int(held.sum()-gold.sum()),time_net=int(cross.sum()-gold.sum()),dshort=int((k<=4).sum()-(refk<=4).sum()))
def cell(v):return np.asarray(v).item()
def base_ref(s):
 df=pd.read_csv(REF/'tables/ext_people.csv');return df[df.sid==s].iloc[0]
def diag():
 cert=read(REF/'locks/ext_scores.json')
 for k,h in {**cert['files'],**cert['traces']}.items():assert sha(REF/k)==h
 before=read(REF/'locks/model.json')
 assert sha(REF/'locks/model.json')==cert['lock']
 assert before['targets']==200 and before['channels']==66 and before['calibration']==17
 rows=[];grids=[];regions=[];baseline=[]
 for s in DEV:
  hh,rr,k0,p=old(s);o=stat(p,k0)
  z=views(s);x=features(s);v,p1,p2=update(x,z)
  assert np.array_equal(hh,choose(x,v))
  r0=base_ref(s)
  assert abs(o['itr']-r0.itr)<1.e-8 and o['hits']==r0.hits
  assert np.array_equal(old(s,'pool_ext')[0],hh)
  for name in ['old','main','ext','pool_ext']:
   h,r,k,p=old(s,name);baseline.append(dict(sid=s,branch=name,**summarise(k,h,k0,hh)))
  for q in np.arange(-.6,1.6,.025):
   k=first(rr,q);grids.append(dict(sid=s,q=round(q,4),**summarise(k,hh,k0,hh)))
  # Pure descriptive oracle using dev labels only. No oracle is used or cached in the predictive inputs.
  for lead in [1,2,3,5,10]:
   k=(k0-lead).clip(0);lab=hh[k,A]
   for name,j in [('all',A>=0),('center',Y%5==4),('outer',Y%5!=4),('in100',(k<=4)&(k0>4))]:
    oldok=hh[k0,A]==Y;now=lab==Y
    rows.append(dict(sid=s,lead=lead,subset=name,n=j.sum(),saving=(M[k0]-M[k])[j].sum(),gain=(j&now&~oldok).sum(),
      loss=(j&oldok&~now).sum(),agree=(j&(lab==hh[k0,A])).sum(),wrong_patch=(j&(lab//5!=Y//5)).sum()))
  for j,w in enumerate(M):
   oldok=hh[k0,A]==Y;now=hh[j]==Y;waiting=k0>j
   right=hh[j]//5==Y//5
   regions.append(dict(sid=s,w=w,n=waiting.sum(),early_ok=(now&waiting).sum(),late_ok=(oldok&waiting).sum(),
    gain=(now&waiting&~oldok).sum(),loss=(~now&waiting&oldok).sum(),patch_miss=(~right&waiting).sum(),
    block_ok_dir_wrong=(right&waiting&~now).sum(),future_corrects=((~now)&waiting&oldok&right).sum()))
 df=pd.DataFrame(baseline);df.to_csv('dev/baseline.csv',index=False)
 print(df.groupby('branch')[['hits','itr','acc','ms','inner']].mean().round(5))
 g=pd.DataFrame(grids);g.to_csv('dev/threshold_ref.csv',index=False)
 f=g.groupby('q')[['itr','acc','ms','net','dms']].mean()
 print('scalar thresholds',f.loc[[.45,.6,.65,.7,.75,.85,1.0,1.2]].round(3))
 ed=pd.DataFrame(rows);ed.to_csv('dev/oracle_lead.csv',index=False)
 print(ed[ed.subset=='all'].groupby('lead')[['n','saving','gain','loss','agree','wrong_patch']].sum())
 pd.DataFrame(regions).to_csv('dev/oracle_group.csv',index=False)
def init():
 sources=[Path('PLAN.md'),Path('env.sh'),Path('foundation.py'),REF/'locks/model.json',REF/'locks/ext_scores.json',REF/'locks/pool_ext_scores.json',REF/'tables/ext_people.csv',REF/'tables/scorecard.csv',REF/'spatial66_evidence.zip.sha256']
 for s in ALL:
  sources+=[REF/f'{n}{s:02}.npz' for n in ('cache/full','cache/bank','cache/edges','pred/ext','pred/ext_records','pred/pool_ext_records')]
 put('locks/origin.json',dict(created=stamp(),hash={str(p):sha(p) for p in sources}))
 print('verified archive identity and sealed',len(sources),'input files')
if __name__=='__main__':
 if 'init' in sys.argv:init()
 diag()
