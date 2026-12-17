"""Produce the registered, subject-excluding neural weights. Fit only uses one-person feature banks."""
from seal import *
import neuro4 as n4, head5x as n5
import torch as t
import gc,time
Path('pred').mkdir(exist_ok=True)
def use(branch):
 n4.Compare=n5.PairHead if branch==5 else n5.Compare
 return n5.pack5 if branch==5 else n5.collate
def model_ids(s,ext):
 if ext:
  return [x for x in groups['all'] if x!=s],s,'extended'
 if s in groups['dev']:
  return [x for x in groups['dev'] if x!=s],s,'dev'
 return list(groups['dev']),0,'pooled'
def spec(s,ext,branch):
 ids,hold,k=model_ids(s,ext)
 tag=('pairs' if branch==5 else 'neuro') if k=='dev' else k+str(branch)
 return ids,hold,tag
def validate_banks(ids):
 for sid in ids:
  if sid>5:
   md=json.loads(Path(f'locks/subject{sid:02}.json').read_text())
   for k,h in md.items():
    if 'bank' in k or 'edges' in k:assert sha(k)==h,k
def fit(s,ext=False):
 tic=time.time();ids,hold,k=model_ids(s,ext)
 assert s not in ids and len(ids)==(14 if ext else (4 if s<=5 else 5))
 validate_banks(ids)
 for branch in [4,5]:
  _,_,tag=spec(s,ext,branch)
  data=use(branch)(ids)
  for style in (['hier'] if ext else ['hier','direct']):
   for seed in SEEDS:
    n4.fitnet(data,ids,hold,style,seed,tag,14)
  del data
  gc.collect();t.cuda.empty_cache()
  print('readout trained',s,k,branch,round(time.time()-tic,2),'s',flush=True)
def file(s,ext=False):return Path('pred')/(('ext' if ext else 'main')+f'{s:02}.npz')
@t.inference_mode()
def predict(s,ext=False):
 if file(s,ext).exists():return
 tic=time.time()
 validate_banks([s])
 out={};manifest={}
 for branch in [4,5]:
  ids,hold,tag=spec(s,ext,branch)
  assert s not in ids
  q=use(branch)([s])
  for style in (['hier'] if ext else ['hier','direct']):
   vals=[]
   for seed in SEEDS:
    path=n4.weightpath(hold,style,seed,tag)
    manifest[str(path)]=sha(path)
    d=t.load(path,map_location='cpu',weights_only=True)
    assert d['ids']==ids and s not in d['ids'] and d['style']==style
    vals.append(n4.predict(q,hold,style,seed,tag))
   vals=np.stack(vals)
   assert vals.shape==(3,25,3600,5) and np.isfinite(vals).all()
   out[style+str(branch)]=vals
   if s<=5 and not ext:
    old=np.load(f'cache/{tag}{style}{s:02}.npz')[tag+style]
    diff=np.max(abs(vals.mean(0)-old));assert diff<1.e-5,(s,tag,diff)
  del q
 save(file(s,ext),**out,manifest=np.array(json.dumps(manifest,sort_keys=True)),donors=np.array(ids))
 print('predicted',s,ext,round(time.time()-tic,2),flush=True)
