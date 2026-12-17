"""A stopping model using nested split training. Targets never contribute to any mentor or student in their own panel.
The observer used by a mentor never saw the training donor it is predicting. These classroom estimates on donors
are ephemeral training covariates, never terminal commands or evaluation outcomes.
"""
from train600 import *
import mentor600 as mt,recursion600 as rt,interpret600 as it,casenet600 as kn
def extended(person,feat,v,p,b,teaching,confidence,aux):
 basic=rt.pack(person,feat,lng(A//200),v,p,b)
 x,u,prior,j=basic
 claim=v.argmax(-1)
 def adj(w):
  return t.asinh((w-w.mean(-1,keepdim=True))/2.)
 def comp(w):
  return t.asinh(w-picked(w,claim)[...,None])
 # Structured, conditional future measurements of each direction and competing role.
 features=[adj(teaching-v),comp(teaching-v),adj(teaching),comp(teaching),adj(teaching-p.clip(min=1e-7).log())]
 for i in range(8):
  conf=confidence[...,i]
  features.append(conf)
  features.append(p*conf)
  features.append(t.logit(conf.clip(1.e-4,.9999))*.28)
  if i>0:features.append(conf-confidence[...,0])
 extra=t.stack(features,-1).transpose(0,1)
 return t.cat((x,extra,aux),-1),u,prior,j
def imitate(s,tutor,aux):
 a=rt.anchor(s);f=rt.feature_bank(s)
 y,vote,group=tutor
 center=lambda z:z-z.mean(-1,keepdim=True)
 v=a['proposed']
 d=.36*(.94*center(y)-center(v))
 v=v+d
 post=(a['own_lp']+.74*d).softmax(-1)
 p0=t.logit(a['base'].clip(1.e-5,1-1.e-5))
 p1=t.logit(group.clip(1.e-5,1-1.e-5))
 b=t.sigmoid(.25*p0+.75*p1)
 return extended(a,f,v,post,b,y,vote,aux)
def helddata(s):
 scopes(s)
 a,c=it.acquire(s)
 z=it.evidence(a,c,A//200,boost=.10)
 return extended(rt.anchor(s),rt.feature_bank(s),gpu(z['v']),gpu(z['p']),gpu(z['b']),gpu(a['branch']),gpu(a['future']),kn.support(s))
def tagid(s):return -101-mt.fold(s)
def roster(s):return [j for j in ALL if mt.fold(j)!=mt.fold(s)]
def verify(s,names):
 assert names==roster(s) and s not in names
 for j in names:
  w=mt.names(mt.pair(s,j))
  assert s not in w and j not in w
def panel(ref):
 # Panel labels include only the twelve remaining donors, with three individuals held out for the entire fit.
 names=roster(ref);verify(ref,names);data={}
 for d in names:
  b=mt.br.personal_plus(d,'minimal')
  X,G=mt.bl.training_data([d])
  tutor=mt.simulate(ref,d,b,(X,G))
  data[d]=imitate(d,tutor,kn.support(d))
  assert all(t.isfinite(v).all() for v in data[d])
  del b,X,G,tutor
 return data
def fitmodel(ref,seed,tag='panel',epochs=13,mode='scalar'):
 path=netpath(tag,tagid(ref),seed)
 if not path.exists():
  start=time.time();data=panel(ref)
  print('nested fit',ref,tag,seed,'prepared',round(time.time()-start,2),flush=True)
  args=mt.SimpleNamespace(tag=tag,epochs=epochs,batch=384)
  if mode=='scalar':rt.fit(data,roster(ref),tagid(ref),seed,args)
  else:
   import dual600
   dual600.optimize(data,roster(ref),tagid(ref),seed,args,mode)
 return path
