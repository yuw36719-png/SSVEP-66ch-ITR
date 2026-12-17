"""Inner calibration of an explicit waiting-outcome teacher.
Only donor-private observations enter. A pair of whole three-person groups is excluded at once.
The teacher is never used at deployment. It receives no scores from a previous transfer model.
"""
from train600 import *
import branch600 as br,block600 as bl
from itertools import combinations
from types import SimpleNamespace
fold=lambda s:(s-1)%5
panels=list(combinations(range(5),2))
def names(held):
 return [s for s in ALL if fold(s) not in held]
def pair(s,j):
 i,k=sorted([fold(s),fold(j)]);assert i!=k
 return i,k
def number(panel):
 return -11-panels.index(tuple(panel))
def ndest(tag,pan,seed):return netpath(tag,number(pan),seed)
def run(seed=319):
 setup(54);start=time.time()
 for tag in ['mb','md']:
  if all(ndest(tag,p,seed).exists() for p in panels):continue
  if tag=='md':data={j:br.personal_plus(j,'minimal') for j in ALL}
  else:X,G=bl.training_data(ALL)
  for pan in panels:
   members=names(pan);proxy=number(pan)
   assert len(members)==9 and proxy not in ALL
   print('inner',tag,pan,'labels',members,flush=True)
   if not ndest(tag,pan,seed).exists():
    if tag=='mb':
     ix=t.cat([t.arange((s-1)*90000,s*90000,device=device) for s in members])
     bl.trainblock(X[ix],G[ix],members,proxy,seed,tag,epochs=8)
    else:
     args=SimpleNamespace(tag=tag,epochs=8,style='explicit',batch=384)
     br.fit(data,members,proxy,seed,args)
   a=t.load(ndest(tag,pan,seed),weights_only=True,map_location='cpu')
   assert a['donors']==members and a['hold']==proxy
  if tag=='mb':del X,G
  else:del data
 print('teachers trained, no held-out scoring',round(time.time()-start,2))
@t.inference_mode()
def simulate(target,donor,obs,patch,seed=319):
 assert donor!=target and fold(target)!=fold(donor)
 pan=pair(target,donor)
 members=names(pan)
 assert donor not in members and target not in members
 X,G=patch
 # Internal training inputs for the donor, consumed only inside the optimizer for target's panel.
 u=bl.predict_block(X,G,ndest('mb',pan,seed),number(pan),members)
 post=br.predict(obs,ndest('md',pan,seed),number(pan),members)
 prob=gpu(u).reshape(25,3600,40).softmax(-1)
 b=picked(prob,G.reshape(25,3600))
 return gpu(post['logit']),gpu(post['win']).sigmoid(),b
if __name__=='__main__':run()
