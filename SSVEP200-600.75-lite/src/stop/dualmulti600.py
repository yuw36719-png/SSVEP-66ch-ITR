"""Additional seeds use exactly the same nested split design and input data."""
from panel600 import *
import dual600 as dual
def execute(s,seeds,epochs=14):
 scopes(s);setup(55);tic=time.time()
 missing=[k for k in seeds if not netpath('dual',tagid(s),k).exists()]
 if missing:
  data=panel(s)
  args=mt.SimpleNamespace(tag='dual',epochs=epochs,batch=384)
  for seed in missing:dual.optimize(data,roster(s),tagid(s),seed,args,'trade')
  del data
 observed=helddata(s)
 for seed in seeds:
  path=netpath('dual',tagid(s),seed);p=predpath('dual',s,seed)
  if not p.exists():
   out=dual.predict(path,s,observed,seed);save(p,donors=roster(s),**out)
 print('dual rule',s,seeds,round(time.time()-tic,2),flush=True)
if __name__=='__main__':
 for j in sys.argv[1:]:execute(int(j),[928,1239,404])
