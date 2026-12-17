from seal import verify
import signals4 as sig,retfield as field,lagfield as lag,relation5x as rx
from baseline import *
import time
def issue(s):
 start=time.time()
 field.compute(s,allow=True)
 lag.compute(s,allow=True)
 sig.make(s,allow=True)
 rx.compute5(s,allow=True)
 files=[sig.netpath(s),rx.pairpath(s),lag.p3(s),field.path(s)]
 mark=Path(f'locks/subject{s:02}.json')
 if not mark.exists():
  with mark.open('x') as f:json.dump({str(k):sha(k) for k in files},f)
 print('features checked',s,'sec',round(time.time()-start,2),flush=True)
if __name__=='__main__':
 verify()
 for s in groups['history']:issue(s)
 print('all ten ready; no outcome scoring here')
