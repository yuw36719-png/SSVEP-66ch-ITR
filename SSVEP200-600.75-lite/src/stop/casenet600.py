"""Learn a six-case advance rule informed by nearby labeled calibration prefixes from the 17 allowed sessions."""
import recursion600 as rt,analog600 as kn
from train600 import *
def support(s):
 out=[]
 with np.load(kn.kernelpath(s)) as f:
  for tag in ['mid','site']:
   u=kn.split(gpu(f[tag]))
   freq=u['mass']
   present=u['observed'];claimed=u['model']
   before=t.asinh((present-claimed)/.055)
   ratio=t.log((freq+.04*u['n']+2.)/(claimed*u['n']+.04*u['n']+2.))
   local=[before,ratio,claimed,present,u['good'],t.log1p(freq)/3.,t.log1p(u['n'])/3.]
   for j in [0,1,2,4,5]:
    po=u['chance'][...,j]
    local+=[po,u['recovery'][...,j],po-u['good']]
    if j>2:
     dt=u['length'][...,j]
     local+=[t.asinh(dt),t.asinh(u['joint'][...,j]-po*dt)]
   out.extend(local)
 return t.stack(t.broadcast_tensors(*out),-1).transpose(0,1).contiguous()
def add(x,sup):
 x0,u,p,j=x
 return t.cat((x0,sup),-1),u,p,j
def run(args):
 import interpret600 as intr
 setup(154);tic=time.time()
 for s in args.hold:scopes(s)
 info={s:support(s) for s in ALL}
 data={s:add(rt.private(s),info[s]) for s in ALL}
 assert all(all(t.isfinite(y).all() for y in v) for v in data.values())
 print('loaded',args.tag,[x.shape for x in data[1]],round(time.time()-tic,2),t.cuda.memory_allocated()/1e9,flush=True)
 for s in args.hold:
  a,c=intr.acquire(s);z=intr.evidence(a,c,A//200,boost=.10)
  particular=add(rt.held(s,z),info[s])
  others=ids(s,ALL)
  for seed in args.seed:
   if predpath(args.tag,s,seed).exists():continue
   rt.fit(data,others,s,seed,args)
   out=rt.predict(particular,s,others,netpath(args.tag,s,seed))
   save(predpath(args.tag,s,seed),donors=np.array(others),**out)
   print('done',s,seed,flush=True)
if __name__=='__main__':run(parser().parse_args())
