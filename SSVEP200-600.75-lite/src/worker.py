"""One deterministic task per fresh process. Working directory set by run.py."""
from pathlib import Path
import os,sys,json
from portable import BASE,validation,approved
def prepare():
 validation()
 p=BASE
 os.environ.update(NS200_BASE=str(p/'base'),C0=str(p/'core'),EXP0=str(p/'spatial'),OLD17=str(p/'stop'),HOME17=str(p/'final'),SCORES200=str(p/'scores'))
 sys.path[1:1]=[str(p/name) for name in ('final','stop','spatial','core','rate','direction','logic','base')]
def inputs(s):
 import signal_bank as sb,physical,bank,encoding,response,arbank5
 for fn in (sb.extract,physical.create,bank.extract,encoding.process,response.build,arbank5.extract):
  print('running',fn.__module__,s,flush=True);fn(s)
def stage1():
 import circuit
 circuit.fit(['wide'],'dev');circuit.fit(['wide'],'final')
 for s in range(6,16):circuit.predict(s,['wide'])
def stage2():
 import pairnet,option,numpy as np
 pairnet.run('pair_product','dev');pairnet.run('pair_product','test')
 params=json.loads((BASE/'rate/parameters.json').read_text())
 for s in range(1,16):
  h,p,r,k,d,probs,pb,v=option.predict(s,params)
  pairnet.save_npz(pairnet.folder(s)/f'stream{s:02}.npz',h=h.astype('u1'),confidence=p.astype('f'),r=r.astype('f'),pb=pb.astype('f'),post=probs.astype('f'))
def local(s):
 import personal5 as pp,readout5,pace5,quality5,slices5,revised5
 pp.t.backends.cuda.matmul.allow_tf32=False
 raw=pp.gpu(pp.eeg(s))
 for j in [0,1]:pp.compute(raw,s,j)
 if not (pp.C/f'cache/readout{s:02}.npz').exists():readout5.compute(s)
 pace5.summarize(s);quality5.execute(s);slices5.extract_signal(s);revised5.produce(s)
def donor():
 import lopo5 as lp
 lp.t.backends.cuda.matmul.allow_tf32=False
 lp.prep()
 for s in range(1,6):lp.donate5.save_donor(s)
 for s in range(6,16):lp.dictionary(s)
def setup_models():
 import all5,slicenet5
 for part in ['fit','test']:
  all5.run(part);slicenet5.run(part,['inc','resid'])
def spatial(s):
 import extract,history_features
 extract.extract(s);history_features.issue(s)
def person(s):
 import raw600,ica600,hybrid600,private600,block600,addition,calib600,analog600
 raw600.generate(s);ica600.train(s);hybrid600.generate(s)
 private600.prepare(s);block600.make(s);addition.make(s);calib600.generate(s);analog600.run(s)
def value(s):
 import train17 as tr
 for seed,epochs in [(2719,11),(5491,13),(6823,10)]:
  tr.SEED=seed;tr.train(s,epochs)
def test(s):
 import policy17 as final,numpy as np
 params=json.loads((BASE/'settings.json').read_text())
 m,_=final.run(s);h,r=final.decide(m,params)
 out=BASE.parent/'predictions';out.mkdir(exist_ok=True)
 final.save(out/f'S{s:02}.npz',choice=(h+1).astype('uint8'),risk=r,previous=(m['base']+1).astype('uint8'),reference=m['feats']['ref'])
def main(job,s=1):
 prepare()
 import torch as t
 if job=='imports':
  import policy17,extract,locked_fit,history_features,mentor600,dualmulti600,raw600,ica600,hybrid600,private600,block600,pairtrain,branch600,recursion600,calib600,analog600,slicenet5,all5,lopo5
  print('All pipeline modules imported.',flush=True)
 elif job=='base':
  import runpy
  sys.argv=['baseline.py',str(s)]
  runpy.run_path(str(BASE/'base/baseline.py'),run_name='__main__')
 elif job=='raw':
  import study,raw_eeg
  raw_eeg.rebuild(s,study.DATA,Path(os.environ['SCORES200']),'cuda')
 elif job=='template':
  import lopo5
  lopo5.compute(s)
 elif job in ['duel','ctx']:
  import lopo5
  lopo5.fitheads(job,range(1,16))
 elif job=='ext':
  import locked_fit
  locked_fit.fit(s,True);locked_fit.predict(s,True)
 elif job=='teacher':
  import mentor600
  mentor600.run()
 elif job=='dual':
  import dualmulti600
  dualmulti600.execute(s,[928,1239,404])
 elif job=='sensor':
  import sense17
  sense17.personal(s)
 elif job in ('stage1','stage2','donor','setup_models'):globals()[job]()
 elif job in ('local','inputs','spatial','person','value','test'):globals()[job](s)
 else:
  import runpy
  args={'cross':'block600 cross --seed 640 395 176 --epochs 9','race':'pairtrain race --kind tune --style hier --epochs 12 --seed 443 1729 937','branch':'branch600 branch --kind minimal --style explicit --seed 1297 657 168 --epochs 12','rec':'recursion600 rec --epochs 14 --seed 928 1239 404'}[job].split()
  sys.argv=args+['--hold']+list(map(str,range(1,16)))
  runpy.run_module(args[0],run_name='__main__')
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
