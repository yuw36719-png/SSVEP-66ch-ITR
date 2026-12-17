from baseline import *
import sys
PATH=Path('locks/model.json')
SEEDS=[1603,1801,1967]
CONFIG=dict(w=.35,scale=.93,gamma=.45,phase=.0,coef=.12,c=-.12)
SOURCES=['PLAN.md','FREEZE.md','env.sh','baseline.py','extract.py','retfield.py','audit01.py','screen01.py','field2.py','lagfield.py','signals4.py','neuro4.py','relation5x.py','head5x.py','spstop6.py','merge7.py','seal.py','probe.py','screen02.py','screen03.py','screen04.py','window_check.py','tables/screen7_stable.csv','tables/screen7_people.csv','locks/source.json']
def seal():
 assert not PATH.exists() and all(not Path(f'cache/spatial{i:02}.npz').exists() for i in groups['history'])
 for k in ['audit01','audit4','screen7','bank4','field2','edges','lag']:assert Path(f'locks/{k}.ok').exists()
 f=pd.read_csv('tables/screen7_stable.csv')
 u=f.query("net>=18 and n>=4 and win>=4 and pass_dev and model!='neurodirect'").sort_values('gain',ascending=False).iloc[0]
 assert u.model=='combo' and all(u[k]==w for k,w in CONFIG.items())
 checked=SOURCES+[f'cache/full{i:02}.npz' for i in range(1,16)]
 for i in groups['dev']:
  checked+=[f'cache/{key}{i:02}.npz' for key in ['neurohier','pairshier','bank','edges']]
  for k in ['neuro','pairs']:
   for seed in SEEDS:checked+=[f'weights/{k}_hier_{i:02}_{seed}.pt']
 code_roots=[C,C.parent/'ns200_rate',C.parent/'ns200_direction',C.parent/'ns200_logic20',C.parent/'ns200_logic20/base',C.parent/'ns200_logic20/base/upstream']
 source={str(z):sha(z) for root in code_roots for z in root.glob('*.py')}
 lock=dict(config=CONFIG,seeds=SEEDS,epochs=14,threshold=.70,head='combo',alternate='lopo14',calibration=17,targets=200,channels=66,dev=list(groups['dev']),history=list(groups['history']),created=datetime.datetime.now().astimezone().isoformat(),files={x:sha(x) for x in checked},source=source)
 with PATH.open('x') as h:json.dump(lock,h,indent=2)
 print('FROZEN',lock['created'],sha(PATH))
def verify():
 d=json.loads(PATH.read_text())
 assert d['config']==CONFIG and d['seeds']==SEEDS and d['threshold']==.70 and d['epochs']==14
 for f,h in {**d['source'],**d['files']}.items():assert sha(f)==h,f
 print('verified',len(d['files']),len(d['source']),sha(PATH),flush=True)
 return d
if __name__=='__main__':
 if 'lock' in sys.argv:seal()
 verify()
