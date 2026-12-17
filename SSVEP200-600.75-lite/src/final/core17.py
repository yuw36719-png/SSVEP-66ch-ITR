from foundation import *
import policy600 as P
HERE=Path(__file__).resolve().parent
OLD=Path(os.environ['OLD17'])
os.chdir(OLD)
prev=read('choice.json')
opt=prev['coefficients']
def check(s):
 scopes(s)
def work(s):
 check(s)
 a,c=P.acquire(s);b=P.forward(a,c,A//200)
 label,k,score=P.stop(b,prev['cut'],**opt)
 return a,c,b,label,k,score
def path(s,key='ref'):return HERE/f'signals/{key}{s:02}.npz'
def get(s,key='ref'):
 check(s);return load(path(s,key))
