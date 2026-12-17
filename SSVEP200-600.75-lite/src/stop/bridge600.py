from foundation import *
import interpret600 as intr
from facts600 import role,risk
def add_signal(a,c,idx,ref,delta,label_w=1.,prob_w=1.):
 # No new signal modifies the original guard. Only current claims/survival develop.
 x=intr.live(dict(dist=c['dist']),a)
 x['pb']=ref['b']
 v=ref['v']+label_w*delta
 p=softmax(np.log(ref['p'].clip(1.e-30))+prob_w*delta,-1)
 h=choose(x,v)
 r,m=risk(x,v,p,owner=idx);d=m['d']
 lead=take(a['race'],d)-np.where(d[...,None]!=D,a['race'],-1.e8).max(-1)
 release=ref['waived']*(1.-ref['trust']*(lead<1.2))
 personal=c['speed1'][np.arange(len(v))[:,None],idx,a['g'],d].clip(.05,4.)
 speed=(.6*personal+.4*np.sqrt(.5*m['speed']))**2
 adaptive,pairs=intr.mixrule(x,v,p,d,speed,m)
 return dict(ref,r=r-.70,h=h,v=v,p=p,d=d,cal=.81*(adaptive-m['dp']),speed=speed,per=pairs,prior_pairs=m['per'],
     release=release,lead=lead,expert=m['expert'],dp=m['dp'],delta=m['delta'])
