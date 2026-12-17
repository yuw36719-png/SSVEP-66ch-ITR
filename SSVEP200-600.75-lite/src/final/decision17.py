from push17 import *
def prior_stage(a,c,b,signal):
 z=b['z'];v=z['v']+signal
 p=softmax(np.log(z['p'].clip(1e-30))+.8*signal,axis=-1)
 return dict(v=v,p=p,b=z['b'],d=v.argmax(-1),g=z['g'])
def evaluate_wait(z,pred):
 results={}
 for label,i,price in [('ordinary',1,.0174),('cheap',0,.0115),('expensive',2,.026)]:
  w=P.expected(z,(pred['adj'],pred['win'][...,i],pred['duration'][...,i]),.80,price)
  results[label]=np.tanh(.5*w['ratio'])
  if i==1:results.update(gain=w['gain'],loss=w['loss'],cost=w['cost'],p=w['p'])
 w=P.expected(z,(pred['adj'],pred['win'].mean(-1),pred['duration'].mean(-1)),.80)
 results['learned']=np.tanh(.5*w['ratio'])
 results['bias']=w['ratio']
 return results
