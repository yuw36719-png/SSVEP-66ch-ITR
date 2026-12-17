"""Re-evaluate the current 5-direction race & the cost of a new look after the spatial correction."""
from core17 import *
def sensor_bank(s):
 check(s)
 with np.load(P.I.pv(s)) as f:cov=f['r8_t40_l13']
 a=get(s,'sensor')
 return a,cov
def inputs(a):
 local=.12*a['sharp_mean']+.075*a['sharp_harm']+.06*a['near_vel']+.04*a['near_harm']
 state=.2*a['drift_roll12']+.085*a['near_roll6']
 phase=.055*a['phase_24']+.11*a['linear_7']
 harmonic=.031*a['harm_dir_5_16']+.045*a['harm_common_5_16']
 return local,state,phase,harmonic
def delta(bank,b):
 a,cov=bank
 local,state,phase,harmonic=inputs(a)
 extra=.165*cov-.16*b['active'][...,None]*b['raw_taper']
 return dict(wave=phase+harmonic,near=local+state,hybrid=phase+harmonic+local+state,total=phase+harmonic+local+state+extra)
def push(a,c,b,owner,x,prior=.8):
 # Frozen reference path and switch state are retained. A new posterior changes the direction, challenger and risk.
 z=P.add_signal(a,c,owner,b['z'],x,1.,prior)
 full=P.I.challenge(a,z,j=4)
 mid=P.I.challenge(a,z,j=2)
 u=P.I.policy(z,full)
 data=tuple(a['rec_'+k] for k in ['adj','win','cost'])
 op=P.expected(z,data,.80)
 panel=P.expected(z,tuple(a['panel_'+k] for k in ['adj','win','cost']),.80)
 r=np.tanh(.50*op['ratio']);p=np.tanh(.5*panel['ratio'])
 ready=z['reached'];d=z['d']
 reserve=take(P.probability(mid)-P.probability(full),d)
 post=ready*np.tanh((reserve-.003)/.020)
 dyn=(u-b['u'])+.10*(post-b['post'])
 net=(r*ready-b['advice'])+.12*((p-r)-b['extra'])
 return dict(h=z['h'],dyn=dyn,net=net,full=r,posterior=z['p'],old=b['u'],leader=d,sd=op['ratio'])
