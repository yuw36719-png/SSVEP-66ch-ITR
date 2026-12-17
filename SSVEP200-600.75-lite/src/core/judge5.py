"""Evaluate out-of-donor predictions and causal policies; no held-out subject grid search."""
from duel5 import *
DEFAULT=dict(quality='dp_0.011',duration=.5,rate='standard',weight=.50,severity='axis')
def assemble(s):
    b,o,v,c,dist=extract_info(s)
    o['ar']=calibrated(o,v,c,5)
    o['lean']=calibrated(o,v,c,8)
    o['qrel']=c[:,:,:,0].mean(0).clip(.55)
    o['geom']=dist
    at=first(o['r'],.25)
    return b,o,(o['h'][at,A],at)
def getpred(s,mode):
    return np.mean([np.load(output(s,k)).mean(0) for k in mode.split('+')],axis=0)
def pool(o,x,w=.12,stat=.10,raw=.08,temp=1.,boost=0.,cb=0.,geo=0.):
    # Log opinion pooling and a separate, lightly shrunk label head.
    z=x[:,:,:5];g=x[:,:,5]
    pb=(1-w)*g+w*o['pb']
    rawlik=(1-w)*z+w*o['raw']
    p=softmax(((1-boost)*rawlik+boost*o['ar']*.52)/temp,axis=2)
    v=(1.-stat-raw)*rawlik+stat*o['z']+raw*.52*o['ar']
    v[:,:,4]+=cb
    return v.argmax(2),p,pb,v
def scorefunc(b,o,d,p,pb,v,cfg=DEFAULT,geo=0.):
    info=b if geo==0. else dict(b,dist=(1.-geo)*b['dist']+geo*o['geom'])
    value=option.value(info,d,p,pb,cfg)
    return option.rule(info,d,p,pb,value,cfg)
def quick(s,modes,name):
    b,o,base=assemble(s)
    rows=[]
    for mode in modes:
        x=getpred(s,mode)
        for w in [0.,.23]:
            for z,boost in [(0.,0.),(.22,0.),(.34,.30)]:
                d,p,pb,v=pool(o,x,w,.04,z,boost=boost)
                h=o['p']*5+d
                for geo in [0.,.75]:
                    r=scorefunc(b,o,d,p,pb,v,geo=geo)
                    rows+=ratecurves(s,h,r,base,dict(method=mode,weight=w,ar=z,boost=boost,geo=geo),
                        np.arange(-.50,1.05,.05).round(4))
    pd.DataFrame(rows).to_csv(C/f'dev/{name}{s}.csv',index=False)
    print('judge',s,flush=True)
if __name__=='__main__':
    tag=sys.argv[1]
    for s in range(1,6):quick(s,sys.argv[2:],tag)
    summary(tag,['method','weight','ar','boost','geo','q'])
