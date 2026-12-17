"""Personalized pair difficulty and progression estimators, entirely from double-withheld calibration records."""
from judge5 import *
import personal5 as pers
from scipy.ndimage import gaussian_filter1d
def inside(s):
    def read(k):
        with np.load(C/f'cache/personal{s:02}_{k}.npz') as f:
            h=f['hold']
            ind=np.zeros((18,18),int)
            for j,(a,b) in enumerate(h):ind[a,b]=2*j+1;ind[b,a]=2*j
            valid=np.stack([np.delete(np.arange(18),i) for i in range(18)])
            ids=ind[np.arange(18)[:,None],valid]
            assert np.array_equal(h[ids//2,ids%2],valid) and np.array_equal(h[ids//2,1-ids%2],np.broadcast_to(np.arange(18)[:,None],ids.shape))
            d=f['d']
            z=.36*d[...,0].astype('f')+.24*d[...,1].astype('f')+.24*d[...,4].astype('f')+.16*d[...,3].astype('f')
            return z.reshape(306,25,200,5)[ids]
    x=.62*read(0)+.38*read(1)
    return x.transpose(0,1,3,2,4).copy()
def path_pace(s):return C/f'cache/pace{s:02}.npz'
def summarize(s):
    guard5(s)
    if path_pace(s).exists():return
    t0=time.time()
    x=inside(s)
    z=x.reshape(18,17,40,5,25,5).transpose(4,0,1,2,3,5)
    delta=z.diagonal(axis1=-2,axis2=-1)[...,None]-z
    mu=delta.mean(2)
    v=delta.var(2,ddof=1)
    # Reciprocal margins and paired error rates are invariant to additive offsets.
    M=mu+mu.swapaxes(-2,-1)
    V=.5*(v+v.swapaxes(-2,-1))
    gap=(delta<0).mean(2)
    # Direction-specific calibration ignores the known flicker label except to form its conditional scores.
    s0=(275./(MS+125.))**.36
    y=x*s0[None,None,None,:,None]*.52
    yhat=y.argmax(-1)
    hit=yhat==D[None,None,:,None]
    p=softmax(y,axis=4).max(4)
    e=1.-p
    # Estimated plateau, accuracy, and reversals conditional on each true target, per calibration prefix.
    ls=np.arange(25)
    future=hit[...,np.minimum(ls+4,24)]
    waits=(~hit&future).mean(1);fail=(hit&~future).mean(1)
    mean=hit.mean(1);error=e.mean(1)
    def unroll(v):return v.reshape(18,40,5,25).transpose(3,0,1,2)
    bias=.5*(mu-mu.swapaxes(-2,-1))
    save_npz(path_pace(s),M=M,V=V,bias=bias,gap=gap.astype('f'),hit=unroll(mean),expected=unroll(error),
             rescue=unroll(waits),lost=unroll(fail))
    print('pace',s,round(time.time()-t0,2),flush=True)
def cls(a):return a.swapaxes(-1,-2)
def levels(a):
    return a.mean((2,3,4),keepdims=True)/.8
def progression(o,stats,method):
    # The whole 25-stage trajectory is computed on the 17 calibration blocks of that fold.
    raw=o['geom']
    if method=='real':return raw
    dm,dv=stats['M'],stats['V']
    center=levels(dm)/levels(raw).clip(.01)
    ry=(.64*center*raw+.36*dm).clip(.0)
    rel=dv/(.66*dm+.34*center*raw).clip(.5)
    variance=.26*rel+.40*levels(rel)+.34*rel.mean(2,keepdims=True)
    spread=ry/variance.clip(.45)
    qual=dm/center.clip(.2)
    if method=='emp':return gaussian_filter1d(qual.clip(.0),1.,axis=0)
    if method=='fisher':return gaussian_filter1d(spread,.8,axis=0)
    if method=='relative':return gaussian_filter1d(spread*(levels(raw)/levels(spread).clip(.05)),.8,axis=0)
    if method=='person':return raw*(levels(spread)/levels(raw).clip(.1))
    if method=='raw':return dm.clip(0.)
    if method=='dir':return .34*raw+.66*(qual.mean(2,keepdims=True)+raw-levels(raw))
    if method=='old':return None
    raise KeyError
def pooldata(s,prior=.50):
    b,o,base=assemble(s)
    x=getpred(s,'duel+full')
    d,p,pb,v=pool(o,x,.23,.04,.34,boost=.30)
    with np.load(C/f'cache/readout{s:02}.npz') as a:dv=.45*a['net']+.55*a['rich']
    z=softmax(np.log(p.clip(1.e-9))+prior*dv,axis=-1)
    return b,o,base,d,z,pb,v
def per_rule(b,o,p,pb,d,st):
    ix=np.arange(25)[:,None];block=np.arange(3600)//200;g=o['p']
    rival=((d[...,None]!=np.arange(5))*p).argmax(-1)
    h=st['hit'];e=st['expected']
    miss=1-h;diff=miss-e
    # Candidate and runner-up have independent prior estimates of persistent confusion.
    def select(a,k=d):
        a=np.broadcast_to(a,h.shape)
        return a[ix,block,g,k]
    def smooth(y):
        return gaussian_filter1d(y,2.1,axis=0)
    def relative(a):
        return (a-a.mean((2,3),keepdims=True))
    def global_(a):return a.mean((2,3),keepdims=True)
    def position(a):return a.mean(2,keepdims=True)
    def pair_(a):
        v=smooth(a)
        return v[ix,block,g,d,rival]
    def m(a):return a.mean(0,keepdims=True)
    def joint(q):return .48*select(q)+.52*select(q,rival)
    cal=m(diff);late=m(miss[16:]);held=miss[[-1]]
    return dict(individual=select(global_(cal))/.04,
          index=select(smooth(global_(diff)))/.04,
          dirbias=select(position(relative(cal)))/.04,
          rivalbias=select(position(relative(cal)),rival)/.04,
          calib=joint(relative(cal))/.075,
          base=joint(relative(smooth(diff)))/.09,
          focal=select(relative(smooth(diff)))/.09,
          miss=joint(relative(smooth(miss)))/.14,
          irreducible=joint(relative(late))/.09,
          tough=joint(relative(held))/.10,
          chance=joint(relative(smooth(st['rescue'])))/.07,
          turnover=joint(relative(smooth(st['lost'])))/.035,
          drive=joint(relative(smooth(st['rescue']-st['lost'])))/.085,
          hard=pair_(st['gap'])/.10,
          gap=pair_(st['gap']-cls(st['gap']))/.13,
          bias=pair_(st['bias'])/(np.sqrt(pair_(st['V']))+.2))
def trial(s):
    b,o,base,d,p,pb,v=pooldata(s)
    h=o['p']*5+d
    with np.load(path_pace(s)) as file:st=dict(file)
    rows=[]
    for kind in ['old','real','raw','dir','emp','fisher','relative','person']:
        A=progression(o,st,kind)
        for weight in ([0.] if kind=='old' else [.47,1.]):
            info=b if not weight else dict(b,dist=(1.-weight)*b['dist']+weight*A)
            for share in [.50,.81]:
                cf={**DEFAULT,'weight':share}
                value=option.value(info,d,p,pb,cf)
                r=option.rule(info,d,p,pb,value,cf)
                if kind=='old' and share==.5:ref=r
                rows+=ratecurves(s,h,r,base,dict(method=kind,weight=weight,share=share),np.arange(.12,1.181,.03).round(3))
    for key,delta in per_rule(b,o,p,pb,d,st).items():
        for w in [-.32,-.16,.16,.32]:
            rows+=ratecurves(s,h,ref+w*delta.clip(-2.4,2.4),base,dict(method=key,weight=w,share=.5),np.arange(.10,.98,.04).round(4))
    pd.DataFrame(rows).to_csv(C/f'dev/pace{s}.csv',index=False)
if __name__=='__main__':
    for s in map(int,sys.argv[1:]):
        summarize(s)
        if s<=5:trial(s)
    if len(list((C/'dev').glob('pace?.csv')))==5:summary('pace',['method','weight','share','q'])
