"""Direction contrast in the span of actual evoked waveforms of neighbouring flickers.
Soft hypotheses on the 8x5 stimulus grid. No assumptions on sensor order or scalp coordinates.
"""
from dictionary5 import *
def move(X,dx,dy,scrambled=False):
    g=np.arange(40);y=g//8;x=g%8
    ok=(x+dx>=0)&(x+dx<8)&(y+dy>=0)&(y+dy<5)
    k=(g+dx+8*dy).clip(0,39)
    if scrambled:k=np.random.default_rng(4718).permutation(40)[k]
    return t.where(t.as_tensor(ok,device=X.device)[:,None,None],X[k],0.)
def aligned(s,off,kind,rank,position,lag,scale=.6):
    # Fit donors directly on their own labelled responses. H contains no target-subject query waveforms.
    x=others(s,'center',rank)[:,0]
    y=others(s,'smooth',rank)
    words=y.permute(0,2,1,3).flatten(-2)
    if kind=='direct':words=others(s,'raw',rank).permute(0,2,1,3).flatten(-2)
    x=.8*(x-x.mean(0,keepdims=True))
    weights=[(x,1.)]
    if kind not in ['base','remote']:weights.append((words,1.))
    if kind=='remote':weights=[]
    dxdy=[(1,0),(-1,0),(0,1),(0,-1)]
    if position=='none':dxdy=[]
    elif position=='diag':dxdy+=[(1,1),(-1,1),(1,-1),(-1,-1)]
    elif position=='distance':dxdy+=[(2,0),(-2,0),(0,2),(0,-2)]
    elif position=='horizontal':dxdy=dxdy[:2]
    elif position=='vertical':dxdy=dxdy[2:]
    for a,b in dxdy:
        u=scale*(.54 if abs(a)+abs(b)>1 else 1.)
        weights.append((move(x,a,b,position=='random'),u))
        if kind=='direction':
            az=[j for j,(u0,v0) in enumerate([(1,0),(0,1),(-1,0),(0,-1)]) if a*u0+b*v0>0]
            v=y[:,az].mean(1)
            weights.append((move(v,a,b),u))
        if kind=='interaction':weights.append((move(words,a,b),u*.59))
    X=t.cat([z*w for z,w in weights],-1)
    i=off-22
    X=X[:,i:] if i>=0 else t.nn.functional.pad(X,(0,0,-i,0))
    return delayed((X-X.mean(0,keepdims=True))[None],range(-lag,lag+1,2))
def estimate(s,fit,args):
    model,U,ct,d,alt,rr,extra,base=fit[:8]
    kind,rank,position,lag,scale,lam=args
    X=aligned(s,model['dt'],kind,rank,position,lag,scale)
    Y=ridge_map(X,t.cat([rr,rr-d],2),lam)
    v,w=Y.chunk(2,2)
    H=regressor(160,model['dt'],'many')
    sm=regression(H,v,.007)
    return [('comp',v-sm),('align',v-d),('proj',w)]
def candidates():
    ref=['full',4,'four',4,.66,.94]
    yield ref
    for i,l in enumerate([['direct','base','remote','direction','interaction'],[2,6,9],['none','horizontal','vertical','diag','distance','random'],
                  [0,2,6,8,10,16],[.28,1.,1.6],[.13,.4,1.85,3.25]]):
        for v in l:
            z=ref.copy();z[i]=v
            yield z
    for name in ['base','full','direction']:
        for pos,k in [('diag',6),('four',8)]:
            yield [name,4,pos,k,.82,1.4]
def probe_layout(s,x,old,p):
    rows=[];blocks=[0,2,5,7,10,13,16,17]
    fit=subspace_fit_aux(x,blocks,0)
    model,U,ct,d,alt,rr,extra,base=fit[:8]
    times=[40,60,80,100,140,180,220,260,320,420];inputs=[]
    for ms in times:
        q=U[:,None]@capture(model,x,35+ms//4)
        k=q.size(-1);ix=t.arange(len(blocks),device=x.device)[:,None];g=p[ms//20-1,blocks]
        obs=q[:,:,None]-(ct[:,:,None,...,:k]+d[...,:k])[ix,g]
        inputs.append([ms,k,ix,g,obs])
    bank={};opt=list(candidates())
    for i,args in enumerate(opt):
        out=estimate(s,fit,args)
        for tag,delta in out:bank[tag+'_'+'_'.join(map(str,args))]=delta
        if len(bank)<30 and i+1<len(opt):continue
        for ms,k,ix,g,obs in inputs:
            z={name:ctr((tpl[...,:k][ix,g]*obs).sum((-1,-2))) for name,tpl in bank.items()}
            compare(rows,s,ms,blocks,old,z,0,(.08,.14,.21,.29,.38))
        bank={}
    return rows
if __name__=='__main__':run(probe_layout,'layout')
