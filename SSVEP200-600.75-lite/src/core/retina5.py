"""Full-context transfer and stimulus geometry controls. The electrode row order is used without scalp priors."""
from layout5 import *
import space5 as space
CUSTOM=[('four',['full',6,'four',4,.66,.94]),('diag',['full',4,'diag',6,.82,1.4]),
    ('gaze',['direction',4,'diag',6,.82,1.4]),('none',['full',6,'none',4,.66,.94]),
    ('random',['full',6,'random',4,.66,.94]),('vertical',['full',6,'vertical',4,.66,.94]),
    ('horizontal',['full',6,'horizontal',4,.66,.94]),('nolag',['full',6,'four',0,.66,.94])]
def link_path(s):return C/f'cache/neighbors{s:02}.npy'
def prepare(s,fit,short=False):
    model,U,ct,d,alt,rr,extra,base,V,m=fit
    off=model['dt']
    params={}
    for name,cfg in CUSTOM[:3] if short else CUSTOM:
        delta=dict(estimate(s,fit,cfg))
        params[name]=delta['comp']
        if name=='four':
            params['project']=delta['proj'];params['partial']=delta['align']
    params['gap']=params['four']-params['none'] if 'none' in params else params['four']
    params['auxiliary']=.50*params['four']+.25*params['diag']+.25*params['gaze']
    more={}
    if not short:
        x=(V[:,None]@model['m']).reshape(len(V),40,5,V.size(1),-1)
        raw=x-x.mean(2,keepdims=True)
        X=aligned(s,off,'full',6,'four',4,.66)
        v=ridge_map(X,raw,1.45)
        H=regressor(160,off,'many')
        sm=regression(H,v,.007)
        more['weak']=v-sm
        more['aux']=v
        more['physical']=regression(H,raw,.042)
    return params,more
def read_transfer(fit,data,raw,ms,g):
    model,U,ct,d,alt,rr,extra,base,V,m=fit
    q=capture(model,raw,35+ms//4)
    a=U[:,None]@q
    k=q.size(-1)
    ix=t.arange(len(a),device=raw.device)[:,None]
    obs=a[:,:,None]-(ct[:,:,None,...,:k]+d[...,:k])[ix,g]
    origin=a-ct[...,:k][ix,g]
    return eval_transfer(obs,origin,V[:,None]@q-m[...,:k][ix,g],ix,g,*data)
def eval_transfer(obs,origin,unused,ix,g,params,more):
    k=obs.size(-1)
    def proj(x,v):return ctr((x*v).sum((-1,-2)))
    z={name:proj(val[...,:k][ix,g],obs) for name,val in params.items()}
    temp=params['auxiliary'][...,:k][ix,g]
    z['norm']=ctr(power(temp))
    z['bias']=proj(temp,origin[:,:,None]-obs)
    z['center']=ctr(proj(temp,origin[:,:,None])-.5*power(temp))
    total=power(obs)/(k*obs.size(-2))
    z['marginal']=ctr((temp*obs).sum((-1,-2))/(total+.35)*1.35)
    for name,delta in more.items():
        for r in [6,24,66]:
            v=delta[...,-r:,:k][ix,g]
            z[name+str(r)]=ctr((v*unused[:,:,None,-r:]).sum((-1,-2))-.5*power(v))
    return z
@t.inference_mode()
def extract_transfer(s):
    guard5(s)
    if link_path(s).exists():return
    start=time.time()
    t.backends.cuda.matmul.allow_tf32=False
    raw=gpu(eeg(s))
    p=t.as_tensor(old_data(s,['patch'])[0].reshape(25,18,200).astype('int64'),device='cuda')
    total=[]
    for j in [0,1]:
        res=[]
        for blocks in [list(range(9)),list(range(9,18))]:
            fit=space.subspace_fit(raw,blocks,ARSET[j])
            data=prepare(s,fit)
            vec=[]
            for i,ms in enumerate(MS):
                z=read_transfer(fit,data,raw,int(ms),p[i,blocks])
                vec.append(t.stack(list(z.values()),-1))
            res.append(t.stack(vec))
            del fit,data
        total.append(t.cat(res,1).flatten(1,2))
        print('transfer',s,j,round(time.time()-start,2),round(t.cuda.max_memory_allocated()*1e-9,2),flush=True)
    out=t.stack(total)
    target=C/'assets';target.mkdir(exist_ok=True)
    keys=target/'transfer_features.json'
    if keys.exists():assert json.loads(keys.read_text())==list(z)
    else:keys.write_text(json.dumps(list(z)))
    assert t.isfinite(out).all()
    write_np(link_path(s),out.cpu().numpy())
if __name__=='__main__':
    for s in map(int,sys.argv[1:]):extract_transfer(s)
