"""Prespecified secondary training on all 14 other participants, following the main historical comparison.
Only expand the two template projections and/or four neural direction networks. All policy settings remain locked.
"""
from score5 import *
import donate5,retina5,layout5,context5,duel5,gc
from types import FunctionType
EX=C/'expanded'
def newpath(s):return EX/f'donor{s:02}.npz'
def templatepath(s):return EX/f'template{s:02}.npy'
def prep():
    guard5(6)
    EX.mkdir(exist_ok=True)
    for d in ['weights','temp']:(EX/d).mkdir(exist_ok=True)
@t.inference_mode()
def dictionary(s):
    if s<=5:return donate5.donorpath(s)
    file=newpath(s)
    if not file.exists():
        guard5(s)
        t.backends.cuda.matmul.allow_tf32=False
        opt=ARSET[0]
        model=donate5.all18(gpu(eeg(s)),opt)
        U,c,d,alt,rr,extra,base=train_components(model,opt)
        save_npz(file,raw=rr[0].cpu().numpy(),center=base[0].cpu().numpy(),smooth=d[0].cpu().numpy())
    return file
def others14(s,kind,rank):
    bank=[]
    for i in range(1,16):
        if i==s:continue
        with np.load(dictionary(i)) as f:
            z=gpu(f[kind]);z=z[:,None] if z.ndim==3 else z
            bank.append(z[:,:,-rank:])
    assert len(bank)==14
    return t.cat(bank,2).transpose(2,3).contiguous()
def bind(fn,**kw):
    # Preserve the source functions byte-for-byte without modifying module globals.
    v=FunctionType(fn.__code__,{**fn.__globals__,**kw},name=fn.__name__,argdefs=fn.__defaults__,closure=fn.__closure__)
    return v
def reader(s,fit,expanded):
    model,U,ct,d,alt,rr,extra,base,V,m=fit
    a=layout5.aligned
    scale=1.
    if expanded:
        a=bind(a,others=others14)
        scale=(14./(4 if s<=5 else 5))**.9
    x=(V[:,None]@model['m']).reshape(len(V),40,5,V.size(1),-1)
    raw=x-x.mean(2,keepdim=True)
    tr=[];H=regressor(160,model['dt'],'many')
    for j,(label,cfg) in enumerate(retina5.CUSTOM[:3]):
        X=a(s,model['dt'],*cfg[:-1])
        if j==0:
            aux=retina5.ridge_map(X,raw,1.45*scale)
        temp=retina5.ridge_map(X,t.cat([rr,rr-d],2),cfg[-1]*scale)
        v=temp[:,:,:5]
        tr.append(v-regression(H,v,.007))
    return dict(auxiliary=.5*tr[0]+.25*tr[1]+.25*tr[2]),dict(aux=aux)
@t.inference_mode()
def compute(s,expanded=True):
    guard5(s)
    if expanded and templatepath(s).exists():return
    tic=time.time()
    t.backends.cuda.matmul.allow_tf32=False
    raw=gpu(eeg(s));p=t.as_tensor(old_data(s,['patch'])[0].reshape(25,18,200).astype('int64'),device='cuda')
    layers=[]
    for j in range(2):
        folds=[]
        for blocks in [list(range(9)),list(range(9,18))]:
            fit=retina5.space.subspace_fit(raw,blocks,ARSET[j])
            bank=reader(s,fit,expanded)
            out=[]
            for i,ms in enumerate(MS):
                z=retina5.read_transfer(fit,bank,raw,int(ms),p[i,blocks])
                out.append(t.stack([z['auxiliary'],z['aux24']],-1))
            folds.append(t.stack(out))
            del bank,fit
        layers.append(t.cat(folds,1).flatten(1,2))
    y=t.stack(layers).cpu().numpy()
    assert np.isfinite(y).all()
    if expanded:write_np(templatepath(s),y)
    else:
        keys=json.loads((C/'assets/transfer_features.json').read_text())
        z=np.load(retina5.link_path(s))[...,[keys.index('auxiliary'),keys.index('aux24')]]
        print('dictionary parity',s,np.abs(y-z).max(),flush=True)
        np.testing.assert_allclose(y,z,atol=1.e-5,rtol=.0001)
    print('dictionary',s,expanded,round(time.time()-tic,1),round(t.cuda.max_memory_allocated()/1.e9,2),flush=True)
def code(tag,s,seed):return EX/f'weights/{tag}_{s:02}_{seed}.pt'
def temp(tag,s):return EX/f'temp/{tag}_{s:02}.npy'
def fitheads(family,ids):
    assert family in ['ctx','duel']
    ctx=family=='ctx';fn=context5 if ctx else duel5
    t.backends.cuda.matmul.allow_tf32=True
    tic=time.time()
    data=fn.data if ctx else fn.loaded
    # Matrices used here contain no template from another subject and no externally fitted neural outputs.
    bank={i:data(i) for i in range(1,16)}
    tags=['ctx_all','ctx_short'] if ctx else ['duel','full']
    print('loaded',family,round(time.time()-tic,1),round(t.cuda.max_memory_allocated()/1.e9,2),flush=True)
    for s in ids:
        donors=[i for i in range(1,16) if i!=s]
        sub={i:bank[i] for i in donors}
        for tag in tags:
            mode=tag[4:] if ctx else tag
            outputs=[]
            for seed in ([435,806] if ctx else [263,433]):
                fnm=code(tag,s,seed)
                if not fnm.exists():
                    pack=fn.fit(sub,donors,mode,seed,epochs=15)
                    t.save(pack,fnm.with_suffix('.part'));fnm.with_suffix('.part').replace(fnm)
                pack=t.load(fnm,map_location='cuda',weights_only=True)
                assert pack['donors']==donors and s not in donors and pack['mode']==mode and pack['seed']==seed
                outputs.append(fn.infer(pack,bank[s]))
                print('train',tag,s,seed,round(pack['loss'][-1],5),round(time.time()-tic,1),
                    round(t.cuda.max_memory_allocated()/1.e9,2),flush=True)
                del pack
            write_np(temp(tag,s),np.stack(outputs))
def score14(s):
    row=wholedata(s);cf=BASE;key=cf.cfg.cfg.head
    y=np.load(templatepath(s))
    q=.66*y[0]+.34*y[1]
    ext=q[...,0]+.27*q[...,1]
    head=np.mean([np.load(temp(tag,s)).mean(0) for tag in key.split('+')],0)
    arms=['main','templates14','heads14','both14']
    models=[];pred=[];ms=[];conf=[];fixed=[];yn=[]
    with np.load(detail(s)) as f:primary=f['at']
    for tag in arms:
        use=dict(row,last={})
        if tag in ['templates14','both14']:use['trans']={cf.cfg.template:ext}
        if tag in ['heads14','both14']:use['heads']={key:head}
        h,pc,r,at,*_=full_posterior(use,cf)
        models.append(tag);pred.append(h[at,A]);ms.append(MS[at]);conf.append(pc[at,A])
        fixed.append((h==Y).sum(1));yn.append(h[primary,A])
        if tag=='main':
            with np.load(package(s)) as f:
                assert np.array_equal(pred[0],f['pred'][0]) and np.array_equal(ms[0],f['ms'][0])
    save_atomic(EX/f'expanded{s:02}.npz',models=np.array(models),pred=np.array(pred,'u1'),ms=np.array(ms,'u2'),
                confidence=np.array(conf,'f'),fixed_hits=np.array(fixed,'u2'),on_main=np.array(yn,'u1'))
def run(stage,ids):
    prep()
    if stage=='parity':
        for s in ids:compute(s,False)
        return
    assert all(package(s).exists() for s in range(1,16)), 'primary must be complete first'
    if stage=='dictionary':
        for s in ids:dictionary(s)
    elif stage=='templates':
        for s in ids:compute(s)
    elif stage in ['ctx','duel']:fitheads(stage,ids)
    elif stage=='score':
        for s in ids:score14(s)
    else:raise KeyError(stage)
if __name__=='__main__':run(sys.argv[1],list(map(int,sys.argv[2:])) or range(1,16))

