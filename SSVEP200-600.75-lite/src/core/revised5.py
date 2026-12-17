"""Disjoint transfer dictionaries plus query-local evidence for the current 66-channel noise state."""
from dictionary5 import *
import space5 as space
CHANGES=['shared','noise','proj','near','own','shuffled','self','selfproj','paired','slope','profile',
         'full66','local66','low11','lagged','segments','mid','shared_overlap','self_overlap','amplitude']
def file_changes(s):return C/f'cache/revised{s:02}.npy'
def additions(s,fit):
    model,U,ct,d,alt,rr,extra,base=fit[:8]
    joint=tpl(s,fit,'full',8,[-4,-2,0,2,4],.96)
    alt1=tpl(s,fit,'near',4,[-4,-2,0,2,4],.86)
    own=tpl(s,fit,'own',5,[-4,-2,0,2,4],.68)
    shuffled=tpl(s,fit,'scramble',6,[-4,-2,0,2,4],.96)
    indiv=tpl(s,fit,'allsolo',10,list(range(-10,11,2)),.50)
    # Align smoothed individual estimates for each gaze separately.
    if model['dt']==22:
        x=kernels(s,'average',5,2)
        result=project(x,rr,.25,'split')
        val=result-result.mean(2,keepdim=True)
        h=regressor(160,22,'many')
        y=regression(h,val,.007)
        _,v=axes_decomposition(y,order='damped',strength=.61)
        paired=val-v
    else:paired=joint['res']
    allx=[joint['res'],joint['noise'],joint['project'],alt1['res'],own['res'],shuffled['res'],indiv['noise'],
          indiv['project'],paired,joint['pri'],joint['align']]
    return allx
def current(q,a,g,ix,fit,adjust):
    model,U,ct,d,alt,rr,extra,base,V,m=fit
    k=q.size(-1)
    v=ct[:,:,None,...,:k]+d[...,:k]
    obs=a[:,:,None]-v[ix,g]
    lda=ctr(-.5*power(obs))
    unused=(V[:,None]@q)-m[...,:k][ix,g]
    r=t.cat([obs,unused.unsqueeze(2).expand(-1,-1,5,-1,-1)],3)
    z=[ctr((delta[...,:k][ix,g]*obs).sum((-1,-2))) for delta in adjust]
    z.extend([space.matrix(r,3.7)-lda,space.batch(r,4.,36)-lda,space.matrix(obs,1.28)-lda])
    lag=t.cat([obs[...,:-2],obs[...,1:-1],obs[...,2:]],-2)
    z.extend([(space.matrix(lag,1.9)-ctr(-.5*power(lag)))/3.,space.batch(obs,1.85,22)-lda])
    r2=r[...,:obs.size(-2)+15,:]
    z.append(space.matrix(r2,2.25)-lda)
    z.extend([ctr(power(adjust[j][...,:k][ix,g])) for j in [0,6]])
    z.append(ctr(-.5*(power(obs)/(obs.size(-2)*k)+1.).log()*2*obs.size(-2)*k)-lda)
    assert len(z)==len(CHANGES)
    return t.stack(z,-1)
@t.inference_mode()
def produce(s):
    guard5(s)
    if file_changes(s).exists():return
    t.backends.cuda.matmul.allow_tf32=False
    raw=gpu(eeg(s))
    p=t.as_tensor(old_data(s,['patch'])[0].reshape(25,18,200).astype('int64'),device=raw.device)
    start=time.time()
    total=[]
    for j in [0,1]:
        res=[]
        for blocks in [list(range(9)),list(range(9,18))]:
            fit=space.subspace_fit(raw,blocks,ARSET[j])
            model,U=fit[:2]
            bank=additions(s,fit)
            ix=t.arange(len(blocks),device=raw.device)[:,None]
            one=[]
            for i,ms in enumerate(MS):
                q=capture(model,raw,35+int(ms)//4)
                a=U[:,None]@q
                one.append(current(q,a,p[i,blocks],ix,fit,bank))
            res.append(t.stack(one))
            del fit,bank
        total.append(t.cat(res,1).flatten(1,2))
        print('revised',s,j,round(time.time()-start,1),round(t.cuda.max_memory_allocated()*1e-9,2),flush=True)
    y=t.stack(total)
    assert t.isfinite(y).all()
    write_np(file_changes(s),y.cpu().numpy())
if __name__=='__main__':
    for s in map(int,sys.argv[1:]):produce(s)
