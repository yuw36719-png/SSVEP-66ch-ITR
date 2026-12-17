"""Soft competition over all 40 flicker groups with a shared 5-direction calibration.
This branch supplies posterior mass over all 200 labels as well as a second opinion on the first-stage patch.
"""
from core import *
import nets
from torch import nn
from torch.nn import functional as fn
t.backends.cuda.matmul.allow_tf32=True
def memory(x,p=.60):
    out=np.zeros_like(x)
    for j in range(1,len(x)):out[j]=p*out[j-1]+(1-p)*x[j-1]
    return out
def input_maps(s):
    guard(s)
    check=json.loads((sb.U/f'baseline/S{s:02}_check.json').read_text())
    for ms in MS:assert sha(sb.S/f'S{s:02}/{ms}.npz')==check['score_hashes'][str(ms)]
    x,v,_=sb.rep.read(sb.S,s,'outer')
    with np.load(ROOT/f'cache/res{s:02}.npz') as a:g=a['full']
    assert all(a.size==18000000 for a in [x,v,g])
    return [a.reshape(25,3600,40,5) for a in [x,v,g]]
def feature(x,v,g):
    # All comparisons along the candidate axis or along the past of one query.
    data=[];pos=[]
    for j,w in enumerate([x,v,g]):
        w=w-w.mean((2,3),keepdims=True)
        scale=w.std((2,3)).clip(.01)
        norm=w/scale[:,:,None,None]
        peak=norm.max(-1);avg=norm.mean(-1);trend=memory(peak,.52)
        gap=peak-peak.max(-1,keepdims=True)
        gain=np.arcsinh(gap*scale[:,:,None]/(4 if j!=2 else 10))
        data.extend([peak,avg,norm.std(-1),trend,peak-trend,gap,gain,
                     (avg-avg.max(-1,keepdims=True)),np.broadcast_to(np.log(scale/10)[...,None],peak.shape)])
        # Orientation comparisons for every flicker, preserving every candidate.
        loc=center(norm)
        pos.extend([loc,np.arcsinh(center(w)/(3 if j!=2 else 8)),memory(loc,.63)])
    tau=np.broadcast_to(np.log(MS[:len(x),None,None]/170),peak.shape)
    data.append(tau)
    pos.append(np.broadcast_to(tau[:,:,:,None],x.shape))
    return np.stack(data,-1).astype('f'),np.stack(pos,-1).astype('f')
def prepare(s):
    path=ROOT/f'cache/group{s:02}.npz'
    if not path.exists():
        a=feature(*input_maps(s))
        save_npz(path,c=a[0],d=a[1])
    with np.load(path) as z:return [gpu(z[k].reshape(90000,*z[k].shape[2:])) for k in ['c','d']]
class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.group=nets.mlp(28,20,1)
        self.local=nets.mlp(15,24,1)
        self.register_buffer('code',t.eye(5))
    def forward(self,c,d):
        # Training may separately evaluate the conditional task on the actual group.
        v=self.code.expand(*d.shape[:-2],5,5)
        return self.group(c).squeeze(-1),self.local(t.cat([d,v],-1)).squeeze(-1)
def fit(bank,subjects,seed):
    t.manual_seed(seed)
    c,d=[t.cat([bank[s][j] for s in subjects]) for j in range(2)]
    y=t.arange(200,device='cuda').repeat(len(c)//200)
    local=d[t.arange(len(y),device='cuda'),y//5]
    model=Joint().cuda()
    opt=t.optim.AdamW(model.parameters(),lr=.009,weight_decay=.025,fused=True)
    losses=[]
    for ep in range(12):
        if ep==9:opt.param_groups[0]['lr']=.0025
        err=0
        for idx in t.randperm(len(c),device='cuda').split(6144):
            a,b=model(c[idx],local[idx]);label=y[idx]
            loss=fn.cross_entropy(a,label//5)+fn.cross_entropy(b,label%5)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            err+=loss.detach()*len(idx)
        losses.append(float(err/len(c)))
    return dict(model=model.state_dict(),persons=subjects,seed=seed,loss=losses)
@t.inference_mode()
def infer(st,arr):
    model=Joint().cuda();model.load_state_dict(st['model']);model.eval()
    allp=[]
    for x,v in zip(arr[0].split(4096),arr[1].split(4096)):
        a,b=model(x,v)
        allp.append(a.log_softmax(-1)[:,:,None]+b.log_softmax(-1))
    out=t.cat(allp).reshape(25,3600,40,5).cpu().numpy()
    assert np.allclose(np.exp(out).sum((2,3)),1.,atol=.00001)
    return out
def run(test=False):
    begin=time.time()
    banks={} if test else {s:prepare(s) for s in nets.ALL}
    for s in (range(6,16) if test else [1,2,3,4,5,0]):
        if test:guard(s);banks={s:prepare(s)}
        persons=[k for k in nets.ALL if k!=s]
        predictions=[]
        for seed in nets.SEEDS:
            key=ROOT/f'weights/joint_{0 if test else s}_{seed}.pt'
            if not key.exists():
                assert not test and not (ROOT/'lock.json').exists()
                st=fit(banks,persons,seed);t.save(st,key)
            else:st=t.load(key,weights_only=True,map_location='cuda')
            assert st['persons']==persons
            if s:predictions.append(infer(st,banks[s]))
            print('joint',s,seed,round(st['loss'][-1],4),round(time.time()-begin,1),'peak',round(t.cuda.max_memory_allocated()/1e9,1),flush=True)
        if s:write_np(folder(s)/f'joint{s:02}.npy',np.mean(predictions,0))
if __name__=='__main__':run(sys.argv[1]=='test')
