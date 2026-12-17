"""Learn competing patch likelihoods from donor-private maps. The 39 challengers are a disjoint union."""
from train600 import *
import joint,arbank5 as src
from hybrid600 import path_gl
def pathb(s):return Path(f'cache/group{s:02}.npz')
def map_at(a,g):return a.gather(2,g[...,None]).squeeze(2)
def prior(a,b=.58):
 v=[a[0]]
 for j in range(1,len(a)):v.append(v[-1]*b+a[j]*(1-b))
 return t.stack(v)
def encode(views,center,x,g):
 fac=[];norms=[];peaks=[];wins=[];temp=[]
 identity=t.arange(40,device='cuda')[None,None]
 for j,u in enumerate(views):
  shift=u.mean((2,3),keepdim=True)
  sd=u.std((2,3),keepdim=True).clamp_min(.05)
  z=(u-shift)/sd
  strength=u.amax(3);dbar=u.mean(3)
  p=z.amax(3);a=z.mean(3)
  q=((u-dbar[...,None])/(3.0 if j<2 else 6.)).asinh()
  ranks=(u-dbar[...,None])/(sd+.05)
  delta=strength-strength.amax(-1,keepdim=True)
  z0=prior(p)
  top=q.topk(2,dim=-1).values
  gap=top[...,0]-top[...,1]
  logsd=sd[...,0].log()-2
  scale=3. if j<2 else 8.
  fac.extend([p,a,p-a,p-p.amax(2,keepdim=True),p-map_at(p,g)[...,None],(delta/scale).asinh(),
    (strength/scale).asinh(),gap,top[...,0],q[...,4],z0,p-z0,logsd])
  peaks.append(p);norms.append(q);wins.append(u.argmax(-1));temp.append(sd[...,0])
 a=t.stack(peaks,-1)
 fac+=[a.mean(-1),a.std(-1),a.max(-1).values,a.min(-1).values,((a-a.amax(-2,keepdim=True))>=0.).float().mean(-1)]
 groups=t.stack(norms,-1)
 agree=groups.mean(-1)
 cur=agree.argmax(-1)
 fac.extend([agree.amax(-1),groups.std(-1).mean(-1),groups.std(-1).gather(-1,cur[...,None]).squeeze(-1),agree[...,4],
   (t.stack(wins,-1)==cur[...,None]).float().mean(-1)])
 for z in [center[...,0],center[...,1:].mean(-1)]:
  u=(z-z.mean(-1,keepdim=True))/(z.std(-1,keepdim=True)+.05)
  fac.extend([u,u-u.amax(-1,keepdim=True),((z-z.amax(-1,keepdim=True))/8).asinh()])
 freq=gpu(src.F)[None,None];ph=gpu(src.PH)[None,None]
 dx=(identity%8-3.5)/3.5;dy=(identity//8-2.)/2.
 for coord in [dx,dy,freq,ph]:
  diff=coord-coord[0,0,g][...,None]
  if coord is freq:fac.extend([diff.abs().asinh(),(freq-12)/4])
  elif coord is ph:fac.extend([diff.cos(),diff.sin(),ph.cos(),ph.sin()])
  else:fac.extend([coord,diff,diff.abs()])
 fac.extend([((dx-dx[0,0,g][...,None])**2+(dy-dy[0,0,g][...,None])**2).sqrt(),(identity==g[...,None]).float()])
 # Current proposed patch has additional personal evidence. There is no true-label lookup.
 old=x[:,:,0]
 fac.extend([old[...,j,None] for j in [9,10,11,12,14,15,20]])
 fac.extend([x[...,j].amax(-1)[...,None] for j in [0,1,2,3,4,8]])
 stack=t.stack(t.broadcast_tensors(*fac),-1).clip(-8.,8.)
 assert t.isfinite(stack).all() and stack.shape[:3]==(*g.shape,40)
 return stack
def inputmap(s):
 z=[gpu(a) for a in joint.input_maps(s)]
 addition=0.
 for j,w in enumerate([.48,.29,.23]):
  with np.load(src.path(s,j)) as data:addition=addition+w*gpu(data['full'].reshape(25,3600,40,5))
 with np.load(path_gl(s)) as f:full=gpu(f['full']);gp=gpu(f['gp'])
 with np.load(REF/f'cache/bank{s:02}.npz') as a:g=lng(a['g']);x=gpu(a['X'])
 return encode(z+[addition,full[...,0],full[...,1:].mean(-1)],gp,x,g),g
@t.inference_mode()
def make(s):
 if pathb(s).exists():return
 st=time.time();x,g=inputmap(s)
 save(pathb(s),x=x.half().cpu().numpy(),g=g.to(t.int16).cpu().numpy())
 print('group facts',s,x.shape,round(time.time()-st,2),flush=True)
def training_data(people):
 X=[];G=[]
 for s in people:
  a=load(pathb(s))
  X.append(gpu(a['x'],t.float16).flatten(0,1));G.append(lng(a['g']).flatten())
 return t.cat(X),t.cat(G)
class Blocks(nn.Module):
 def __init__(self,f,role='challenger'):
  super().__init__();self.role=role
  self.encode=nn.Sequential(nn.Linear(f,48),nn.SiLU(),nn.Dropout(.12),nn.Linear(48,24),nn.SiLU())
  self.context=nn.Linear(24,12)
  self.vote=nn.Sequential(nn.Linear(24*2+24+f,36),nn.SiLU(),nn.Dropout(.08),nn.Linear(36,1))
 def forward(self,x,g):
  u=self.encode(x)
  h=self.context(u)
  loc=u.gather(1,g[:,None,None].expand(-1,1,u.size(2)))
  m=t.cat([loc,h.amax(1,keepdim=True),h.mean(1,keepdim=True)],-1)
  y=self.vote(t.cat([u,m.expand(-1,40,-1),x],-1)).squeeze(-1)
  return y-y.gather(1,g[:,None])
def trainblock(X,G,people,s,seed,tag,epochs=10):
 path=netpath(tag,s,seed)
 if path.exists():return
 names=ids(s,people);assert s not in names
 setup(seed);tic=time.time()
 ids0=t.cat([t.arange(90000,device=device)+90000*people.index(i) for i in names])
 # statistics are computed only on other people. Use a fixed subsample to avoid large dtype casts.
 sd,mu=t.std_mean(X[ids0[::97]].float(),dim=(0,1));sd.clamp_min_(.10)
 f=X.shape[-1];net=Blocks(f).cuda();opt=t.optim.AdamW(net.parameters(),lr=.005,weight_decay=.055,fused=True)
 sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00045)
 # Sample prefixes. Oversampling early times is independent of correctness and label.
 step=(ids0%90000)//3600;keep=t.where(step<5,.87,t.where(step<10,.43,.12))
 logs=[]
 for ep in range(epochs):
  ix=ids0[t.rand(len(ids0),device=device)<keep];ix=ix[t.randperm(len(ix),device=device)]
  tot=t.zeros(3,device=device)
  for j in ix.split(3072):
   truth=(j%200)//5
   g=G[j]
   a=net(((X[j].float()-mu)/sd).clip(-6,6),g)
   z=a.log_softmax(-1)
   err=-z.gather(-1,truth[:,None]).squeeze(-1)
   lead=z.gather(-1,g[:,None]).squeeze(-1)
   binary=t.where(truth==g,-lead,-(1-lead.exp()).clamp_min(1.e-8).log())
   loss=(err+.72*binary).mean()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.8);opt.step()
   tot+=t.stack((err.detach().sum(),binary.detach().sum(),(a.argmax(-1)==truth).sum()))
  sched.step()
  logs.append((tot/len(ix)).cpu().tolist())
  if ep in [0,epochs-1]:print('block',s,seed,ep+1,np.round(logs[-1],4),round(time.time()-tic,2),flush=True)
 assert np.isfinite(logs).all()
 tmp=path.with_suffix('.tmp');t.save(dict(state=net.state_dict(),mu=mu,sd=sd,dim=f,donors=names,logs=logs,hold=s,seed=seed),tmp);tmp.replace(path)
@t.inference_mode()
def predict_block(X,G,path,hold,donors):
 pkg=t.load(path,map_location=device,weights_only=True)
 assert pkg['donors']==donors and hold not in donors and pkg['hold']==hold
 net=Blocks(pkg['dim']).cuda()
 net.load_state_dict(pkg['state']);net.eval()
 out=[]
 for x,g in zip(X.split(3072),G.split(3072)):
  a=net(((x.float()-pkg['mu'])/pkg['sd']).clip(-6.,6.),g)
  out.append(a)
 return t.cat(out).cpu().numpy()
def runner(args):
 setup(813)
 for s in args.hold:scopes(s)
 for s in ALL:make(s)
 X,G=training_data(ALL);print('loaded',X.shape,flush=True)
 for seed in args.seed:
  for s in args.hold:
   if predpath(args.tag,s,seed).exists():continue
   trainblock(X,G,ALL,s,seed,args.tag,epochs=args.epochs)
   j=slice((s-1)*90000,s*90000)
   who=ids(s,ALL)
   a=predict_block(X[j],G[j],netpath(args.tag,s,seed),s,who)
   save(predpath(args.tag,s,seed),donors=np.array(who),logit=a.reshape(25,3600,40))
   print('saved',s,seed,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='prep':
  setup(600);[make(int(s)) for s in sys.argv[2:]]
 else:runner(parser().parse_args())

