"""A spatial specialist with an explicit signed likelihood for each of 10 possible pairwise contests."""
from neuro4 import *
import neuro4 as core
import relation5x as rx
def pack5(ids,abl='none'):
 X,V,G,Y=collate(ids,'none')
 vals=[]
 for s in ids:
  with np.load(rx.pairpath(s)) as f:a={k:gpu(f[k]) for k in f.files}
  s0=a['shared'];sp=a['specific'];graph=a['graph']
  E=t.stack([s0/5.,sp/5.,(a['specific']-s0)/2.,(a['temporal']-sp)/2.,(a['symbolic']-sp)/2.,
      (a['concentrated']-sp)/2.,(a['flexible']-sp)/2.,(a['selfspecific']-sp)/2.,
      (a['centers']-sp)/2.,(a['graph']-a['flexible'])/2.,(a['selfshared']-s0)/2.],-1)
  if abl=='perm':
   E=E[:,:,longs([4,2,8,7,5,9,0,1,3,6])]
  if abl=='common':
   E[...,1]=E[...,0];E[...,2:]=0
  if abl=='off':E.zero_()
  if abl=='nograph':E[...,9]=0
  i,j,H=rx.basis()
  z=t.zeros((25,3600,5,5,E.shape[-1]),device=device)
  z[:,:,i,j]=E.asinh(); z[:,:,j,i]=-E.asinh()
  vals.append(z.flatten(-2).transpose(0,1))
 if abl=='nopos':X[...,75:]=0
 return t.cat([X,t.cat(vals)],-1),V,G,Y
class PairHead(nn.Module):
 def __init__(self,n,style):
  super().__init__();self.style=style
  self.register_buffer('rel',F.one_hot(partition(),4).float())
  self.register_buffer('ident',t.eye(5,device=device))
  self.base=nn.Sequential(nn.Linear(n-55+5+11,96),nn.SiLU(),nn.Dropout(.14),nn.Linear(96,48),nn.SiLU())
  self.ctx=nn.Linear(48,24)
  self.gru=nn.GRU(72,32,batch_first=True)
  self.read=nn.Sequential(nn.Linear(104,48),nn.SiLU(),nn.Dropout(.1),nn.Linear(48,49))
  self.edge=nn.Linear(11+4,24,bias=False)
  self.project=nn.Linear(24,1,bias=False)
 def forward(self,x,v):
  n,k=x.shape[:2]
  e=x[..., -55:].reshape(n,k,5,5,11)
  z=self.base(t.cat([x[...,:-55],self.ident.expand(n,k,5,5),e.mean(-2)],-1))
  context=self.ctx(z.mean(2,keepdim=True)).expand(-1,-1,5,-1)
  z=t.cat([z,context],-1)
  h=self.gru(z.transpose(1,2).reshape(n*5,k,-1))[0].reshape(n,5,k,32).transpose(1,2)
  u,w,a=self.read(t.cat([z,h],-1)).split([24,24,1],-1)
  edge=self.edge(t.cat([e,self.rel.expand(n,k,5,5,4)],-1))
  votes=a+self.project(F.silu(edge+u.unsqueeze(-2)+w.unsqueeze(-3))).squeeze(-1)
  if self.style=='direct':return v+votes.mean(-1)
  if self.style=='mean':return v+votes.mean(-1)-votes.mean(-2)
  e=v.unsqueeze(-1)-v.unsqueeze(-2)+votes-votes.transpose(-1,-2)
  if self.style=='joint':return -t.logsumexp(-e,-1)
  out=F.log_softmax(-t.logsumexp(-e[...,:4,:4],-1),dim=-1)
  score=t.logsumexp(-e[...,4,:4],-1,keepdim=True)
  return t.cat([out+score,t.zeros_like(score)],dim=-1)
def install():
 core.Compare=PairHead;core.collate=pack5
if __name__=='__main__':
 install()
 ap=argparse.ArgumentParser()
 ap.add_argument('--style',default='hier');ap.add_argument('--seeds',type=int,nargs='+',default=[1603])
 ap.add_argument('--tag',default='pairs');ap.add_argument('--abl',default='none')
 ap.add_argument('--folds',type=int,nargs='+');ap.add_argument('--epochs',type=int,default=14)
 core.develop(**vars(ap.parse_args()))
