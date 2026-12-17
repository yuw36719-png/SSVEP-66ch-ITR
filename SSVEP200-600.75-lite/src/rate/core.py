"""Shared data, evaluation and freeze guards. Use only source EEG, previous folded features and previous frozen predictions."""
from pathlib import Path
import sys,os,json,time,hashlib
import numpy as np
import pandas as pd
import bank,circuit,signal_bank as sb
from study import F,PH,G,D,ID,eeg,op,sha,bits,metrics
from scipy.special import softmax,expit,logsumexp,log_softmax
import torch as t
t.set_num_threads(1)
t.backends.cuda.matmul.allow_tf32=False
ROOT=Path(__file__).resolve().parent
PRE=bank.ROOT;OLD=sb.R
MS=sb.MS;A=np.arange(3600);Y=A%200
def gpu(x):
    return t.as_tensor(x,device='cuda',dtype=t.float32)
def take(x,k):
    return np.take_along_axis(x,k[...,None],-1)[...,0]
def center(x):return x-x.mean(-1,keepdims=True)
def folder(s):return ROOT/('dev' if s<=5 else 'final')
def prior_dir(s):return PRE/('dev' if s<=5 else 'history')
def prev(s):
    with np.load(prior_dir(s)/f'decisions{s:02}.npz') as f:
        ix=[f['models'].tolist().index(x) for x in ['fast','primary']]
        return [(f['pred'][j].astype(int),f['ms'][j]//20-1,f['confidence'][j]) for j in ix]
def old_data(s,fields):
    with np.load(OLD/f'cache/S{s:02}.npz') as f:return [f[k] for k in fields]
def lockcheck():
    from portable import approved
    return approved(__file__)
def guard(s):
    assert 1<=s<=15
    if s>5:lockcheck()
def first(score,threshold=0.):
    z=(score<=threshold)
    z[-1]=True
    return z.argmax(0)
def score(y,at):
    a=(Y==y).mean();ms=MS[at].mean()
    return 60000*bits(a)/(500+ms),a,ms
def write_np(path,x):
    p=path.with_suffix('.part.npy');np.save(p,x);p.replace(path)
def save_npz(path,**kw):
    p=path.with_suffix('.part.npz');np.savez(p,**kw);p.replace(path)
def ridge(s,coef):
    return s+t.diag_embed((coef*s.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True)).expand(*s.shape[:-1]))
def scatter(f,weights):
    return (weights@f.flatten(1)).reshape(len(weights),*f.shape[1:])
def mean_var(x,w):
    mu=scatter(x,w)
    n=x.shape[1];k=17
    s=(scatter(x@x.mT,w).sum(1)- (mu@mu.mT).sum(1))/(n*(1-1/k))
    v=(scatter(x.mT@x,w).sum(1)- (mu.mT@mu).sum(1))/(n*(1-1/k))
    return mu,s/x.shape[-1],v/x.shape[-2]
def dct(n,frac=.62):
    j=np.arange(1,min(n,int(n*frac)+1))
    H=np.cos(np.pi*(np.arange(n)[:,None]+.5)*j/n)*np.sqrt(2/n)
    return H
def run_extract(fn):
    bank.guard();sb.lockcheck()
    for sid in map(int,sys.argv[1:]):guard(sid);fn(sid)
