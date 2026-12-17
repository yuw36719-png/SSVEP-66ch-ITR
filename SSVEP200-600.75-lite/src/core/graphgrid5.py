"""Development only. Compare integrated and additive evidence under the same 200-command decision and clock."""
from pool5 import *
BASE=Whole(replace(ANCHOR,template='add_aux24_0.27'))
def edit(cf,score=None,cross=None,prop=None):
    top=cf;mid=cf.cfg;bottom=mid.cfg
    return replace(top,cfg=replace(mid,cfg=replace(bottom,**(score or {})),**(cross or {})),**(prop or {}))
def gen():
    modes=['g_proof','g_short','g_proof+g_short','g_proof+g_short+ctx_all+ctx_short','g_proof+ctx_all+duel+full',
           'g_proof+g_short+ctx_all+ctx_short+duel+full']
    yield 'previous',BASE
    for h in modes:
        for keep in [0.,.5,1.]:
            for shape in [0,1,2]:
                for tail in [.0,.14]:
                    old=[.08,.16,.23][shape];raw=[.09,.2,.33][shape];adjust=[.36,.72,1.1][shape]
                    yield h,edit(BASE,dict(head=h,previous=old,innovation=raw,support=raw,coefficient=adjust,extra=tail),
                                   dict(w=keep*.255,u=keep*.20))
if __name__=='__main__':devsearch('graphgrid',gen(),np.arange(.075,1.55,.025).round(4))
