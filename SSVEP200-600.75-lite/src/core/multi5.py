"""Time, phase, and position bases for denoising the calibrated innovations.
The finite onset and offset, nonlinear interactions, and transfer between stimuli are hypotheses only.
"""
from prior5 import *
def regressor(n,off,name='window'):
    if name=='screen':return design(n,off)
    if name in ['trf','smooth','response','simple']:
        return impulse.dictionary(n,np.eye(n)[:,off:],name)
    u=np.arange(off,n)/250.
    g=np.arange(40);row=g//8;col=g%8
    w=(F-11.9)/3.9
    def ramp(t0):
        return np.clip(.5+(u-t0)/.036,0,1)
    def env(lat):
        return (ramp(lat)-ramp(lat+.50))[None,:,None]
    def angle(g,d):
        return (2*np.pi*F[g,None]*(u[None,:]-d)+PH[g,None])[:,:,None]
    def pair(z,nh=1):
        q=z*np.arange(1,nh+1)
        return np.concatenate([np.cos(q),np.sin(q)],2)
    def trf(order=4,shift=.12):
        return pair(angle(g,shift),order)*env(shift)
    a=trf(5);rev=trf(4,.185);f0=w[:,None,None]
    features=[a,.75*a*f0,.6*rev,.45*rev*f0,.37*a*(1.9*f0**2-.6)]
    if name in ['window','cross','retina','many','fonly','fake']:
        for lat,wt in [(.078,.58),(.097,.74),(.139,.73),(.16,.55),(.22,.47),(.261,.35),(.31,.31),(.39,.21)]:
            ss=trf(3 if lat<.25 else 2,lat)
            features.extend([wt*ss,.43*wt*f0*ss])
    if name in ['retina','many','cross','fake']:
        for v in [(col-3.5)/3.5,(row-2.)/2.,np.sin(F*2.3),np.cos(F*2.3)]:
            features.append(.25*v[:,None,None]*a)
    if name!='fonly':
        for dx,dy in [(1,0),(0,1),(-1,0),(0,-1),(1,1),(-1,-1),(-1,1),(1,-1),(2,0),(-2,0),(0,2),(0,-2)]:
            dist=abs(dx)+abs(dy)
            if dist>1 and name not in ['retina','many','fake']:continue
            ok=(row+dy>=0)&(row+dy<5)&(col+dx>=0)&(col+dx<8)
            side=(g+dx+8*dy).clip(0,39)
            wt=.56 if dist==1 else .19
            for lat,w0 in [(.095,.62),(.129,1.),(.19,.68)]:
                r0=angle(side,lat)
                block=env(lat)*ok[:,None,None]
                features.append(w0*wt*pair(r0,3 if dist==1 else 2)*block)
                if name in ['cross','many','fake'] and dist==1:
                    b=angle(g,lat)
                    for val in [r0+b,r0-b,2*r0+b,2*b-r0]:
                        features.append(.38*w0*wt*pair(val)*block)
    if name in ['many','adaptive','fake']:
        for date in [.092,.127,.16,.2,.27,.42,.56]:
            local=pair(angle(g,.125),4)*np.exp(-.5*((u-date)/(.045 if date<.23 else .09))**2)[None,:,None]
            features.extend([.54*local,.33*local*f0])
    H=np.concatenate(features,axis=2)
    if name=='fake':H=H[np.random.default_rng(102).permutation(40)]
    return gpu(np.ascontiguousarray(H))
def axes_decomposition(u,reg=.026,order='normal',strength=.6):
    # u contains condition means (fold,patch,direction,space,time)
    c=u.mean(2)
    d=u-c[:,:,None]
    e=d.mean(1,keepdims=True)
    erp=smooth_erp(e,strength)
    if order=='without':return c,d-e
    if order=='raw':return c,d
    if order=='damped':return c,denoise(d-e,7.,.2)+erp
    if order=='low':
        return c,denoise(d-e,8.,.25)+denoise(erp,1.,.2)
    if order=='normal':return c,d-e+erp
    raise KeyError(order)
def regression(h,m,lam,eta=0.,alpha=.4):
    r=m.mean(1,keepdims=True);a=m-r
    b,_,_,c,k=a.shape
    X=(h-h.mean(0,keepdims=True)).flatten(0,1)
    y=a.permute(0,1,4,2,3).reshape(b,40*k,5*c)
    gram=X.mT@X;norm=gram[:6,:6].diagonal().mean()
    if not eta:
        co=t.cholesky_solve(X.mT@y,t.linalg.cholesky(gram+lam*norm*t.eye(len(gram),device=X.device)))
    else:
        ev,U=t.linalg.eigh(gram.double())
        uz=(X.double()@U).float()
        rhs=uz.mT@y
        # Share a prior learned on the calibration labels across the output axes, without query features.
        M=rhs.mT@(rhs/(ev.float().clip(0)+norm*lam)[None,:,None])
        val,V=t.linalg.eigh(M)
        r0=val.mean(1,keepdims=True)
        ratio=(r0/(val.clip(0)+alpha*r0)).pow(eta)
        co=U.float()@(((rhs@V)/(ev.float().clip(0)[None,:,None]+lam*norm*ratio[:,None]))@V.mT)
    return r+(X@co).reshape(b,40,k,5,c).permute(0,1,3,4,2)
def opts():
    return [dict(kind='r1',reg=.00025,order=22),dict(kind='d1',reg=.00022,order=30)]
def docs(model,part):
    m=model['m'];b=len(m);off=model['dt'];n=m.size(-1)+off
    c=from_core(model);U=spatial_filter(model,c,11,frac=.94)
    raw=(U[:,None]@m).reshape(b,40,5,11,-1)
    base=raw.mean(2)
    images={}
    names=['trf','screen','smooth','window','retina','cross','many','fonly','adaptive','fake'] if part==0 else ['trf','screen','retina']
    for nick in names:
        h=regressor(n,off,nick)
        for lam in ([.0015,.007,.026,.09] if part==0 else [.004,.017,.048]):
            for eta in ([0.] if part==0 else [.45,.95,1.6]):
                z=regression(h,raw,lam,eta)
                for tag in (['normal','damped'] if part==0 else ['normal']):
                    ct,d=axes_decomposition(z,order=tag)
                    center=base+.18*(ct-base)
                    images[f'{nick}_{lam}_{eta}_{tag}']=center,d
    return U,images
@t.inference_mode()
def probe(s,raw,old,p):
    rows=[];blocks=[0,3,5,7,9,12,14,16]
    for j,opt in enumerate(opts()):
        model=gen(raw,blocks,opt)
        for part in [0,1]:
            U,seq=docs(model,part)
            for ms in [20,40,80,120,180,260,380,500]:
                q=capture(model,raw,35+ms//4)
                h={k:likelihood(q,p[ms//20-1,blocks],U,*args) for k,args in seq.items()}
                update(rows,s,ms,blocks,old,h,j,(.24,.4,.56))
            del seq
    return rows
if __name__=='__main__':run_probes(probe,'multi')
