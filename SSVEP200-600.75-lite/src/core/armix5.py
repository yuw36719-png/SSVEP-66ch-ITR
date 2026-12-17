"""Forecasting direction confidence and nominal rate with AR innovations. No test cohort inputs in the development routine."""
from arbank5 import *
from scipy.special import expit
def ratecurves(s,h,r,baseline,settings,steps=np.arange(-.45,1.251,.05).round(4)):
    ref,at0=baseline
    i0,a0,m0=score(ref,at0)
    hit=(h==Y)
    again=hit[at0,A].mean()
    rows=[]
    for q in steps:
        at=first(r,q);y=h[at,A]
        i,a,m=score(y,at)
        rows.append(dict(sid=s,**settings,q=q,itr=i,acc=a,ms=m,di=i-i0,da=(a-a0)*100,dt=m-m0,
            label_gain=(again-a0)*100,mean_fixed_gain=hit.mean(),fix100=hit[4].mean(),fix200=hit[9].mean(),ep=(at==24).mean()))
    return rows
def extract_info(s):
    b=decide.base(s);old=old5(s)
    v=[];aux=[];dist=[]
    for k in range(len(ARSET)):
        with np.load(path(s,k)) as d:
            v.append(d['d']);aux.append(d['c']);dist.append(d['dist'])
    return b,old,np.stack(v),np.stack(aux),np.mean(dist,0)
def calibrated(old,v,c,key=0):
    scale=(275./(MS[:,None]+125.))**.36
    main=v[...,0]
    if key==0:return main[0]*scale[:,:,None]
    if key==1:return main[1]*scale[:,:,None]
    if key==2:return main[2]*scale[:,:,None]
    if key==3:return main.mean(0)*scale[:,:,None]
    if key==4:return v[...,1].mean(0)*scale[:,:,None]
    if key==5:return (.36*v[...,0]+.24*v[...,1]+.24*v[...,7]+.16*v[...,5]).mean(0)*scale[:,:,None]
    if key in [6,7,8,9,10]:
        z=.46*v[...,0]+.22*v[...,1]+.22*v[...,7]+.10*v[...,5]
        e=c[:,:,:,0]
        w=np.array([.5,.3,.2])[:,None,None,None]
        z=(z*w).sum(0)
        if key==6:return z
        if key==7:return z*scale[:,:,None]/np.sqrt(np.maximum(.65,e.mean(0)))[:,:,None]
        if key==8:return z*scale[:,:,None]
        if key==9:return z*scale[:,:,None]/np.maximum(.65,e.mean(0))[:,:,None]
        if key==10:return z*np.maximum(.65,e.mean(0))[:,:,None]**(-.7)
def run(s):
    b,old,v,c,dist=extract_info(s)
    r0=old['r'];at=first(r0,.25);ref=old['h'][at,A];base=ref,at
    rows=ratecurves(s,old['h'],r0,base,dict(method='ref',weight=0.,profile=-1))
    cf=dict(quality='dp_0.011',rate='standard',duration=.5,weight=.50,severity='axis')
    p0=old['post'];orig=old['h']%5;pb=old['pb']
    e0=1.-old['confidence'];err0=option.support(b,orig,p0,pb,'axis')
    tic=time.time()
    for key in range(11):
        z=calibrated(old,v,c,key)
        for weight in [.3,.5,.67]:
            u=(1.-weight)*old['z']+.505*weight*z
            d=u.argmax(-1);h=old['p']*5+d
            p=softmax((1.-weight)*old['raw']+.525*weight*z,axis=2)
            err=1.-pb*take(p,d)
            ratio=np.log((err+.002)/(e0+.002))
            v1=option.value(b,d,p,pb,cf)
            direct=option.rule(b,d,p,pb,v1,cf)
            risk=dict(refit=direct,tilt=r0+.91*ratio,combine=.70*direct+.30*r0+.24*ratio,
                    prob=.35*r0+.24*ratio+.65*np.log((err+.002)/.10)-.18*(MS[:,None]/250.-1.))
            for name,x in risk.items():
                rows+=ratecurves(s,h,x,base,dict(method=name,weight=weight,profile=key))
    pd.DataFrame(rows).to_csv(C/f'dev/armix{s}.csv',index=False)
    print('mixed',s,round(time.time()-tic,2),flush=True)
def summary(group,key=('method','profile','weight','q')):
    d=pd.concat([pd.read_csv(p) for p in (C/'dev').glob(group+'[1-5].csv')])
    assert d.sid.nunique()==5
    q=d.groupby(list(key))[['itr','acc','ms','di','da','dt','label_gain','mean_fixed_gain','fix100','fix200','ep']].mean()
    q=q.reset_index()
    q.to_csv(C/f'dev/{group}_mean.csv',index=False)
    for floor in [0.,.35]:
        h=q.query('da>=@floor').sort_values('itr',ascending=False).drop_duplicates(['method'] if group!='armix' else ['profile'])
        print(h.iloc[:5,:-3].round(4).to_string(index=False))
if __name__=='__main__':
    for sid in map(int,sys.argv[1:]):
        assert 1<=sid<=5
        run(sid)
    summary('armix')
