"""Independent standard-library score path. Prediction files are consumed only for grading."""
from pathlib import Path
from math import log2
import csv, json, gzip, hashlib
ROOT=Path(__file__).resolve().parent
def sha(f):
    with open(f,'rb') as fd:return hashlib.file_digest(fd,'sha256').hexdigest()
def check_package():
    if not __debug__:raise RuntimeError('请不要用 python -O，完整性检查需要开启断言。')
    for line in (ROOT/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        h,name=line.split('  ',1)
        if not (ROOT/name).is_file() or sha(ROOT/name)!=h:
            raise ValueError('文件丢失或内容已变，请重新解压到空目录：'+name)
def metrics(records):
    n=len(records);correct=sum(label==idx%200+1 for idx,(label,_) in enumerate(records))
    avg=sum(step*20 for _,step in records)/n
    p=correct/n
    bits=log2(200)+(p*log2(p) if p else 0)+((1-p)*log2((1-p)/199) if p<1 else 0)
    return dict(n=n,hits=correct,accuracy_pct=100*p,ITR=60000*bits/(500+avg),window_ms=avg,eeg_ms=avg+140,serial_ITR=60000*bits/(640+avg))
def read_reference():
    with gzip.open(ROOT/'reference/trials.bin.gz','rb') as fp:buf=fp.read()
    if len(buf)!=54000*4:raise ValueError('参考记录长度错误')
    return {sid:[(b[0],b[1],b[2],b[3]) for b in zip(*[iter(buf[(sid-1)*14400:sid*14400])]*4)] for sid in range(1,16)}
def export_csv(name,rows):
    with name.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
def from_grid(f,cut):
    import numpy as np
    with np.load(f,allow_pickle=False) as z:
        def first(label,risk,c):
            h=z[label];r=z[risk]
            assert h.shape==r.shape==(25,3600) and np.isfinite(r).all() and ((h>=1)&(h<=200)).all()
            ok=r<=c;ok[-1]=True
            ix=ok.argmax(0)
            return h[ix,np.arange(3600)].tolist(),(ix+1).tolist()
        return list(zip(*first('choice','risk',cut),*first('previous','reference',-.10)))
def compare(rows,details):
    """Paired differences count only final decisions. W in ms, accuracy change in percentage points."""
    output=[]
    for sid in range(1,16):
        new,old=[r for r in rows if r['subject']==sid and r['split']=='all18']
        out=dict(subject=sid,group=new['group'],ITR=new['ITR'],accuracy_pct=new['accuracy_pct'],
                 W_ms=new['window_ms'],EEG_ms=new['eeg_ms'],dual_ITR=old['ITR'],dual_accuracy_pct=old['accuracy_pct'],
                 delta_ITR=new['ITR']-old['ITR'],delta_pct_points=new['accuracy_pct']-old['accuracy_pct'],
                 delta_hits=new['hits']-old['hits'],delta_W_ms=new['window_ms']-old['window_ms'])
        output.append(out)
    paired=dict(earlier=0,later=0,unchanged=0,repaired=0,damaged=0,within_patch_errors=0,
                other_patch_errors=0,dual_within_patch_errors=0,dual_other_patch_errors=0)
    for v in details:
        dt=v['window_ms']-v['baseline_window_ms']
        paired['earlier' if dt<0 else 'later' if dt>0 else 'unchanged']+=1
        y,h,old=v['target'],v['prediction'],v['baseline_prediction']
        paired['repaired']+=int(h==y and old!=y)
        paired['damaged']+=int(h!=y and old==y)
        for prefix,claim in (('',h),('dual_',old)):
            if claim!=y:
                key='within_patch_errors' if (claim-1)//5==(y-1)//5 else 'other_patch_errors'
                paired[prefix+key]+=1
    return output,paired

def grade(dest,work=None):
    ref=read_reference()
    cut=json.loads((ROOT/'src/settings.json').read_text())['cut']
    rows=[];totals=[];details=[];n_label=n_stop=n_old=0
    for sid,base in ref.items():
        x=base if work is None else from_grid(work/'predictions'/f'S{sid:02}.npz',cut)
        assert len(x)==3600
        for j,(a,b,c,d) in enumerate(x):
            assert 1<=a<=200 and 1<=c<=200 and 1<=b<=25 and 1<=d<=25
            n_label+=int(a!=base[j][0]);n_stop+=int(b!=base[j][1]);n_old+=int((c,d)!=base[j][2:])
            details.append(dict(subject=sid,fold=j//200+1,target=j%200+1,prediction=a,window_ms=b*20,prefix_samples=35+b*5,baseline_prediction=c,baseline_window_ms=d*20))
        for part,start in [('all18',0),('last',3400)]:
            for name,k in [('primary',0),('dual',2)]:
                rows.append(dict(group='dev' if sid<=5 else 'history',subject=sid,method=name,split=part,**metrics([z[k:k+2] for z in x[start:]])))
    for name in ['primary','dual']:
        for part in ['all18','last']:
            for cohort in ['all','history','dev']:
                a=[r for r in rows if r['method']==name and r['split']==part and cohort in ('all',r['group'])]
                total=dict(group=cohort,people=len(a),method=name,split=part)
                for k in ('hits','n','accuracy_pct','ITR','window_ms','eeg_ms','serial_ITR'):
                    y=sum(r[k] for r in a);total[k]=y if k in ('hits','n') else y/len(a)
                totals.append(total)
    def row(key='all',m='primary'):
        return next(r for r in totals if r['group']==key and r['split']=='all18' and r['method']==m)
    a=row();b=row('history');o=row('all','dual')
    exact=n_label+n_stop+n_old==0
    if exact:
        assert a['hits']==49242 and b['hits']==32756 and o['hits']==49065
        assert abs(a['ITR']-600.7548656875838)<1e-8 and abs(a['window_ms']-158.23)<1e-8
    goal=a['ITR']>600 and a['hits']>=49065 and b['hits']>=32615
    dest.mkdir(exist_ok=True,parents=True)
    export_csv(dest/'subjects.csv',rows);export_csv(dest/'summary.csv',totals);export_csv(dest/'trials.csv',details)
    comparison,paired=compare(rows,details)
    export_csv(dest/'comparison.csv',comparison)
    if exact:
        assert (paired['earlier'],paired['later'],paired['repaired'],paired['damaged'])==(5985,6758,557,380)
        assert (paired['within_patch_errors'],paired['other_patch_errors'])==(4545,213)
    status=dict(paired=paired,source='frozen decisions' if work is None else 'new run',changed_predictions=n_label,changed_windows=n_stop,changed_baseline_trials=n_old,goal_passed=goal,all=a,history=b)
    (dest/'result.json').write_text(json.dumps(status,indent=2),encoding='utf8')
    print('数据来源：'+('随包冻结决策。此次未训练模型。' if work is None else '本轮模型的 25 步输出。'))
    for r in (a,b,o):
        print('{method:7} {group:7} {people:2} 人  {hits}/{n}  {ITR:.6f} bits/min  {accuracy_pct:.4f}%  W={window_ms:.3f} ms  EEG={eeg_ms:.3f} ms'.format(**r))
    if work is not None:print(f'相对参考记录，主版预测差 {n_label} 条，停止时刻差 {n_stop} 条，旧版决策差 {n_old} 条。')
    print('相对 dual，提前 {earlier}，推迟 {later}，纠错 {repaired}，改错 {damaged}。'.format(**paired))
    print('输出目录',dest)
    print(('PASS 逐条吻合' if exact else 'DIFF 存在差异，请查看 trials.csv') if work is not None else 'PASS 已复算 54,000 条冻结决策')
    return exact
