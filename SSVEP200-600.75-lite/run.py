"""Reproduce the 15-person 200-target experiment. See README.md before training."""
import argparse, importlib, json, os, platform, shutil, subprocess, sys, time
from pathlib import Path
sys.dont_write_bytecode=True
if sys.version_info<(3,11):
    sys.exit("请换用 Python 3.11 或更高版本。DGX 训练使用 3.12。")
from metrics import ROOT, grade, check_package, sha
SRC=ROOT/'src'
UP=SRC/'base/upstream'
DIRS="""logic/cache direction/cache direction/dev direction/history direction/weights
rate/weights rate/cache rate/dev rate/final core/dev core/cache core/final core/weights
spatial/cache spatial/weights spatial/locks spatial/pred stop/cache stop/models stop/locks
final/locks final/signals scores""".split()

def plan(pilot=False):
    for s in range(1,2 if pilot else 16):
        for name in ('raw','base','inputs'):
            yield name,s
    if pilot:return
    for name in ('stage1','stage2','donor','local','setup_models','template','duel','ctx',
                 'spatial','ext','person','cross','race','branch','rec','teacher','dual','sensor','value','test'):
        count=15 if name in ('local','template','spatial','ext','person','dual','sensor','test') else (5 if name=='value' else 1)
        for s in range(1,count+1):yield name,s

def doctor(work):
    print(platform.platform(),platform.machine(),sys.version.split()[0],sys.executable)
    if sys.platform!='linux':raise RuntimeError('重训需要 Linux + NVIDIA CUDA。仅复算请用 verify。')
    os.environ.setdefault('OMP_NUM_THREADS','1')
    for key in ('numpy','scipy','pandas','h5py','torch'):
        mod=importlib.import_module(key)
        print(key,mod.__version__)
    import torch
    if not torch.cuda.is_available():raise RuntimeError('没有可用的 CUDA 设备，请检查 nvidia-smi 和 PyTorch 构建。')
    x=torch.ones((8,8),device='cuda')
    assert float((x@x)[0,0])==8
    active=next(p for p in (work,*work.parents) if p.exists())
    free=shutil.disk_usage(active).free/2**30
    print('CUDA',torch.version.cuda,torch.cuda.get_device_name(0),'  工作盘可用 %.1f GiB'%free)
    if free<150:print('提示：全量重训建议预留 150 GiB。pilot 用量小很多。')
    print('PASS 依赖与 CUDA 基本运算正常。')

def data(folder,archive,cache,pilot):
    sys.path.insert(0,str(UP))
    import fetch_data
    if pilot and (folder/'S1.mat').is_file():
        expected=json.loads((UP/'reference/mat_sha256.json').read_text())['S1.mat']
        if sha(folder/'S1.mat')!=expected:raise ValueError('S1.mat 哈希不符，请提供原始离线文件。')
        print('PASS S1.mat')
        return
    missing=[f'S{i}.mat' for i in range(1,16) if not (folder/f'S{i}.mat').is_file()]
    if missing and not archive:
        print('缺少 '+', '.join(missing)+'，将尝试获取作者原始数据。',flush=True)
    try:fetch_data.prepare(folder,cache,archive)
    except (OSError,ValueError,KeyError) as e:
        raise RuntimeError(f'数据准备失败：{e}\n请看 README 的数据准备部分，检查 --data，或用 --archive 指向原始 ZIP。') from e

def run_jobs(work,folder,pilot):
    import fcntl
    work.mkdir(parents=True,exist_ok=True)
    with (work/'run.lock').open('a') as fp:
        try:fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('此目录已有训练进程。')
        code=work/'code'
        record=work/'run.json'
        sig={'source':sha(SRC/'SOURCE.json'),'entry':sha(ROOT/'run.py'),'data':str(folder)}
        if not record.exists():
            if any(f.name!='run.lock' for f in work.iterdir()):raise RuntimeError('请选择空的 --work 目录。')
            shutil.copytree(SRC,code,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
            record.write_text(json.dumps(sig),encoding='utf8')
        if json.loads(record.read_text())!=sig or sha(code/'SOURCE.json')!=sig['source']:
            raise RuntimeError('代码或数据目录与首次运行不一致，请另选 --work。')
        for f,digest in json.loads((SRC/'SOURCE.json').read_text()).items():
            if sha(code/f)!=digest:raise RuntimeError('工作副本文件已变化，请另选 --work：'+f)
        for d in DIRS:(code/d).mkdir(parents=True,exist_ok=True)
        for d in ('logs','done'):(work/d).mkdir(exist_ok=True)
        jobs=list(plan(pilot))
        env=dict(os.environ,MING_OFFLINE=str(folder),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                 BLIS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_WAIT_POLICY='PASSIVE',PYTHONDONTWRITEBYTECODE='1',
                 PYTHONHASHSEED='0',PYTHONOPTIMIZE='0',PYTHONNOUSERSITE='1')
        for j,(name,s) in enumerate(jobs,1):
            task=f'{j:03}_{name}_{s:02}'
            done=work/'done'/(task+'.ok')
            if done.exists():
                print('跳过已完成任务',task,flush=True)
                continue
            sub=('spatial' if name in ('spatial','ext') else
                 'stop' if name in ('person','cross','race','branch','rec','teacher','dual','sensor','value','test') else '.')
            log=work/'logs'/(task+'.log')
            print(f'[{j}/{len(jobs)}] {task}  {log}',flush=True)
            start=time.monotonic()
            with log.open('ab') as fp_log:
                proc=subprocess.run([sys.executable,'-B','-u',str(code/'worker.py'),name,str(s)],cwd=code/sub,
                                    env=env,stdout=fp_log,stderr=subprocess.STDOUT)
            if proc.returncode:
                print('\n'.join(log.read_text(errors='replace').splitlines()[-18:]))
                raise RuntimeError(f'任务 {task} 失败，退出码 {proc.returncode}，日志 {log}')
            done.write_text(f'{time.monotonic()-start:.2f} seconds\n')
    if pilot:print('PASS S1 已生成 25 个窗口、基础校准和特征。未训练跨人模型。')

def main():
    parser=argparse.ArgumentParser(description='SSVEP 200 目标 | 15 人 | 完整校准')
    sub=parser.add_subparsers(dest='cmd',required=True)
    for name,helptext in [('verify','复算随包的决策，无需 GPU'),('plan','查看全量训练顺序'),
                          ('doctor','检查训练环境'),('data','准备原始数据并核验'),
                          ('pilot','运行 S1 前三个任务'),('train','从原始 EEG 训练或续跑，最后评分'),
                          ('score','从新运行的 25 步预测重新评分')]:
        p=sub.add_parser(name,help=helptext)
        if name=='verify':p.add_argument('--out',type=Path,default=Path('check'))
        if name in ('doctor','pilot','train','score'):p.add_argument('--work',type=Path,default=Path('work'))
        if name in ('data','pilot','train'):
            p.add_argument('--data',type=Path,default=Path('data'),help='S1.mat 等所在目录')
            p.add_argument('--archive',type=Path,help='作者原始整包 ZIP')
            p.add_argument('--cache',type=Path,default=Path('download'),help='分块下载目录')
        if name in ('train','score'):p.add_argument('--strict',action='store_true',help='决策差异时退出码为 2')
    args=parser.parse_args()
    check_package()
    if args.cmd=='verify':grade(args.out.resolve());return
    if args.cmd=='plan':
        for j,(task,s) in enumerate(plan(),1):print(f'{j:03}_{task}_{s:02}')
        return
    work=args.work.resolve() if hasattr(args,'work') else None
    if args.cmd in ('doctor','train','pilot'):doctor(work)
    if args.cmd in ('data','train','pilot'):
        folder=args.data.resolve()
        data(folder,args.archive.resolve() if args.archive else None,args.cache.resolve(),args.cmd=='pilot')
    if args.cmd in ('train','pilot'):run_jobs(work,folder,args.cmd=='pilot')
    if args.cmd in ('train','score'):
        exact=grade(work/'report',work)
        if not exact and args.strict:sys.exit(2)
if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:sys.exit('运行中断。可用相同命令续跑。')
    except (OSError,ValueError,RuntimeError,ImportError) as e:sys.exit(f'失败：{e}')
