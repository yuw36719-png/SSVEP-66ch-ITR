# 从归档核验到原始 EEG 重训

[返回首页](README.md) · [Benchmark 与统计方法](benchmark/README.md) · [数据指纹](reference/mat_sha256.json) · [逐折菜单](reference/historical_menus.json)

以下命令在当前 `main` 的项目根目录运行。原版 ZIP 可以重训主实验，新增对照需要克隆当前仓库。已克隆的读者可以跳过克隆命令。所有核验都要保持 Python 断言开启。

## 环境

本轮本机使用 **Windows、Python 3.11.15、NumPy 1.26.4、SciPy 1.13.1、pandas 1.5.3、h5py 3.16.0**。CPU 和 CUDA 依赖分别固定在 [requirements.txt](requirements.txt) 和 [requirements-dgx.txt](requirements-dgx.txt)。

```sh
git clone https://github.com/yuw36719-png/SSVEP-66ch-ITR.git
cd SSVEP-66ch-ITR
```

Windows PowerShell 创建环境并核验全部 16 种条件的归档预测。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe benchmark/analyze.py
```

Linux CPU 使用以下命令。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python benchmark/analyze.py
```

下文的 `python` 指刚才的虚拟环境解释器。未激活环境时，Windows 使用 `.\.venv\Scripts\python.exe`，Linux 使用 `.venv/bin/python`。核验会从两个 NPZ 重新计算四份 CSV，同时逐条对照首次发布的 `reference/decisions.csv.gz`。

## 从原始数据重训主实验

```sh
python -Bu run.py --device cpu --workers 2
```

第一次运行自动获取作者约 2.92 GB 的 ZIP，提取约 2.31 GB 的 15 份 MAT，计算约 4.57 GB 的窗口分数。数据和中间结果建议预留至少 12 GB，环境和依赖另计。已有 MAT 时可直接指定目录。

```sh
python -Bu run.py --device cpu --workers 2 --data-dir "../ming/code&data/data/offline"
```

### 数据、断点续跑与验收

[下载器](fetch_data.py) 先核验作者 ZIP 的 SHA-256，再提取 15 份离线 MAT 文件并核对[逐文件指纹](reference/mat_sha256.json)。[训练程序](raw_eeg.py) 重新拟合 25 个时间窗的全局与局部解码器。归档目标清单和预测只在完整回放结束后参与验收。

| 需要做什么 | 在 `run.py` 命令中使用 |
|---|---|
| 只下载并核验 | `--fetch-only` |
| 使用已下载的作者压缩包 | `--archive "路径/code&data.zip"` |
| 使用已有的 `S1.mat` 至 `S15.mat` | `--data-dir "路径/code&data/data/offline"` |
| 指定数据与计算目录 | `--work-dir "路径"`，默认为 `work` |
| 减少校准阶段的内存占用 | `--workers 1` |

中断后重新执行同一条命令即可复用已完成的下载分块和各被试的窗口分数。更换源码或数值环境时请使用新工作目录。运行时请保留 Python 的断言检查，避免使用 `-O`。

完整重训后，查看 `work/<cpu或cuda>/results/verification.json`。程序输出 `PASS` 表示 15 人、270 折、21,420 次预测和 20,761 次命中符合基准，目标清单、试次键、预测与停窗均无差异，且名义 ITR 与归档值 579.5541368 bits/min 相差小于 10⁻⁷。退出码 2 表示重算完成但存在差异。不同数值库或设备可能影响临界试次，可对照同目录下的 `subjects.csv`、`folds.csv` 和 `trials.csv.gz` 定位。

## 重建 Benchmark

完成主实验后使用同一批分数和锁定的每折参数。以下示例按默认 CPU 路径编写。如果自定义了目录，替换 `work/data`、`work/cpu/scores` 和 `work/cpu/results`。每个检查脚本都可单独运行。

```sh
python benchmark/replay.py --scores work/cpu/scores --locks work/cpu/results --out work/controls --workers 3
python benchmark/template.py --data-dir work/data --out work/controls --workers 2
python benchmark/analyze.py --archive work/controls/decisions.npz --template work/controls/template.npz
python benchmark/probe.py --data-dir work/data
python benchmark/probe_calibration.py --scores work/cpu/scores --locks work/cpu/results
```

前两条生成逐试次对照，第三条复算并核对发布表，后两条分别检查原始 EEG 与内层校准。数值环境导致主实验与原始归档存在差异时，应先检查 `verification.json`。如需另外保存核验表，可在第三条后附加 `--write work/controls/tables`，它仍要求主方案与历史逐试次预测一致。

若已有同一实现的 375 个分数文件，可从内层重拟合开始。本轮使用了这种方式。以下命令单独生成新参数和逐折记录，再将上述两处 `--locks` 换成 `work/recalibrated`。文件必须按 `S01/20.npz` 至 `S15/500.npz` 组织，并包含全局、局部、内外层分数和对应拟合权重。

```sh
python -c "from pathlib import Path; import reproduce as r; r.run(Path('work/cpu/scores'), Path('work/recalibrated'), 4)"
```

## 数据预处理和划分

1. [读取器](raw_eeg.py) 校验原始 MAT 的 SHA-256，读取 `data250Hz`，统一到每人 `[18 块, 200 目标, 66 导联, 185 点]`。每一窗只取前 `35 + 窗长毫秒数 / 4` 个采样点，35 点对应 140 ms。双向滤波局限在当前前缀内，不能把名义判别窗当成完整采集时间。
2. [CPU 数值实现](cpu_fit.py) 使用 [五个切比雪夫 I 型子带](operators.py)，下截止频率为 6、14、22、30、38 Hz，上截止频率为 90 Hz。先按每条记录减去起点值，滤波后从索引 15 开始保留特征，构造五阶时延嵌入。全局模型融合五个子带，局部模型利用第一子带的区内位置差异。
3. [外层逐块留一](reproduce.py)。对每一外层折，测试块所在的连续六块中，其余五块用于内层校准，另外十二块用于内层拟合。外层解码使用除测试块以外的全部 17 块。内层利用校准标签拟合风险和位置参数，在测试时仅使用当前及过去的分数。候选菜单、时窗和固定的停止策略见 [模型](model.py)。

本版本由 [`run.py`](run.py) 固定运行 `fine_fused`。[`protocol.json`](protocol.json) 中的 `primary` 保留了早期对照实验的说明。实际回放使用 [`replay()`](reproduce.py) 中的局部分数系数 0.22、位置重排系数 0.8 和停止阈值 0.05。

## 随机性与归档格式

- 物理块按编号划分。原解码和策略搜索使用确定性运算、零初始化和固定阈值，没有随机划分或随机权重初始化。线性代数库、硬件和浮点精度会影响边界试次。
- 补充回放、模板查询重排使用 NumPy `default_rng(20261214 + 100 × 被试编号 + 零基块号)`。预测后的标签置乱从 `default_rng(20261214)` 按被试、块顺序抽取。配对检验枚举全部符号组合，无需抽样种子。
- [decisions.npz](benchmark/results/decisions.npz) 的 `pred` 和 `ticks` 为 `[15,18,15,200]`。第三轴顺序见 `arms`，最后一轴按真实目标排列。0 表示目标未纳入，预测从 1 起算，`ticks × 20` 为毫秒数。`split` 的 0、1、2 分别表示留出、内层拟合和内层校准。[template.npz](benchmark/results/template.npz) 保存独立模板基线的 `[15,18,200]` 预测及训练块。

## 原版 CUDA 运行方式

本轮只在本机运行。原版复现环境为 NVIDIA GB10、Python 3.12 和 PyTorch 2.11.0+cu130。需要兼容的 NVIDIA 驱动。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-dgx.txt
.venv/bin/python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -Bu run.py --device cuda --workers 3
```
