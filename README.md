# 66 导联 SSVEP · 个体化目标选择与动态停止

在 200 个候选目标中，为每位被试选出较容易区分的一组指令，再根据每次脑电信号决定何时输出。可选指令越多，每次选对能传递的信息越多，但也可能需要更长的判别窗。实验用信息传输率（ITR）衡量这两项选择的综合效果。

**15 名被试的平均名义离线 ITR 为 579.55 bits/min**，平均准确率为 **96.88%**，平均判别窗为 **106.84 ms**。每折使用本人 3,400 个标记试次，实际选中 40–160 个目标。成绩只统计当折目标集合内的试次，不能直接当作固定 200 类准确率或在线输入速度。

[下载轻量复现包](https://github.com/yuw36719-png/SSVEP-66ch-ITR/releases/download/ssvep-itr579-lite-v1.0.0/SSVEP-579.55-Repro-Lite-v1.0.0.zip) · [版本与 SHA-256](https://github.com/yuw36719-png/SSVEP-66ch-ITR/releases/tag/ssvep-itr579-lite-v1.0.0) · [成绩表](reference/summary.csv) · [原始数据](https://figshare.com/s/c962d29d7752e27176be)

## 同一批预测，三种计时方式

| 每次选择计入的时间 | 15 人平均离线 ITR |
|---|---:|
| 500 ms 提示与移视 + 该被试的平均判别窗 | **579.55 bits/min** |
| 500 ms 提示与移视 + 140 ms 视觉延迟 + 平均判别窗 | 470.71 bits/min |
| 按采集时的固定 1 秒周期 | 351.39 bits/min |

程序读取判别窗前的 35 个采样点（250 Hz 下为 140 ms）。第一行只计名义判别窗与移视时间。三个值均由历史数据离线回放得到，没有测量在线端到端耗时。ITR 按每名被试实际面对的目标数、错误率和停窗单独计算，再对 15 人等权平均。计算细节见 [`measure()` 和 `summarize()`](reproduce.py)。

## 实验如何划分

1. **留出测试块。** Ming 等人的离线记录包含每人 18 块、每块 200 个目标。每次完整留出 1 块，其余 17 块用于个人校准。15 人共 270 折。
2. **选择目标和停止策略。** 在其余 17 块内，用 12 块拟合、5 块校准。确定策略后，用全部 17 块拟合外层模型。各折平均选中 79.33 个目标，具体编号见 [逐折目标清单](reference/historical_menus.json)。
3. **逐试次决定何时输出。** 从 20 ms 起，每 20 ms 检查一次，最晚在 500 ms 输出。留出块里只有入选目标参与计分。共答对 **20,761 / 21,420** 次。将全部试次合并会让目标较多的被试权重更高，首页的 96.88% 使用每人等权平均。

本版本由 [`run.py`](run.py) 固定运行 `fine_fused`。[`protocol.json`](protocol.json) 中的 `primary` 保留了早期对照实验的说明。实际回放使用 [`replay()`](reproduce.py) 中的局部分数系数 0.22、位置重排系数 0.8 和停止阈值 0.05。

## 开始复现

克隆仓库后进入根目录，或解压轻量包后进入 `personalized-itr579`。两种方式都在能看到 `run.py` 的目录执行命令。轻量包不含原始 EEG，首次完整运行会下载约 2.92 GB。请为数据和中间结果预留至少 12 GB，Python 环境与 CUDA 依赖另计。

```sh
git clone https://github.com/yuw36719-png/SSVEP-66ch-ITR.git
cd SSVEP-66ch-ITR
```

### Windows CPU · 64 位 Python 3.11

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -Bu run.py --device cpu --workers 2
```

### Linux CPU · Python 3.11

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -Bu run.py --device cpu --workers 2
```

### DGX Spark · CUDA

原版复现环境为 NVIDIA GB10、Python 3.12 和 PyTorch 2.11.0+cu130。需要兼容的 NVIDIA 驱动。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-dgx.txt
.venv/bin/python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -Bu run.py --device cuda --workers 3
```

### 只复核归档成绩

安装 CPU 依赖后，也可以先用该环境的 Python 运行以下代码。它直接从 [逐试次预测](reference/decisions.csv.gz) 重算成绩，不下载 EEG，也不重训模型。

```python
from pathlib import Path
import pandas as pd
from reproduce import summarize

out = Path("work/archive-check")
out.mkdir(parents=True, exist_ok=True)
print(summarize(pd.read_csv("reference/decisions.csv.gz"), out))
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

## 来源与许可

原始记录由 Gege Ming、Weihua Pei、Sen Tian、Xiaogang Chen、Xiaorong Gao 和 Yijun Wang 提供。[论文](https://doi.org/10.34133/cbsystems.0555) · [作者数据与 MATLAB 代码](https://figshare.com/s/c962d29d7752e27176be) · [数据许可 CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

本仓库提供解码源码、归档预测和[文件校验清单](CHECKSUMS.sha256)。代码采用 [Apache-2.0](LICENSE) 许可。[原始发布提交](https://github.com/yuw36719-png/SSVEP/commit/7076b017381636b3c4654d7b738d78502bc8baea) 与 [旧版下载地址](https://github.com/yuw36719-png/SSVEP/releases/tag/ssvep-itr579-lite-v1.0.0) 保留。固定 200 目标下的偏置九导和混合 21 导研究见 [SSVEP](https://github.com/yuw36719-png/SSVEP)。
