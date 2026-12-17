# 固定 200 目标 SSVEP · 600.75 bits/min 离线名义 ITR

**15 人等权平均 · 66 导联 · 准确率 91.19%（49,242 / 54,000）**

每人每折用 17 轮、3,400 个标记试次校准，留出整轮测试，共 18 折。每次都从全部 200 个目标中选择。

| 每次选择如何计时 | 平均周期 | 15 人平均 ITR |
|:---|---:|---:|
| 500 ms 移视 + 158.23 ms 平均判别窗 | 658.23 ms | **600.75 bits/min** |
| 500 ms 移视 + 298.23 ms 平均 EEG 读取时长 | 798.23 ms | **494.74 bits/min** |

两行使用同一组预测。第二行把判别窗之前读取的 140 ms 也计入周期。两种估算都假设提前停止即可节省时间，均未计入计算、显示和通信开销。**尚无在线拼写实测。**

[**浏览 600.75 源码**](SSVEP200-600.75-lite/) · [复现指南](SSVEP200-600.75-lite/README.md) · [下载 ZIP](https://github.com/yuw36719-png/SSVEP-66ch-ITR/releases/download/ssvep-itr600-lite-v1.0.0/SSVEP200-600.75-lite.zip) · [发布说明与校验值](https://github.com/yuw36719-png/SSVEP-66ch-ITR/releases/tag/ssvep-itr600-lite-v1.0.0) · [579.55 个体化目标版本](https://github.com/yuw36719-png/SSVEP-66ch-ITR/releases/tag/ssvep-itr579-lite-v1.0.0) · [原始数据](https://figshare.com/s/c962d29d7752e27176be)

## 固定 200 目标时，何时值得多看 20 ms？

屏幕上有 40 个闪烁区域，每区的右、下、左、上、中心共享频率和相位。模型既要识别区域，也要分清区内位置。主模型的 4,758 次错误中，4,545 次选对了区域，却选错了位置。

**显式神经符号解码与动态停止。** 解码器每隔 20 ms 更新一次候选，最长判别窗为 500 ms。神经网络估计继续观察后答对的概率和等待时长。判停规则分别计算纠正错答的收益、由对转错的损失和等待成本，再结合校准结果决定是否作答。

### 同一批 54,000 个试次上的配对比较

| 包内版本 | 答对次数 | 准确率 | 平均判别窗 | 名义 ITR（bits/min） |
|:---|---:|---:|---:|---:|
| 对照 `dual` | 49,065 | 90.86% | 157.71 ms | 597.98 |
| 主模型 `primary` | **49,242** | **91.19%** | 158.23 ms | **600.75** |

主模型纠正了 557 次错答，也把 380 次正确答案改错，净增 **177 次正确选择**。平均判别窗增加 0.52 ms，名义 ITR 提高 **2.77 bits/min**。15 人中有 11 人的名义 ITR 上升。

### 评估范围

| 主模型评估范围 | 正确 / 计分试次 | 准确率 | 名义 ITR | 加计 140 ms 后的 ITR |
|:---|---:|---:|---:|---:|
| 全部 15 人，18 折交叉验证 | 49,242 / 54,000 | 91.19% | 600.75 | 494.74 |
| 历史组 S6–S15，18 折交叉验证 | 32,756 / 36,000 | 90.99% | 595.60 | 490.97 |
| 全部 15 人，仅用前 17 轮校准、测试第 18 轮 | 2,666 / 3,000 | 88.87% | 575.66 | 474.54 |

ITR 单位为 bits/min。按 200 类 Wolpaw 公式，用每人的准确率和平均窗长计算个人 ITR，再对人取算术平均。后两行是第一行的子集。18 折交叉验证允许用较晚采集的轮次校准，最后一行单列按采集顺序测试的结果。

S1–S5 参与方法开发，S6–S15 的记录也曾用于此前研究。这些数字描述历史数据上的离线表现，对新被试的泛化能力仍需独立验证。

## 复算 600.75

[运行入口](SSVEP200-600.75-lite/run.py) · [训练与推理源码](SSVEP200-600.75-lite/src/) · [判停规则](SSVEP200-600.75-lite/src/final/policy17.py) · [固定参数](SSVEP200-600.75-lite/src/settings.json) · [ITR 计算](SSVEP200-600.75-lite/metrics.py)

使用 Python 3.11 或更高版本。以下命令会克隆仓库并复算结果。已有最新 `main` 分支时，在仓库根目录进入 `SSVEP200-600.75-lite/`，再运行最后一行。

```sh
git clone https://github.com/yuw36719-png/SSVEP-66ch-ITR.git
cd SSVEP-66ch-ITR/SSVEP200-600.75-lite
python run.py verify
```

[600.75 目录](SSVEP200-600.75-lite/) 包含原始发布包的全部文件。也可以直接下载 [ZIP](https://github.com/yuw36719-png/SSVEP-66ch-ITR/releases/download/ssvep-itr600-lite-v1.0.0/SSVEP200-600.75-lite.zip)，解压后进入 `SSVEP200-600.75-lite/` 运行 `python run.py verify`。

**预期结果**为 49,242 / 54,000 次正确、91.1889% 准确率和 600.754866 bits/min 名义 ITR。`verify` 使用 Python 标准库复算已保存的逐试次决策，无需原始 EEG 或 GPU。运行后查看 `check/summary.csv`（分组统计）、`check/comparison.csv`（逐人差值）及 `check/trials.csv`（逐次预测和停止时刻）。

从原始 EEG 开始，请按[复现指南](SSVEP200-600.75-lite/README.md#install)准备 Linux、NVIDIA CUDA 和 15 份 MAT 文件，再按[训练说明](SSVEP200-600.75-lite/README.md#train)运行 `python run.py train --strict`。打包时的测试范围见[验证记录](SSVEP200-600.75-lite/README.md#scope)。

> **两个版本各有一个运行入口。** 固定 200 目标的 600.75 使用 [`SSVEP200-600.75-lite/run.py`](SSVEP200-600.75-lite/run.py)。个体化菜单的 579.55 继续使用[根目录 `run.py`](run.py) 和 [`benchmark/`](benchmark/)。首次发布 600.75 时的 GitHub 自动源码归档早于本次源码入库，请使用当前 `main` 分支或上方的专用 ZIP。

---

## 历史版本 · 个体化目标选择与动态停止（579.55 bits/min）

个体化方案按每人的校准数据，从 200 个候选目标中保留 40–160 个，平均 79.33 个。该方案只对入选的 21,420 个试次计分。它与上方固定 200 目标的主模型在指令集和解码方法上均有差异，两者的 ITR 差值无法单独衡量算法改进。

[历史版 Benchmark](benchmark/README.md) · [重训说明](REPRODUCE.md) · [逐人成绩](benchmark/results/subjects.csv) · [配对统计](benchmark/results/paired.csv) · [579.55 轻量复现包](https://github.com/yuw36719-png/SSVEP-66ch-ITR/releases/tag/ssvep-itr579-lite-v1.0.0)

### 历史版的三种目标菜单

以下三行均使用历史版融合模型、66 导联、17 轮个人校准和相同的动态停止规则。后三列为 15 人等权平均 ITR，单位为 bits/min。

| 参与选择的目标 | 准确率 | 平均判别窗 | 500 ms 移视 + 判别窗 | 再计 140 ms 延迟 | 固定 1 秒周期 |
|---|---:|---:|---:|---:|---:|
| 个体化 40–160 个 | 96.88% | 106.84 ms | **579.55** | **470.71** | 351.39 |
| 每区上、下两个，共 80 个 | 96.06% | 124.78 ms | 563.15 | 459.44 | 350.24 |
| 完整 200 个 | 87.83% | 279.36 ms | 484.63 | 409.32 | **371.66** |

在这三种历史方案中，若节省的时间能用于下一次选择，个体化方案的名义 ITR 最高。若选择周期固定为 1 秒，保留全部 200 个目标的估算值最高。

### 历史版的三项消融

- **动态停止。** 在完全相同的 21,420 个入选试次上，固定 100 ms 的准确率为 88.00%，名义 ITR 为 497.30 bits/min。动态停止平均多用 6.84 ms，名义 ITR 平均提高 **82.26 bits/min**，15 人均有提高。
- **目标选择。** 每折保留相同数量的目标，换成预定的目标顺序，名义 ITR 为 568.69 bits/min。个体化选择平均提高 **10.86 bits/min**，15 人中 14 人提高。两种菜单包含的指令不同。
- **位置重排。** 关闭这一步时，准确率略高，为 97.25%，平均判别窗也更长，为 114.01 ms。开启后，名义 ITR 提高 **2.82 bits/min**。这项收益来自更早做出选择。

![六项按被试配对的名义 ITR 差值、95% 区间及 Holm 校正 p 值](benchmark/results/contrasts.png)

这些对照在同一批历史数据上补做。校正覆盖[本轮事先列明的六项比较](benchmark/PLAN.md)，不覆盖过去的模型探索。个体化方案每折只对入选指令计分，96.88% 不能解释为固定 200 类准确率。

### 复算 579.55

使用 64 位 Python 3.11 独立环境，运行以下命令核验归档预测，无需下载 EEG。

```sh
git clone https://github.com/yuw36719-png/SSVEP-66ch-ITR.git
cd SSVEP-66ch-ITR
python -m pip install -r requirements.txt
python benchmark/analyze.py
```

原始 EEG 重训、对照实验、数据划分及随机种子见[历史版复现说明](REPRODUCE.md)。

## 来源与许可

原始记录由 Gege Ming、Weihua Pei、Sen Tian、Xiaogang Chen、Xiaorong Gao 和 Yijun Wang 提供。[论文](https://doi.org/10.34133/cbsystems.0555) · [作者数据与 MATLAB 代码](https://figshare.com/s/c962d29d7752e27176be) · [数据许可 CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

本仓库提供解码源码、归档预测和[文件校验清单](CHECKSUMS.sha256)。代码采用 [Apache-2.0](LICENSE) 许可。[原始发布提交](https://github.com/yuw36719-png/SSVEP/commit/7076b017381636b3c4654d7b738d78502bc8baea) 与 [旧版下载地址](https://github.com/yuw36719-png/SSVEP/releases/tag/ssvep-itr579-lite-v1.0.0) 保留。固定 200 目标下的偏置九导和混合 21 导研究见 [SSVEP](https://github.com/yuw36719-png/SSVEP)。
