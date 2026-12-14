# 66 导联 SSVEP · 个体化目标选择与动态停止

**在 200 个候选指令中，每个人该保留哪些目标，脑电信号积累到什么时候可以做出选择？**

我们用校准数据为每个人挑选目标，融合闪烁区域和区内位置的解码分数，每隔 20 ms 判断是否继续等待。15 人离线回放中，平均准确率为 **96.88%**，平均判别窗为 **106.84 ms**，名义 ITR 为 **579.55 bits/min**。每人每折需 3,400 个标记试次，实际选中 40–160 个目标，平均 79.33 个。

[完整 Benchmark](benchmark/README.md) · [复现实验](REPRODUCE.md) · [逐人成绩](benchmark/results/subjects.csv) · [配对统计](benchmark/results/paired.csv) · [原始数据](https://figshare.com/s/c962d29d7752e27176be)

## 哪种方案更快，取决于每次选择占用的时间

三种方案均用 66 导联、17 块个人校准和相同的动态停止规则。所有指标先按人计算，再对 15 人等权平均。后三列单位均为 bits/min。

| 参与选择的目标 | 准确率 | 平均判别窗 | 500 ms 移视 + 判别窗 | 再计 140 ms 延迟 | 固定 1 秒周期 |
|---|---:|---:|---:|---:|---:|
| 个体化 40–160 个 | 96.88% | 106.84 ms | **579.55** | **470.71** | 351.39 |
| 每区上、下两个，共 80 个 | 96.06% | 124.78 ms | 563.15 | 459.44 | 350.24 |
| 完整 200 个 | 87.83% | 279.36 ms | 484.63 | 409.32 | **371.66** |

当提前停止能让下一次选择提前开始时，个体化方案的名义 ITR 最高。如果采集周期固定为 1 秒，提前停止节省的时间无法用于下一次选择，完整 200 目标的估算值更高。三列都由历史数据离线计算，线上输入速度仍待测量。

## 分开看三项贡献

- **动态停止。** 在完全相同的 21,420 个入选试次上，固定 100 ms 的准确率为 88.00%，名义 ITR 为 497.30 bits/min。动态停止平均多用 6.84 ms，名义 ITR 平均提高 **82.26 bits/min**，15 人均有提高。
- **目标选择。** 每折保留相同数量的目标，换成预定的目标顺序，名义 ITR 为 568.69 bits/min。个体化选择平均提高 **10.86 bits/min**，15 人中 14 人提高。两种菜单包含的指令不同。
- **位置重排。** 关闭这一步时，准确率略高，为 97.25%，平均判别窗也更长，为 114.01 ms。开启后，名义 ITR 提高 **2.82 bits/min**。这项收益来自更早做出选择。

![六项按被试配对的名义 ITR 差值、95% 区间及 Holm 校正 p 值](benchmark/results/contrasts.png)

这些对照在同一批历史数据上补做。校正覆盖[本轮事先列明的六项比较](benchmark/PLAN.md)，不覆盖过去的模型探索。个体化方案每折只对入选指令计分，96.88% 不能解释为固定 200 类准确率。

## 开始复现

使用 64 位 Python 3.11 的独立环境，在项目根目录执行。前两条命令下载代码，最后一条命令直接核验归档结果，无需下载 EEG。

```sh
git clone https://github.com/yuw36719-png/SSVEP-66ch-ITR.git
cd SSVEP-66ch-ITR
python -m pip install -r requirements.txt
python benchmark/analyze.py
```

从原始 EEG 重训、重建全部对照、查看划分及随机种子，请读[复现说明](REPRODUCE.md)。[原版轻量包](https://github.com/yuw36719-png/SSVEP-66ch-ITR/releases/tag/ssvep-itr579-lite-v1.0.0) 保留首次发布的主实验，新增的 Benchmark 和检查脚本在当前 `main` 分支。

## 来源与许可

原始记录由 Gege Ming、Weihua Pei、Sen Tian、Xiaogang Chen、Xiaorong Gao 和 Yijun Wang 提供。[论文](https://doi.org/10.34133/cbsystems.0555) · [作者数据与 MATLAB 代码](https://figshare.com/s/c962d29d7752e27176be) · [数据许可 CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

本仓库提供解码源码、归档预测和[文件校验清单](CHECKSUMS.sha256)。代码采用 [Apache-2.0](LICENSE) 许可。[原始发布提交](https://github.com/yuw36719-png/SSVEP/commit/7076b017381636b3c4654d7b738d78502bc8baea) 与 [旧版下载地址](https://github.com/yuw36719-png/SSVEP/releases/tag/ssvep-itr579-lite-v1.0.0) 保留。固定 200 目标下的偏置九导和混合 21 导研究见 [SSVEP](https://github.com/yuw36719-png/SSVEP)。
