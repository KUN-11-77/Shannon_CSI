# 基于 WiFi CSI 的人员存在检测

香农综合训练 II 课程项目。用 Wi-Fi 路由器和 ESP32-C5 采集 2.4 GHz CSI，判断房间里有没有人。

最终方案由三部分组成：80 帧 CSI 幅度窗口、132 维特征、带类别权重的 L2 逻辑回归；分类器之后再加一道周期门控，专门否决金属设备转动这类稳定周期干扰。

## 最终结果

所有准确率都在全量 2,269,887 个窗口上重新计算。按组五折以采集组为单位划分，随机 8:2 以窗口为单位划分。

| 方案 | 按组五折组宏 BA | 随机 8:2 准确率 | 模型大小 |
|---|---:|---:|---:|
| 41 维逻辑回归基线 | 71.13% | 84.37% | 2.6 KB |
| 幅度统计 120 维 | 91.50% | 98.64% | 5.1 KB |
| **频谱增强 132 维** | **93.79%** | **99.63%** | **5.5 KB** |
| 全特征 152 维 | 92.07% | 99.71% | 6.1 KB |

最终部署模型是 132 维逻辑回归，133 个参数，5.5 KB。连续回放实测约 311 窗/秒，50 Hz 输入下约有 6 倍余量。

事件级结果来自按组五折连续回放，每折训练 5 万个窗口，步长 3，双阈值 8/15。事件指输出状态从无人变为有人的一次跳变：

| 方案 | 空房事件/小时 | 金属组事件/小时 | 金属组判为有人占比 | 人体组判为有人占比 | 静态空房/小时 |
|---|---:|---:|---:|---:|---:|
| 频谱增强 | 0.96 | 2.24 | 99.9% | 92.18% | 1.34 |
| **频谱增强 + 门控** | **1.77** | **7.82** | **2.4%** | **92.18%** | **1.34** |
| 全特征 | 9.15 | 60.4 | 94.9% | 89.86% | 1.00 |
| 全特征 + 门控 | 1.61 | 7.8 | 1.8% | 89.86% | 1.00 |

132 维主模型在金属组有 99.9% 的时间被判为有人，事件数只有 0.96 次/小时。门控把这一比例压到 2.4%，代价是金属组事件升到 7.82 次/小时，整体空房事件变为 1.77 次/小时。人体和静态空房指标不变。

课程基线复现使用课程原来的 228,920 个窗口：随机 8:2 准确率 90.82%，按组五折 62.59%。这两个数与上面的全量口径不能直接比较。

## 方法

1. 解析 ESP32-C5 日志，取 38 个子载波幅度，做 Hampel 滤波、突发跳变剔除、80 帧滑窗和逐子载波均值归一化。
2. 提取 132 维特征：120 维幅度统计与时间变化，加 12 维多尺度频谱。另尝试过 10 维信号质量和 10 维跨子载波相关，合计 152 维，但按组五折反而下降，最终不采用。
3. 训练逻辑回归，C=0.01，类别权重平衡。分数校准为 0～100 的存在值，再用进入/离开双阈值和 8/15 次迟滞输出状态。
4. 周期门控读取最近 1200 帧幅度，检查主频、分段主频标准差、峰度、自相关峰和排列熵。五项同时满足时把当前窗口的存在值置 0。门控只做否决，不会把无人改成有人。

## 仓库结构

```
src/                 主流程
  extract_extra.py   从原始日志生成 160 列特征缓存
  diag_longwindow.py 生成门控用的 1200 帧长时特征
  eval_report_full.py 复现全量按组五折和随机 8:2
  eval_gate_132.py   复现周期门控事件评估
  train_final.py     训练最终的 132 维模型
  live_presence.py   离线回放和串口在线检测
  live_waveform.py   串口实时波形显示
  event_replay.py    事件级回放
  build_report_assets.py 从结果 JSON 生成报告图表
course_tools/        课程预处理工具和老师原始基线脚本
results/reference/   报告引用的规范结果 JSON
report/              LaTeX 源码、编译好的 PDF、图表
```

`csi_baseline.py`、`optimize_teacher_stage1.py`、`build_teacher_extended_features.py`、`stage1_teacher_baseline.py` 是主流程共享模块，放在仓库根目录。

## 快速开始

### 真实场景部署

如果 132 维模型在当前房间持续输出高分，先运行已训练的优化 SVM 作为现场基线：

```bash
python src/live_svm.py --port /dev/cu.usbmodem11101 \
  --bundle results/final/deploy_svm.joblib \
  --output results/final/live_svm.csv
```

该 SVM 的 120 维特征与 132 维模型的预处理不同，`src/live_svm.py` 保留其训练时的特征次序、子载波选择、缩放和权重。模型文件从同项目的 `wifi_sensing_baseline/artifacts/optimization/deploy_svm.joblib` 复制到 `results/final/`（此目录被 Git 忽略）。默认进入连续 2 次、离开连续 3 次达到阈值；可用 `--enter-count`、`--exit-count` 调节。每次预测约间隔 1/50 秒，窗口本身仍有约 1.6 秒历史，实际响应要用带进出时间点的日志测量。

132 维模型的本地校准使用 `src/calibrate_live.py`，要求分别记录空房和有人活动的原始 `CSI_DATA` 日志。校准脚本不会重新训练模型；空房/有人分数重叠时必须补采并重训。不能把无标签实时串口流当作准确率或进出延迟验收。

完整步骤见 [REPRODUCE.md](REPRODUCE.md)。最短路径：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 数据默认放在 ../数据集/发出给高校学生，也可用 CSI_DATASET 指定
python src/extract_extra.py --workers 8
python src/diag_longwindow.py --all-logs --workers 8 --max-frames 0 \
  --every 10 --output results/longwindow_all.npz

python src/eval_report_full.py
python src/eval_gate_132.py --features 132

python src/train_final.py --cache results/features160_all.npz \
  --columns "0:120,148:160" --model logreg --C 0.01 \
  --train-windows 100000 --output results/final/model132.joblib

python src/live_presence.py --bundle results/final/model132.joblib \
  --log "../数据集/发出给高校学生/公寓场景/<日志>.txt" --mode balanced

python src/live_waveform.py --port /dev/tty.usbserial-XXXX --baudrate 921600
```

报告在 [report/main.pdf](report/main.pdf)，源码是 [report/main.tex](report/main.tex)。

## 数据与边界

数据不随仓库分发。仓库只保留代码、报告和小体积结果 JSON；原始日志、特征缓存和模型文件通过 `.gitignore` 排除。

门控的阈值和金属组评估来自同一个采集组，不是独立留出验证。它说明规则在这组已知干扰上有效，不能说明对未见金属环境泛化。人体和静态空房组的门控前后结果来自其他采集组，可以作为不退化检查。

2 米间距只有 5 组有人日志，按组五折窗口正确率 97.0%–100%，覆盖仍然有限。真实 ESP32-C5 串口联调尚未完成，现有串口路径只做过伪终端回环。
0～100 映射和双阈值来自训练集。换房间或设备后，空房分数可能整体偏高，状态会停在有人；部署前应先用本地空房数据重标定阈值，必要时补采本地空房样本。
现场近距离测试中，132 模型的空房分数明显偏高，而课程 41 维 SVM 在同一布置下仍能回落。现有 132 特征对采集几何和增益变化较敏感，不能把 93.79% 理解为任意房间都能直接部署；验收演示优先用 SVM，132 作为拓展。
