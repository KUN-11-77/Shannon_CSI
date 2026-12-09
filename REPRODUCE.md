# 复现步骤

从 clone 到跑出报告里的主要数字，按下面的顺序执行。命令都在仓库根目录运行。

## 1. 环境

需要 Python 3.9 或更高版本。建议新建虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` 包含课程 `hampel` 包需要的 pandas，以及串口和绘图依赖。

## 2. 数据

数据集不随仓库分发。默认放在仓库父目录：

```
../数据集/发出给高校学生/
├── 公寓场景/
├── 小会议室场景/
└── 穿墙场景/
```

如果放在别处，设置环境变量：

```bash
export CSI_DATASET=/path/to/数据集/发出给高校学生
```

课程预处理工具已经放在 `course_tools/`，不需要再从课程目录拷贝。

## 3. 特征缓存

最终方案只需要两份缓存。

```bash
# 160 列缓存：120 维幅度特征 + 8 列周期性摘要 + 10 维信号质量
# + 10 维跨子载波相关 + 12 维多尺度频谱
# 8 进程约 40 分钟，输出 results/features160_all.npz
python src/extract_extra.py --workers 8

# 1200 帧长时特征，门控使用；约 30–40 分钟
python src/diag_longwindow.py --all-logs --workers 8 --max-frames 0 \
  --every 10 --output results/longwindow_all.npz
```

两份缓存的窗口顺序一一对应。`extract_extra.py` 会校验前 128 列与基础缓存一致；`diag_longwindow.py` 会写出逐日志窗口数。

如果只想先做冒烟测试，加 `--max-logs 2 --max-frames 4000`，确认流程能走通后再跑全量。

## 4. 复现报告数字

### 4.1 全量按组五折和随机 8:2

```bash
python src/eval_report_full.py \
  --cache results/features160_all.npz \
  --features 41,120,132,152 \
  --output results/reference/full_protocol.json
```

预期结果：

| 特征集 | 按组五折组宏 BA | 随机 8:2 准确率 |
|---|---:|---:|
| 41 | 71.13% | 84.37% |
| 120 | 91.50% | 98.64% |
| 132 | 93.79% | 99.63% |
| 152 | 92.07% | 99.71% |

脚本使用 `group_splits(..., seed=42)` 做五折，随机 8:2 使用 `train_test_split(test_size=0.2, random_state=42)`，测试集 453,978 个窗口。每折训练逻辑回归 C=0.01，类别权重平衡。

### 4.2 周期门控事件评估

```bash
python src/eval_gate_132.py \
  --cache results/features160_all.npz \
  --long-cache results/longwindow_all.npz \
  --features 132 \
  --output results/reference/gate_event.json
```

预期结果：

| 指标 | 频谱增强 | 频谱增强 + 门控 |
|---|---:|---:|
| 空房事件/小时 | 0.96 | 1.77 |
| 金属子组事件/小时 | 2.24 | 7.82 |
| 金属组判为有人占比 | 99.9% | 2.4% |
| 人体组判为有人占比 | 92.18% | 92.18% |
| 静态空房事件/小时 | 1.34 | 1.34 |

加上 `--features 132,152` 会同时评估全特征方案，约多花一倍时间。

### 4.3 训练最终模型

```bash
python src/train_final.py \
  --cache results/features160_all.npz \
  --columns "0:120,148:160" \
  --model logreg --C 0.01 --train-windows 100000 \
  --output results/final/model132.joblib
```

预期输出：5.5 KB 模型，133 个参数。训练使用 100,000 个采样窗口，按采集组留出 20% 做分数校准，最后在全部采样窗口上重训。

### 4.4 事件回放和在线检测

```bash
# 事件级回放
python src/event_replay.py --bundle results/final/model132.joblib \
  --cache results/features160_all.npz --stride 3

# 离线回放一条日志
python src/live_presence.py --bundle results/final/model132.joblib \
  --log "../数据集/发出给高校学生/公寓场景/<日志>.txt" --mode balanced

# 串口实时检测
python src/live_presence.py --bundle results/final/model132.joblib \
  --port /dev/tty.usbserial-XXXX --baudrate 921600 --mode balanced
```

macOS 的串口一般是 `/dev/tty.usbserial-*` 或 `/dev/tty.SLAB_USBtoUART`；Windows 是 `COM3` 这类端口。ESP32-C5 波特率用 921600。

## 5. 实时波形

接好路由器和 ESP32-C5 后，先确认系统识别到串口：

```bash
python src/live_waveform.py --list-ports
```

再启动波形：

```bash
python src/live_waveform.py --port /dev/tty.usbserial-XXXX --baudrate 921600
```

加 `--save waveform.png` 可以把当前画面保存成图片；没有硬件时用 `--log` 回放日志也能画。

默认画最近 10 秒、6 个子载波的幅度。加 `--bundle results/final/model132.joblib` 会在标题里同时显示当前存在值和有人/无人状态。

没有硬件时可以用日志回放：

```bash
python src/live_waveform.py \
  --log "../数据集/发出给高校学生/小会议室场景/<日志>.txt"
```

## 6. 报告图表

```bash
python src/build_report_assets.py
cd report
xelatex main.tex
xelatex main.tex
```

需要 TeX Live，包含 ctex 和 fandol 字体。编译产物是 `report/main.pdf`。如果 `xelatex` 不在 PATH，直接用 TeX Live 的完整路径。

## 7. 常见问题

- `ModuleNotFoundError: pandas`：确认虚拟环境已激活，并执行过 `pip install -r requirements.txt`。
- 找不到日志：检查 `CSI_DATASET` 或 `../数据集/发出给高校学生`。
- 内存不足：`features160_all.npz` 约 1.3 GB，加载后占 2 GB 左右；先关掉其他程序，或用 `--max-logs` 做小规模测试。
- 串口没有数据：确认波特率是 921600，ESP32-C5 已上电，日志里能看到 `CSI_DATA`。
- 门控启动慢：需要 1200 帧历史，约 24 秒；标记平滑还要约 18 秒，冷启动约 42 秒后进入稳定状态。
- 结果和报告差 0.01 个百分点：检查是否用了相同的 `random_state=42` 和 `test_size=0.2`；类别权重、C 值也必须一致。

## 8. 口径说明

- P1 全量按组五折：2,269,887 个窗口，按采集组五折，固定 C=0.01。
- P2 全量随机 8:2：同样的窗口，按窗口随机划分，测试集 453,978 个。
- P3 事件回放：按组五折，每折训练 5 万个窗口，步长 3，双阈值 8/15。
- 课程基线复现：课程原来的 228,920 个窗口，41 维 SVM，C=32，gamma=2；随机 8:2 为 90.82%，按组五折为 62.59%。

三类数字不能直接比较。报告里的 93.79% 是 P1，99.63% 是 P2，0.96/1.77 次/小时是 P3。
