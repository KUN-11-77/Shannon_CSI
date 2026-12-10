# 复现步骤

从 clone 到跑出报告里的主要数字，按下面的顺序执行。命令都在仓库根目录运行。

## 1. 环境

需要 Python 3.9 或更高版本。建议新建虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

国内网络建议加清华源：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 2. 数据

数据集不随仓库分发。默认放在仓库父目录：

```text
../数据集/发出给高校学生/
├── 公寓场景/
├── 小会议室场景/
└── 穿墙场景/
```

如果放在别处：

```bash
export CSI_DATASET=/path/to/数据集/发出给高校学生
```

课程预处理工具已经在 `course_tools/`，不需要额外拷贝。

## 3. 特征缓存

最终流程只需要两份缓存。

```bash
# 160 列缓存：120 维幅度特征 + 8 列周期性摘要 + 10 维信号质量
# + 10 维跨子载波相关 + 12 维多尺度频谱
# 8 进程约 40 分钟
python src/extract_extra.py --workers 8

# 1200 帧长时特征，门控使用；约 30–40 分钟
python src/diag_longwindow.py --all-logs --workers 8 --max-frames 0 \
  --every 10 --output results/longwindow_all.npz
```

输出：

```text
results/features160_all.npz
results/longwindow_all.npz
```

## 4. 数据集结果

```bash
python src/eval_report_full.py \
  --cache results/features160_all.npz \
  --features 41,120,132,152 \
  --output results/reference/full_protocol.json
```

预期：

| 特征集 | 按组五折组宏 BA | 随机 8:2 |
|---|---:|---:|
| 41 | 71.13% | 84.37% |
| 120 | 91.50% | 98.64% |
| 132 | 93.79% | 99.63% |
| 152 | 92.07% | 99.71% |

## 5. 82 维 varspan 跨域实验

训练：

```bash
python src/train_robust_svm.py \
  --view varspan --model linear --C 0.01 --per-group 5000 \
  --output results/final/model_varspan_linear.joblib
```

留一采集域 LODO 评估：

```bash
python src/eval_lodo_event.py \
  --view varspan --model linear --C 0.01 --per-group 5000 \
  --output results/reference/lodo_varspan.json
```

预期 LODO BA 约 **95.9%**。

## 6. 41 维老师模型 + 时域融合

训练轻量老师模型：

```bash
python src/train_robust_svm.py \
  --view 41 --model rbf --C 32 --gamma 2 --per-group 2500 \
  --output results/final/teacher41_72k.joblib
```

事件级融合评估：

```bash
python src/eval_fusion.py \
  --teacher results/final/teacher41_72k.joblib \
  --cache results/features160_all.npz \
  --windows-per-file 2000 \
  --output results/reference/fusion_event.json
```

预期：

```text
空房状态上升：约 16.4 次/小时
有人覆盖率：约 87.4%
现场坐着/轻活动：100%
离开延迟：约 2.56 秒
```

## 7. 132 维模型和门控

训练：

```bash
python src/train_final.py \
  --cache results/features160_all.npz \
  --columns "0:120,148:160" \
  --model logreg --C 0.01 --train-windows 100000 \
  --output results/final/model132.joblib
```

门控事件评估：

```bash
python src/eval_gate_132.py \
  --cache results/features160_all.npz \
  --long-cache results/longwindow_all.npz \
  --features 132 \
  --output results/reference/gate_event.json
```

## 8. 实时绿色窗口

老师同款绿色 0/1 窗口：

```bash
# 回退版：41 维 + 融合
python src/live_teacher_window.py --port /dev/cu.usbmodem11301 \
  --bundle results/final/teacher41_72k.joblib

# 82 维
python src/live_teacher_window.py --port /dev/cu.usbmodem11301 \
  --bundle results/final/model_varspan_linear.joblib --no-fusion

# 最终方案：132 维
python src/live_teacher_window.py --port /dev/cu.usbmodem11301 \
  --bundle results/final/model132.joblib
```

浏览器版：

```bash
python src/live_web.py --port /dev/cu.usbmodem11301 \
  --bundle results/final/model_varspan_linear.joblib
```

单模型实时检测（不画图）：

```bash
python src/live_fusion.py --port /dev/cu.usbmodem11301 \
  --bundle results/final/teacher41_72k.joblib
```

## 9. 部署要求

```text
距离：约 2 米视距
RSSI：约 -35 ～ -60 dBm
频段：2.4 GHz，20 MHz
天线：高度和方向与采集时一致
环境：视距内不要有金属板、机箱、显示器背板
人员：在路由器和 ESP32 之间活动
```

近距离强信号会让 132 的空房 value 从约 14 抬到 94；这不是阈值问题，是采集几何超出了训练分布。

## 10. 报告

```bash
python src/build_report_assets.py
cd report
xelatex main.tex
xelatex main.tex
```

需要 TeX Live，包含 ctex 和 fandol 字体。编译产物是 `report/main.pdf`。

## 11. 口径说明

- P1 全量按组五折：2,269,887 个窗口，按采集组五折，固定 C=0.01。
- P2 全量随机 8:2：同样的窗口，测试集 453,978 个。
- P3 事件回放：按组五折，每折训练 5 万个窗口，步长 3，双阈值 8/15。
- 课程基线复现：课程原来的 228,920 个窗口，41 维 SVM，C=32，gamma=2；随机 8:2 为 90.82%，按组五折为 62.59%。

三类数字不能直接比较。报告里的 93.79% 是 P1，99.63% 是 P2，0.96/1.77 次/小时是 P3。
