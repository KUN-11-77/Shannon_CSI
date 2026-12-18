# 基于 WiFi CSI 的人员存在检测

香农综合训练 II 课程项目。用 Wi-Fi 路由器和 ESP32-C5 采集 2.4 GHz CSI，判断房间里有没有人。

项目最后保留三个结果：

1. **最终方案**：124 维逻辑回归 + 周期门控，按组五折 90.99%，随机 8:2 99.03%，模型 5.2 KB；受控退出时延 2.28 s，满足离开 ≤3 s。
2. **原始基线**：课程 41 维 SVM，随机 8:2 90.82%，按组五折 62.59%，作为最终方案的对照。
3. **课程 SVM 网格搜索**：41 维 SVM 在课程同口径的 228,920 个窗口上做 20 组 C/gamma 搜索，五折窗口准确率从 62.59% 提高到 71.78%，组宏 BA 为 74.70%。

数据集指标和现场效果不是一回事。

## 数据集结果

全量 2,269,887 个窗口。按组五折以采集组为单位，随机 8:2 以窗口为单位。

| 方案 | 按组五折组宏 BA | 随机 8:2 | 模型大小 |
|---|---:|---:|---:|
| 41 维逻辑回归基线 | 71.13% | 84.37% | 2.6 KB |
| 幅度统计 120 维 | 91.50% | 98.64% | 5.1 KB |
| 低时延 124 维（最终） | 90.99% | 99.03% | 5.2 KB |
| 时延优化 128 维 | 92.69% | 99.42% | 5.3 KB |
| 频谱增强 132 维（上界） | 93.79% | 99.63% | 5.5 KB |
| 全特征 152 维 | 92.07% | 99.71% | 6.1 KB |

## 方法

### 124 维 + 门控（最终方案）

- 120 维幅度统计与时间变化 + 4 维 80 帧频谱
- 逻辑回归，`C=0.01`，5.2 KB、125 参数
- 周期门控抑制金属转动，冷启动约 42 秒
- 128/132 维另加 160/300 帧频谱，精度更高但退出超过 3 s，作为对照

### 41 维原始基线（对照）

- 41 维方差特征，RBF-SVM，`C=32, gamma=2`
- 按课程原始流程做迟滞判决
- 用于和 124 维方案对照

## 仓库结构

```text
src/
  extract_extra.py       原始日志 -> 160 列特征缓存
  diag_longwindow.py     门控用 1200 帧长时特征
  eval_report_full.py    全量按组五折 + 随机 8:2
  eval_gate_132.py       周期门控事件评估（支持 120/124/128/132/152）
  latency_replay.py      空房—有人—空房受控回放，比较退出时延
  tune_hysteresis.py     扫描进入/离开确认次数，分析静态误报与灵敏度
  tune_svm.py            课程 SVM 的 C/gamma 搜索
  train_robust_svm.py    训练 41 维原始 SVM
  train_final.py         训练最终模型（124 维）
  live_teacher_window.py 老师同款绿色 0/1 窗口，可切换模型
  live_compare.py        同一串口流对比多个模型
  calibrate_live.py      本地分数/阈值校准
  live_presence.py       串口/日志检测
course_tools/            课程预处理工具和老师原始基线
results/reference/       报告引用的规范结果 JSON
results/final/           小体积模型元数据；.joblib 不入库
report/                  LaTeX 源码、PDF、图表
demo/                    演示视频
```

共享模块放在仓库根目录：`csi_baseline.py`、`optimize_teacher_stage1.py`、`build_teacher_extended_features.py`、`stage1_teacher_baseline.py`。

## 快速开始

完整步骤见 [REPRODUCE.md](REPRODUCE.md)。

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 数据默认放在 ../数据集/发出给高校学生，也可用 CSI_DATASET 指定
python src/extract_extra.py --workers 8
python src/diag_longwindow.py --all-logs --workers 8 --max-frames 0 \
  --every 10 --output results/longwindow_all.npz
```

训练两个模型：

```bash
# 41 维原始基线模型
python src/train_robust_svm.py --view 41 --model rbf --C 32 --gamma 2 \
  --per-group 2500 --output results/final/teacher41_72k.joblib

# 124 维（最终方案）
python src/train_final.py --cache results/features160_all.npz \
  --columns "0:120,148:152" --model logreg --C 0.01 \
  --train-windows 100000 --output results/final/model124.joblib
```

实时绿色窗口：

```bash
# 原始基线：41 维
python src/live_teacher_window.py --port /dev/cu.usbmodem11301 \
  --bundle results/final/teacher41_72k.joblib

# 124 维 + 门控（最终方案）
python src/live_teacher_window.py --port /dev/cu.usbmodem11301 \
  --bundle results/final/model124.joblib --gate
```

报告在 [report/main.pdf](report/main.pdf)，源码是 [report/main.tex](report/main.tex)。

## 演示视频

[观看/下载第三组演示视频](demo/group3_presence_demo.mp4)（MP4，约 2 分 34 秒，19 MB）。

## 数据与边界

数据不随仓库分发。原始日志、特征缓存、模型文件和现场 CSV 通过 `.gitignore` 排除。

- 金属转动仍会误报，周期门控只能压制已知转速，不是独立留出验证。
