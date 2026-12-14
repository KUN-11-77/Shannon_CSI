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

## 4. 课程 SVM 参数搜索

课程要求先把 41 维原始特征上的 RBF-SVM 调到最好，再讨论进一步优化。先在课程同口径的 228,920 个窗口上搜索；缓存由 `stage1_teacher_baseline.py` 生成：

```bash
# 首次运行会遍历全部日志并生成 41 维缓存，耗时较长；
# 已有 results/baseline/teacher_baseline/teacher41.npz 时会直接复用。
python stage1_teacher_baseline.py --reuse
python src/tune_svm.py \
  --cache results/baseline/teacher_baseline/teacher41.npz \
  --dims 41 --per-group 1000 --refit-cap 100000 \
  --output results/reference/svm_tuning_course.json
```

`--refit-cap 100000` 表示选参在每组 1000 窗的子集上完成，选定 C/gamma 后用该折约 10 万训练窗口重训。测试窗口始终不抽样。预期五折平均窗口准确率 71.78%、组宏 BA 74.70%。

网格得分热力图的数据由同一段选参过程单独保存：

```bash
python src/tune_svm.py \
  --cache results/baseline/teacher_baseline/teacher41.npz \
  --dims 41 --per-group 1000 --grid-only \
  --output results/reference/svm_grid_map.json
```

下边界检查：把 C 和 gamma 继续往小取，确认最优点不是被网格下界截断：

```bash
python src/tune_svm.py \
  --cache results/baseline/teacher_baseline/teacher41.npz \
  --dims 41 --per-group 1000 --grid-only \
  --cs 0.001,0.01,0.1,0.3 --gammas 1e-6,1e-5,1e-4 \
  --output results/reference/svm_grid_lower.json
```

课程随机 8:2 口径：在训练集内再留验证集选 C/gamma，然后用全部训练窗口重训：

```bash
python src/tune_svm.py \
  --cache results/baseline/teacher_baseline/teacher41.npz \
  --dims 41 --random-82 --select-cap 30000 --refit-cap 0 \
  --output results/reference/svm_tuning_course_random.json
```

120 维上的 SVM 对照：

```bash
python src/tune_svm.py \
  --cache results/features160_all.npz \
  --dims 120 --per-group 800 --refit-cap 20000 --compare-logreg \
  --output results/reference/svm_tuning.json
```

`--refit-cap 20000` 把重训集限制在约 2 万窗口；`--compare-logreg` 在同一训练集上训练逻辑回归，用于报告 3.3.2 节的分类器对照。

同一 2 万训练集上的随机 8:2 对照：

```bash
python src/tune_svm.py \
  --cache results/features160_all.npz \
  --dims 120 --random-82 --fixed-c 30 --fixed-gamma 0.003 \
  --refit-cap 20000 --compare-logreg --lr-c 0.01 \
  --output results/reference/svm_tuning_random.json
```

## 5. 数据集结果

```bash
python src/eval_report_full.py \
  --cache results/features160_all.npz \
  --features 41,120,124,128,132,152 \
  --output results/reference/full_protocol.json
```

预期：

| 特征集 | 按组五折组宏 BA | 随机 8:2 |
|---|---:|---:|
| 41 | 71.13% | 84.37% |
| 120 | 91.50% | 98.64% |
| 124 | 90.99% | 99.03% |
| 128 | 92.69% | 99.42% |
| 132 | 93.79% | 99.63% |
| 152 | 92.07% | 99.71% |

124 维是最终部署方案；128 维和 132 维是更高精度对照。

## 6. 训练规模曲线（可选）

```bash
python src/learning_curve.py \
  --cache results/features160_all.npz \
  --feature-count 120 --model logreg --C 0.01 \
  --sizes 2000,5000,10000,20000,50000,100000,200000,400000,800000,1600000 \
  --output results/reference/learning_curve_verified.json
```

对应报告图 9。全量跑完需要一些时间，可先减小 `--sizes` 做冒烟测试。

## 7. 124 维最终模型和门控

训练最终部署模型（120 维幅度 + 80 帧频谱）：

```bash
python src/train_final.py \
  --cache results/features160_all.npz \
  --columns "0:120,148:152" \
  --model logreg --C 0.01 --train-windows 100000 \
  --output results/final/model124.joblib
```

128 维高精度对照：

```bash
python src/train_final.py \
  --cache results/features160_all.npz \
  --columns "0:120,148:156" \
  --model logreg --C 0.01 --train-windows 100000 \
  --output results/final/model128.joblib
```

132 维最高精度对照：

```bash
python src/train_final.py \
  --cache results/features160_all.npz \
  --columns "0:120,148:160" \
  --model logreg --C 0.01 --train-windows 100000 \
  --output results/final/model132.joblib
```

门控事件评估（报告表 10、表 12）：

```bash
python src/eval_gate_132.py \
  --cache results/features160_all.npz \
  --long-cache results/longwindow_all.npz \
  --features 120,124,128,132 \
  --output results/reference/latency_gate_event.json

python src/eval_gate_132.py \
  --cache results/features160_all.npz \
  --long-cache results/longwindow_all.npz \
  --features 132,152 \
  --output results/reference/gate_event.json
```

`gate_event.json` 保存 132/152 对照；最终方案和时延消融使用 `latency_gate_event.json`。

128 维静态误报对照（最终方案为 124 维，非必需）：

```bash
python src/tune_hysteresis.py --features 128   --enter-counts 8,15,20,25,30   --output results/reference/hysteresis_128.json
```

受控退出回放（报告表 11）：

```bash
python src/latency_replay.py \
  --empty-log "../数据集/发出给高校学生/小会议室场景/小会议室_APSTA间距2米_无人_未加干扰_24G频段_开发板1#_0720_122454.txt" \
  --person-log "../数据集/发出给高校学生/小会议室场景/小会议室_APSTA间距2米_活动人员1_在1.5米外活动_24G频段_开发板1#_0727_135531.txt" \
  --model m124=results/final/model124.joblib \
  --model m128=results/final/model128.joblib \
  --model m132=results/final/model132.joblib \
  --output results/reference/latency_replay.csv
```

## 8. 实时绿色窗口

老师同款绿色 0/1 窗口：

```bash
# 原始基线：41 维
python src/live_teacher_window.py --port /dev/cu.usbmodem11301 \
  --bundle results/final/teacher41_72k.joblib

# 最终方案：124 维 + 周期门控
python src/live_teacher_window.py --port /dev/cu.usbmodem11301 \
  --bundle results/final/model124.joblib --gate

# 最高精度对照：132 维 + 周期门控
python src/live_teacher_window.py --port /dev/cu.usbmodem11301 \
  --bundle results/final/model132.joblib --gate
```

## 9. 报告

```bash
python src/build_report_assets.py
cd report
xelatex main.tex
xelatex main.tex
```

需要 TeX Live，包含 ctex 和 fandol 字体。编译产物是 `report/main.pdf`。

## 10. 口径说明

- P1 全量按组五折：2,269,887 个窗口，按采集组五折，固定 C=0.01。
- P2 全量随机 8:2：同样的窗口，测试集 453,978 个。
- P3 事件回放：按组五折，每折训练 5 万个窗口，步长 3，双阈值 8/15。
- 课程基线复现：课程原来的 228,920 个窗口，41 维 SVM，C=32，gamma=2；随机 8:2 为 90.82%，按组五折为 62.59%。

三类数字不能直接比较。最终方案 124 维的 90.99% 是 P1，99.03% 是 P2，2.57 次/小时是 P3；128 维的 92.69% 是 P1，99.42% 是 P2，1.61 次/小时是 P3。

## 11. 附录 A 的困难场景适配（可选）

附录 A 的时域加权实验不属于最终方案，由固定协议脚本生成：

```bash
python src/hard_case_stage1.py
```

脚本读取 `results/features160_all.npz`，输出 `results/hardcase/stage1_results.json` 和 `benchmark.npz`；报告表 13 的数字由该结果整理。
