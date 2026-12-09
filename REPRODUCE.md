# 复现步骤

从 clone 到训练出最终模型、跑出报告里的主要数字，按下面的顺序做。默认在仓库根目录执行。

## 1. 环境

需要 Python 3.9。建议新建虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` 里已经包含课程 `hampel` 包需要的 pandas。

## 2. 数据

数据集不随仓库分发。默认从仓库的父目录找：

```
../数据集/发出给高校学生/
├── 公寓场景/
├── 小会议室场景/
└── 穿墙场景/
```

如果放在别处：

```bash
export CSI_DATASET=/path/to/数据集/发出给高校学生
```

课程预处理工具（`csi_data_preprocess_class.py`、`slidingWindow.py`、`hampel/`）已经放在 `course_tools/`，不需要再从课程目录拷贝。

## 3. 特征缓存

四份缓存分别对应不同实验，按需生成：

```bash
# 120 维基线（128 列，实验取前 120），约 30–40 分钟
python src/extract_full.py --workers 8 --feature-count 128 \
  --output results/features128_all.npz

# 152 维候选（120 + E1 + E2a + E2b，160 列），约 40 分钟
python src/extract_extra.py --workers 8

# 14 维相位特征，约 40 分钟
python src/extract_phase.py --workers 8

# 1200 帧长时特征（周期门控用），约 30–40 分钟
python src/diag_longwindow.py --all-logs --workers 8 --max-frames 0 \
  --every 10 --output results/longwindow_all.npz
```

每份缓存的同名 `.json` 里有窗口数、耗时和逐日志统计。四份缓存的窗口顺序一一对应，脚本会自动校验。

## 4. 训练与评估

```bash
# 课程基线（41 维 SVM），快速冒烟（写到 /tmp，避免覆盖仓库里的完整结果）
python stage1_teacher_baseline.py --max-logs 4 --max-frames 3000 \
  --cache /tmp/teacher41_smoke.npz --output /tmp/teacher_baseline_smoke.json

# 按组五折模型筛选（120 维基线）
# 按组五折模型筛选（120 维基线）
python src/eval_models.py --cache results/features128_4000.npz \
  --feature-count 120 --models logreg \
  --output results/model_screen_120_logreg.json

# 学习曲线
python src/learning_curve.py --cache results/features128_all.npz \
  --feature-count 120 --model logreg --C 0.01 \
  --sizes 2000,10000,100000,400000,1600000 \
  --output results/learning_curve_verified.json

# 152 维最终模型
python src/train_final.py --cache results/features160_all.npz \
  --columns "0:120,128:160" --model logreg --C 0.01 --train-windows 100000 \
  --output results/final/model152.joblib

# E1/E2 特征消融（按组五折 + 困难段）
python src/eval_extra.py

# 相位消融
python src/eval_phase.py

# 困难场景时域适配（生成 0.4%/99.5%/98.84%）
python src/hard_case_stage1.py

# 课程随机 8:2 复核（120 维）
python src/random_split_check.py --cache results/features128_4000.npz \
  --feature-count 120 --windows-per-file 0 --output results/random_split_120_all.json
python src/random_split_check.py --cache results/features128_4000.npz \
  --feature-count 120 --windows-per-file 160 --output results/random_split_120_160.json

# 按组留出事件评估（120 维与 152 维）
python src/fold_event_eval.py --cache results/features128_all.npz \
  --feature-count 120 --train-windows 50000 --enter-quantile 0.999 \
  --exit-quantile 0.99 --enter-count 8 --exit-count 15 \
  --output results/fold_event_eval_strict.json
python src/fold_event_eval.py --cache results/features160_all.npz \
  --columns "0:120,128:160" --feature-count 152 --train-windows 50000 \
  --enter-quantile 0.999 --exit-quantile 0.99 --enter-count 8 --exit-count 15 \
  --output results/fold_event_eval_152.json

# 周期门控的正式 5 折事件评估
python src/eval_periodic_gate_all.py
```

### 3.1 课程协议缓存（可选）

如果要复现课程随机 8:2 的 120 维口径，先生成 4000 帧参考缓存，再切出 128 维子集：

```bash
python build_teacher_extended_features.py --max-frames 4000 --feature-count 120 \
  --output results/baseline/teacher_extended/features120_4000.npz
python stage1_teacher_baseline.py   # 生成 results/baseline/teacher41.npz
python src/make_4000_subset.py \
  --reference results/baseline/teacher_extended/features120_4000.npz \
  --teacher results/baseline/teacher41.npz
```

之后 `src/eval_models.py --cache results/features128_4000.npz` 就可以直接跑。

## 5. 回放与演示

```bash
# 事件级回放
python src/event_replay.py --bundle results/final/model152.joblib \
  --cache results/features160_all.npz --stride 3

# 离线演示（周期门控默认开启）
python src/live_presence.py --bundle results/final/model152.joblib \
  --log "../数据集/发出给高校学生/公寓场景/<日志>.txt" --mode balanced

# 串口实时（需要接开发板）
python src/live_presence.py --bundle results/final/model152.joblib \
  --port /dev/tty.usbserial-XXXX --baudrate 921600 --mode balanced
```

## 6. 报告

```bash
python src/build_report_assets.py   # 从 results/ 的 JSON 重新生成图和表
cd report
xelatex main.tex
xelatex main.tex
```

需要 TeX Live（含 ctex、fandol 字体）。编译产物是 `report/main.pdf`。

## 7. 对照数字

跑完后可对照的主要数字：

- 课程随机 8:2：152 维 99.06%，120 维 96.52%
- 按组五折组宏 BA：152 维 93.55%，120 维 91.80%
- 困难段时域适配后：金属窗口误报 0.4%，中间房间检出 99.5%，普通场景 BA 98.84%
- 周期门控（按组五折事件）：金属事件误报 60.4 → 7.8 次/小时，人体正状态 0.8986 不变

## 常见问题

- `ModuleNotFoundError: pandas`：确认在新虚拟环境里执行过 `pip install -r requirements.txt`
- 找不到日志：检查 `CSI_DATASET` 或 `../数据集/发出给高校学生` 是否存在
- 内存不足：`features160_all.npz` 约 1.2 GB，加载时会占到 2 GB 左右；提取阶段单进程峰值更高
- 提取很慢：先用 `--max-logs 2` 或 `--max-frames 4000` 做冒烟测试，再跑全量
