# 规范结果

本目录保存报告引用的规范结果，均由仓库内脚本生成。重新运行会覆盖同名文件。

| 文件 | 生成命令 | 对应报告 |
|---|---|---|
| `svm_tuning_course.json` | `python src/tune_svm.py --cache results/baseline/teacher_baseline/teacher41.npz --dims 41 --per-group 1000 --refit-cap 100000` | 3.2.4 节课程 SVM 调参 |
| `svm_tuning_course_random.json` | `python src/tune_svm.py --cache results/baseline/teacher_baseline/teacher41.npz --dims 41 --random-82 --select-cap 30000 --refit-cap 0` | 3.2.4 节课程 SVM 随机 8:2 |
| `svm_grid_map.json` | `python src/tune_svm.py --cache results/baseline/teacher_baseline/teacher41.npz --dims 41 --per-group 1000 --grid-only` | 3.2.4 节 $C/\gamma$ 热力图 |
| `svm_grid_lower.json` | `python src/tune_svm.py --cache results/baseline/teacher_baseline/teacher41.npz --dims 41 --per-group 1000 --grid-only --cs 0.001,0.01,0.1,0.3 --gammas 1e-6,1e-5,1e-4` | 3.2.4 节下边界检查 |
| `svm_tuning_random.json` | `python src/tune_svm.py --dims 120 --random-82 --fixed-c 30 --fixed-gamma 0.003 --refit-cap 20000 --compare-logreg --lr-c 0.01` | 3.3.2 节 120 维随机 8:2 对照 |
| `svm_tuning.json` | `python src/tune_svm.py --cache results/features160_all.npz --dims 120 --per-group 800 --refit-cap 20000 --compare-logreg` | 3.3.2 节 120 维分类器对照 |
| `full_protocol.json` | `python src/eval_report_full.py --features 41,120,124,128,132,152` | 表 6、表 9、表 11、表 12 的窗口级数字 |
| `latency_gate_event.json` | `python src/eval_gate_132.py --features 120,124,128,132` | 表 10、表 12 的事件级数字 |
| `gate_event.json` | `python src/eval_gate_132.py --features 132,152` | 132/152 门控对照 |
| `latency_replay.csv/.json` | `python src/latency_replay.py ...` | 表 11 的受控退出时延 |
| `hysteresis_128.json` | `python src/tune_hysteresis.py --features 128` | 静态误报与进入确认扫描 |
| `latency_ablation.md` | 由上述结果整理 | 3.7 节时延消融与取舍 |
| `latency_demo.md` | 现场秒表记录 | 3.7.2 节现场时延 |
| `live_124.json` | `src/live_presence.py` 回放一条日志 | 3.8.3 节的 309 窗/秒 |
| `live_128.json` | `src/live_presence.py` 回放一条日志 | 128 维对照的 316 窗/秒 |
| `live_132.json` | `src/live_presence.py` 回放一条日志 | 132 维对照的 311 窗/秒 |
| `learning_curve_verified.json` | `python src/learning_curve.py --cache results/features160_all.npz --feature-count 120 ...` | 图 9 训练规模曲线 |

`full_protocol.json` 中 41/120/124/128/132/152 分别对应六组特征列。最终部署方案是 `feature_sets.124`，`feature_sets.128` 和 `feature_sets.132` 是更高精度对照。

随机 8:2 使用 `train_test_split(test_size=0.2, random_state=42)`，测试集 453,978 个窗口。
