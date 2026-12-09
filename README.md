# 基于 WiFi CSI 的人员存在检测

香农综合训练 II：无线技术前沿与应用实践课程项目。

用 ESP32-C5 采集的 2.4 GHz CSI 判断房间里有没有人。工作分四块：先把课程基线的评测口径纠正为按采集组五折，再在 120 维幅度特征上比较支持向量机和逻辑回归；针对金属转动、二堵墙中间房间两个失败场景做时域适配；补充信号质量、跨子载波相关和多尺度频谱特征；最后加一道长时周期规则，专门否决金属转动这类稳定周期干扰。

## 结果

课程基线（41 维 SVM）：随机 8:2 90.82%，按组五折 61.24%。下面的 120/152 维是在同一按组口径上的改进。

| 口径 | 120 维 | 152 维（最终部署模型） |
|---|---:|---:|
| 课程随机 8:2 准确率 | 96.52% | **99.06%** |
| 按采集组五折组宏平衡准确率 | 91.80% | **93.55%** |
| 金属转动误报率（时域适配后） | 2.2% | **0.4%** |
| 二堵墙中间房间检出率（适配后） | 94.0% | **99.5%** |
| 普通场景组宏平衡准确率（适配后） | 96.41% | **98.84%** |
| 金属事件误报（按组留出，周期门控后） | 60.4 次/h | **7.8 次/h（↓87%）** |

最终模型 6.1 KB、153 个参数，在线回放约 325 窗/秒（约 3.1 ms/帧，50 Hz 下余量约 6 倍）。部署时再加一道周期干扰门控，按组留出的金属事件误报降到 7.8 次/小时，19 个人体组的正状态和窗口准确率不变。

事件级：训练内回放 0.96 次误报/小时、有人正状态 98.6%、37/37 份有人日志检出；按组留出 9.15 次/小时、89.9%、19/19。按组留出的误报集中在未见的金属组，周期门控把这一项降到 7.8 次/小时。

## 目录

```
src/             主流程：特征提取、评估、训练、回放、在线演示
report/          LaTeX 源码、编译好的 PDF、图、表
course_tools/    课程预处理工具 + baseline/ 老师原始基线脚本
results/         小体积结果 JSON；baseline/ 是课程基线结果（大文件已排除）
data/            本地原始/中间数据（不入库）
```

主流程依赖的四个共享模块放在仓库根目录：`csi_baseline.py`、`optimize_teacher_stage1.py`、`build_teacher_extended_features.py`、`stage1_teacher_baseline.py`。

## 环境

建议用 Python 3.9 虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

课程提供的 `csi_data_preprocess_class.py`、`slidingWindow.py` 和 `hampel/` 已经放在 `course_tools/`，不需要额外配置；如果删掉了，脚本会回退到 `../操作说明/wifi感知实践操作/...`。

数据集不随仓库分发。默认位置是仓库父目录下的 `数据集/发出给高校学生`：

```
../数据集/发出给高校学生/
├── 公寓场景/
├── 小会议室场景/
└── 穿墙场景/
```

如果数据放在别处，设置环境变量：

```bash
export CSI_DATASET=/path/to/数据集/发出给高校学生
```

## 复现

在仓库根目录执行。首次运行先提取全帧特征，然后训练和评估。8 进程下 120 维和 152 维提取各约 30–40 分钟，相位和长时特征再各约 40 分钟；训练和评估都在几分钟内完成。

```bash
# 120 维基线缓存（128 列，实验取前 120）
python src/extract_full.py --workers 8 --feature-count 128 \
  --output results/features128_all.npz

# 152 维候选缓存（120 维 + E1 + E2a + E2b，共 160 列，训练取 0:120 与 128:160）
python src/extract_extra.py --workers 8

# 按组五折模型筛选
python src/eval_models.py --cache results/features128_4000.npz \
  --feature-count 120 --models logreg \
  --output results/model_screen_120_logreg.json

# 学习曲线
python src/learning_curve.py --cache results/features128_all.npz \
  --feature-count 120 --model logreg --C 0.01 \
  --sizes 2000,10000,100000,400000,1600000 \
  --output results/learning_curve_verified.json

# 训练 152 维部署模型
python src/train_final.py --cache results/features160_all.npz \
  --columns "0:120,128:160" --model logreg --C 0.01 --train-windows 100000 \
  --output results/final/model152.joblib

# 事件级回放
python src/event_replay.py --bundle results/final/model152.joblib \
  --cache results/features160_all.npz --stride 3

# 离线演示（默认开启周期干扰门控；--no-gate 可关闭）
python src/live_presence.py --bundle results/final/model152.joblib \
  --log "../数据集/发出给高校学生/公寓场景/<日志>.txt" --mode balanced

# 周期门控的正式验证：先提长时特征，再跑 5 折事件评估
python src/diag_longwindow.py --all-logs --workers 8 --max-frames 0 \
  --every 10 --output results/longwindow_all.npz
python src/eval_periodic_gate_all.py
```

相位特征提取脚本是 `src/extract_phase.py`，结果缓存 `features_phase_all.npz`；相位与 E1/E2 的消融在 `src/eval_extra.py` 及对应的实验记录里。门控规则和在线特征在 `src/periodic_gate.py`，折叠验证在 `src/eval_periodic_gate_all.py`。

报告在 `report/main.pdf`，源码 `report/main.tex`。

## 已知边界

- 12 小时零静态误触还没有实测，现有空房日志只有 6.23 小时
- 真实 ESP32-C5 串口只做过伪终端回环，没接硬件实测
- 困难场景的 0.4% / 99.5% 是在同批日志的前段训练、后段测试，属于已知环境的时域适配，不是跨房间、跨设备的泛化
- 未见的金属干扰在按组留出的事件级原本是 9.15 次/小时（金属组 60.4 次/小时）；周期门控把它降到 7.8 次/小时，但门控的 0.20–1.5 Hz 频段和试点里的金属转速有关，换设备或转速不一定覆盖
- 周期门控需要约 24 秒的 1200 帧历史才能开始工作；启动阶段仍有金属误报风险

## 说明

仓库不包含原始数据、特征缓存和模型文件（`*.npz`、`*.joblib`、`*.csv` 已在 `.gitignore` 中排除），只保留代码、报告和小体积结果 JSON。按上面的命令可以从原始日志重新生成。
