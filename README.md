# 基于 WiFi CSI 的人员存在检测

香农综合训练 II 课程项目。用 Wi-Fi 路由器和 ESP32-C5 采集 2.4 GHz CSI，判断房间里有没有人。

项目最后得到三个不同层面的结论：

1. **最终方案**：132 维逻辑回归 + 周期门控，按组五折 93.79%，随机 8:2 99.63%，模型 5.5 KB；部署前提是 2 米标准视距。
2. **部署回退**：41 维 SVM + 时域融合，空房误报 0.057%，坐着/轻活动 100%，离开约 2.56 秒回落；几何不确定时更稳。
3. **跨域研究**：82 维 varspan 的 LODO 最高，95.9%，但现场坐着只有 23%，不作为最终部署。

数据集指标和部署效果不是一回事，这三个结论要分开看。

## 数据集结果

全量 2,269,887 个窗口。按组五折以采集组为单位，随机 8:2 以窗口为单位。

| 方案 | 按组五折组宏 BA | 随机 8:2 | 模型大小 |
|---|---:|---:|---:|
| 41 维逻辑回归基线 | 71.13% | 84.37% | 2.6 KB |
| 幅度统计 120 维 | 91.50% | 98.64% | 5.1 KB |
| 频谱增强 132 维 | 93.79% | 99.63% | 5.5 KB |
| 全特征 152 维 | 92.07% | 99.71% | 6.1 KB |
| **82 维 varspan** | **95.2%** | 96.2% | 3.0 KB |

82 维 varspan 的留一采集域 LODO BA 是 **95.9%**，老师 41 维是 79.0%。它只保留：

```text
41 维方差 + 38 维稳健 90–10 跨度 + 3 维汇总
```

去掉频谱、信号质量和周期特征后，跨房间指标反而更好。

## 部署结果

同一台 ESP32-C5、同一路由器、同一串口流，模型阈值固定，不做现场校准。

| 方案 | 空房 | 坐着/轻活动 | 走动 |
|---|---:|---:|---:|
| **132 维，2 米视距** | **空房 value 约 14** | **value 约 65** | **高** |
| 41 维 + 时域融合 | 0.057% | 100% | 100% |
| 82 维 varspan，阈值 92 | 0.041% | 23% | 高 |

132 维是最终方案，前提是 2 米视距；41+融合作为几何不确定时的回退，离开延迟约 2.56 秒。

132 维在 2 米视距下空房 raw 约 -3.9、value 约 14，状态能回到无人；但路由器贴得太近、RSSI 到 -14 dBm 时，空房 raw 会升到 +17、value 94，状态锁死。部署时必须保证 2 米视距和正常增益。

## 方法

### 132 维 + 门控（最终方案）

- 120 维幅度统计与时间变化 + 12 维多尺度频谱
- 逻辑回归，`C=0.01`，5.5 KB、133 参数
- 2 米视距下空房 value 约 14，有人约 65；近距离几何会失效
- 周期门控抑制金属转动，冷启动约 42 秒

### 41 维 + 时域融合（部署回退）

- 41 维方差特征，RBF-SVM，`C=32, gamma=2`
- 快速通道：SVM 自己的迟滞判决
- 慢速通道：最近 10 秒分数的 90% 分位 ≥50 锁存有人；连续 3 秒 <20 清除
- 最终状态 = 快速通道 OR 慢速通道

### 82 维 varspan（跨域研究）

- 41 维方差 + 38 维稳健 90–10 跨度 + 3 维汇总
- 线性 SVM，`C=0.01`，约 3 KB
- 数据集跨域最好，但现场坐着分数低，不能单独作为验收方案

## 仓库结构

```text
src/
  extract_extra.py       原始日志 -> 160 列特征缓存
  diag_longwindow.py     门控用 1200 帧长时特征
  eval_report_full.py    全量按组五折 + 随机 8:2
  eval_gate_132.py       132 维周期门控事件评估
  eval_lodo_event.py     82 维留一采集域评估
  eval_fusion.py         41 维时域融合事件评估
  train_robust_svm.py    训练 41/82 维冻结模型
  train_final.py         训练 132 维模型
  live_teacher_window.py 老师同款绿色 0/1 窗口，可切换模型
  live_fusion.py         41 维 + 时域融合实时检测
  live_compare.py        同一串口流对比多个模型
  live_web.py            浏览器版绿色波形
  live_presence.py       离线回放和串口在线检测
  calibrate_live.py      本地分数/阈值校准
course_tools/            课程预处理工具和老师原始基线
results/reference/       报告引用的规范结果 JSON
results/final/           小体积模型元数据；.joblib 不入库
report/                  LaTeX 源码、PDF、图表
experiments/             一次性实验脚本和草稿（本地保留，不入库）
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

训练三个模型：

```bash
# 41 维老师模型 + 融合（部署）
python src/train_robust_svm.py --view 41 --model rbf --C 32 --gamma 2 \
  --per-group 2500 --output results/final/teacher41_72k.joblib

# 82 维 varspan（跨域研究）
python src/train_robust_svm.py --view varspan --model linear --C 0.01 \
  --per-group 5000 --output results/final/model_varspan_linear.joblib

# 132 维（高精度对照）
python src/train_final.py --cache results/features160_all.npz \
  --columns "0:120,148:160" --model logreg --C 0.01 \
  --train-windows 100000 --output results/final/model132.joblib
```

实时绿色窗口：

```bash
# 回退版：41 维 + 融合
python src/live_teacher_window.py --port /dev/cu.usbmodem11301 \
  --bundle results/final/teacher41_72k.joblib

# 82 维
python src/live_teacher_window.py --port /dev/cu.usbmodem11301 \
  --bundle results/final/model_varspan_linear.joblib --no-fusion

# 132 维
python src/live_teacher_window.py --port /dev/cu.usbmodem11301 \
  --bundle results/final/model132.joblib
```

报告在 [report/main.pdf](report/main.pdf)，源码是 [report/main.tex](report/main.tex)。

## 部署要求

```text
距离：约 2 米视距
RSSI：约 -35 ～ -60 dBm
频段：2.4 GHz，20 MHz
天线：高度和方向与采集时一致
环境：视距内不要有金属板、机箱、显示器背板
人员：在路由器和 ESP32 之间活动
```

不要把路由器和 ESP32 贴在一起。近距离 RSSI 过强会改变 AGC 和多径，132 的空房分数会从 14 抬到 94。

## 数据与边界

数据不随仓库分发。原始日志、特征缓存、模型文件和现场 CSV 通过 `.gitignore` 排除。

- 金属转动仍会误报，周期门控只能压制已知转速，不是独立留出验证。
- 12 小时连续空房未验证；目前有 60 分钟现场空房记录。
- 82 维数据集指标最好，但现场坐着分数低；132 维需要 2 米几何；41+融合是当前最稳部署。
- 数据集 95.9% 和现场效果不能直接互换，报告里已把这一点写成核心结论。
