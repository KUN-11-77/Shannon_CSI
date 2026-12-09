# 课程老师提供的基线脚本

这里保留课程原始基线脚本，供对照和查阅：

- `process_all_logs__24G_len228.py`：课程原始的数据读取、41 维特征和 SVM 训练脚本
- `RT_CSI_parseSVM_display.py`：课程原始实时显示页面
- `merge_svmData.py`、`paint_csi_SVM.py`：配套的数据合并与绘图脚本

这些脚本按课程原始目录结构编写，直接运行可能还需要同目录下的预处理工具。仓库根目录的 `stage1_teacher_baseline.py` 是对同一套基线逻辑的适配版本，支持中文数据目录和按组五折，复现基线成绩请用那个脚本。
