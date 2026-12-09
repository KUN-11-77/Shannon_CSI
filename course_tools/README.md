# 课程预处理工具

这里是从课程材料复制过来的 CSI 预处理工具，随仓库一起提供，避免 clone 后还要手动配置外部路径：

- `csi_data_preprocess_class.py`：Hampel 滤波、滑窗、归一化和跳变检测
- `slidingWindow.py`：滑窗实现
- `hampel/`：课程使用的 Hampel 滤波器（依赖 pandas）

`stage1_teacher_baseline.py` 会优先使用本目录；如果本目录被删除，会回退到课程目录 `../操作说明/wifi感知实践操作/3. 特征提取和模型训练/SVM模型/从采集的日志数据提取出SVM数据集__脚本工具`。

如果课程材料更新了这些文件，直接用新版本替换即可。
