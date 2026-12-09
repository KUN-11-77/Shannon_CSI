#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
RT_CSI_parseSVM_display.py - CSI 数据实时采集、处理与 SVM 分类显示

功能：
1. 通过串口读取 ESP32 发送的 CSI 数据
2. 解析 CSI 数据并提取模长
3. 对 CSI 数据进行预处理（滤波、滑动窗口、特征提取）
4. 使用 SVM 模型进行人员存在性分类
5. 实时显示分类结果

使用方法：
    py RT_CSI_parseSVM_display.py -p COM15 [--model114 model114_path] [--model228 model228_path]

作者：310640
修改：重构代码结构，提高可读性和可维护性
"""

import os
import sys
import time
import argparse
import serial
import numpy as np
import matplotlib.pyplot as plt
from os import path
from io import StringIO
import csv
import json

from libsvm.svmutil import svm_load_model, svm_predict
from paint_csi_SVM import csi_feature_figure
from csi_data_preprocess_class import DataPreprocess


# ==================== 配置常量 ====================

# 子载波编号说明：
# 28个  1个未用  56个  1个未用  28个 
# 一定不能使用的子载波编号: 0, 28, 85
CSI_STBC_USE_SUBCARRIER_INDICES = [
    1, 3, 7, 9, 13, 15, 19, 21, 25, 27,
    31, 33, 37, 39, 43, 45, 49, 51, 55, 57, 59, 61,
    65, 67, 71, 73, 77, 79, 83, 87, 89, 91, 95, 97, 101, 103, 107, 109
]

CSI_UNSTBC_USE_SUBCARRIER_INDICES = [
    1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31,
    33, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53, 55
]

# 默认配置
DEFAULT_COM_PORT = 'COM15'
DEFAULT_BAUDRATE = 921600
DEFAULT_SLIDING_WINDOW_LEN = 80
DEFAULT_MODEL_LEN114 = 'CSI_len228_VVari_25HzModel.model'
DEFAULT_MODEL_LEN228 = 'CSI_len228_Vari_25HzModel_0706.model'

# 数据列名定义
DATA_COLUMNS_NAMES_C5C6 = [
    'type', 'id', 'mac', 'rssi', 'rate', 'noise_floor', 'fft_gain', 'agc_gain',
    'channel', 'local_timestamp', 'raw_C[0]', 'sig_len', 'rx_state', 'len', 'first_word', 'data'
]

DATA_COLUMNS_NAMES = [
    'type', 'id', 'mac', 'rssi', 'rate', 'sig_mode', 'mcs', 'bandwidth', 'smoothing',
    'not_sounding', 'aggregation', 'stbc', 'fec_coding', 'sgi', 'noise_floor',
    'ampdu_cnt', 'channel', 'secondary_channel', 'local_timestamp', 'ant', 'sig_len',
    'rx_state', 'len', 'first_word', 'data'
]


# ==================== 辅助函数 ====================

def setup_logging():
    """
    设置日志文件目录和文件名
    
    返回:
        tuple: (log_file_fd, csi_ampl_fd, csi_svm_fd) 三个日志文件描述符
    """
    # 确保 log 目录存在
    os.makedirs("log", exist_ok=True)
    
    # 生成带时间戳的日志文件名
    time_str = time.strftime('_%m%d_%H%M%S', time.localtime())
    
    # 创建日志文件
    log_file = os.path.join("log", "csi_log" + time_str + ".txt")
    ampl_file = os.path.join("log", "csi_ampl_log" + time_str + ".txt")
    svm_file = os.path.join("log", "csi_SVM_log" + time_str + ".txt")
    
    print(f"保存 CSI 数据到文件: {log_file}")
    print(f"保存 CSI 振幅数据到文件: {ampl_file}")
    print(f"保存 SVM 输入数据到文件: {svm_file}")
    
    # 打开日志文件（写入模式，如果已存在则删除）
    if os.path.exists(log_file):
        os.remove(log_file)
    
    try:
        log_fd = open(log_file, 'a')
    except IOError as e:
        print(f"打开日志文件失败: {log_file}, 错误: {e}")
        sys.exit(1)
    
    ampl_fd = open(ampl_file, 'a')
    svm_fd = open(svm_file, 'a')
    
    return log_fd, ampl_fd, svm_fd


def parse_args():
    """
    解析命令行参数
    
    返回:
        argparse.Namespace: 解析后的参数对象
    """
    parser = argparse.ArgumentParser(
        description='从串口读取 CSI 数据并进行 SVM 分类显示',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  py RT_CSI_parseSVM_display.py -p COM15
  py RT_CSI_parseSVM_display.py -p COM15 --model114 model114.model --model228 model228.model
        """
    )
    
    parser.add_argument(
        '-p', '--port',
        dest='port',
        action='store',
        required=True,
        help='串口号 (例如: COM15)'
    )
    
    parser.add_argument(
        '--model114',
        dest='model114',
        action='store',
        default=DEFAULT_MODEL_LEN114,
        help=f'SVM 模型文件路径 (len114 数据), 默认: {DEFAULT_MODEL_LEN114}'
    )
    
    parser.add_argument(
        '--model228',
        dest='model228',
        action='store',
        default=DEFAULT_MODEL_LEN228,
        help=f'SVM 模型文件路径 (len228 数据), 默认: {DEFAULT_MODEL_LEN228}'
    )
    
    return parser.parse_args()


def extract_csi_from_line(log_line):
    """
    从 ESP32 发送的日志行中提取 CSI 数据
    
    参数:
        log_line (str): 包含 CSI_DATA 的日志行
        
    返回:
        tuple: (csi_data_len, extracted_csi_list)
            - csi_data_len: CSI 数据长度 (114 或 228)
            - extracted_csi_list: 提取的子载波复数列表，如果失败则为空列表
    """
    # 解析 CSV 格式的日志行
    csv_reader = csv.reader(StringIO(log_line))
    csi_data = next(csv_reader, None)
    
    if csi_data is None:
        print('无法解析日志行')
        return 0, []
    
    # 检查数据长度字段
    try:
        csi_data_len = int(csi_data[-3])
    except (ValueError, IndexError):
        print('无法解析 CSI 数据长度')
        return 0, []
    
    # 解析 JSON 格式的 CSI 原始数据
    try:
        csi_raw_data = json.loads(csi_data[-1])
    except (json.JSONDecodeError, IndexError):
        print('CSI 数据不完整或 JSON 解析失败')
        return 0, []
    
    # 验证数据长度
    if csi_data_len != len(csi_raw_data):
        print(f'CSI 数据长度不匹配: 期望 {csi_data_len}, 实际 {len(csi_raw_data)}')
        return 0, []
    
    # 检查 rx_format (数据格式类型)
    # 注意: 不同的程序可能使用不同的索引
    try:
        rx_format = int(csi_data[9])  # 50Hz csi_recv_router 程序使用索引 9
    except (ValueError, IndexError):
        print('无法解析 rx_format')
        return 0, []
    
    if rx_format != 2:
        print(f'rx_format 不是 2 (实际为 {rx_format})')
        return 0, []
    
    # 提取 CSI 复数数据
    csi_list = []
    for i in range(csi_data_len // 2):
        # 将实部和虚部组合成复数
        # csi_raw_data[i * 2] 是实部, csi_raw_data[i * 2 + 1] 是虚部
        csi_list.append(complex(csi_raw_data[i * 2 + 1], csi_raw_data[i * 2]))
    
    # 根据子载波索引提取有效子载波
    extracted_csi_list = [csi_list[i] for i in CSI_STBC_USE_SUBCARRIER_INDICES]
    
    return csi_data_len, extracted_csi_list


def get_csi_amplitude(csi_list):
    """
    计算 CSI 复数数据的模长（振幅）
    
    参数:
        csi_list (list): CSI 复数列表
        
    返回:
        list: 模长列表
    """
    return np.abs(csi_list)


def normalize_csi_amplitude(ampl_list, div_factor=10):
    """
    归一化 CSI 振幅数据
    
    参数:
        ampl_list (list): 振幅列表
        div_factor (float): 除以的因子（芯片内部有放大）
        
    返回:
        list: 归一化后的振幅列表
    """
    return [x / div_factor for x in ampl_list]


def format_csi_amplitude(ampl_list, precision=3):
    """
    格式化 CSI 振幅数据为字符串（用于日志记录）
    
    参数:
        ampl_list (list): 振幅列表
        precision (int): 小数位数
        
    返回:
        str: 格式化后的字符串
    """
    return ','.join(f'{x:.{precision}f}' for x in ampl_list)


def human_exist_judge(rst_label, exist_st_cnt, cur_judged_state, threshold_high=1, threshold_low=-1):
    """
    基于 SVM 预测结果的人体存在判断（带滞后效应）
    
    参数:
        rst_label (float): SVM 预测结果
        exist_st_cnt (int): 存在状态计数器
        cur_judged_state (int): 当前判断状态 (0: 无人, 1: 有人)
        threshold_high (int): 增加计数的阈值
        threshold_low (int): 减少计数的阈值
        
    返回:
        tuple: (new_state, new_cnt) 新的状态和计数器值
    """
    if rst_label > threshold_high:
        if exist_st_cnt < 3:
            exist_st_cnt += 1
    elif rst_label < threshold_low:
        if exist_st_cnt > 0:
            exist_st_cnt -= 1
    
    if exist_st_cnt > 1:
        cur_judged_state = 1
    elif exist_st_cnt < 1:
        cur_judged_state = 0
    
    return cur_judged_state, exist_st_cnt


# ==================== 类定义 ====================

class SerialManager:
    """
    串口管理类，负责串口的打开、关闭和数据读取
    """
    
    def __init__(self, port, baudrate=DEFAULT_BAUDRATE):
        """
        初始化串口管理器
        
        参数:
            port (str): 串口号
            baudrate (int): 波特率
        """
        self.port = port
        self.baudrate = baudrate
        self.serial = None
    
    def open(self):
        """
        打开串口
        
        返回:
            bool: 是否成功打开
        """
        try:
            self.serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                bytesize=8,
                parity='N',
                stopbits=1
            )
            if self.serial.is_open:
                print(f"成功打开串口 {self.port}")
                return True
            else:
                print(f"打开串口 {self.port} 失败")
                return False
        except serial.SerialException as e:
            print(f"打开串口 {self.port} 失败: {e}")
            return False
    
    def close(self):
        """关闭串口"""
        if self.serial and self.serial.is_open:
            self.serial.close()
            print("串口已关闭")
    
    def read_line(self):
        """
        从串口读取一行数据
        
        返回:
            str: 读取的数据字符串，如果失败则返回空字符串
        """
        if not self.serial or not self.serial.is_open:
            return ''
        
        # try:
        #     data = self.serial.readline()
        #     if not data:
        #         return ''
        #     # 解码并去除前后空白字符
        #     return data.decode('utf-8', errors='ignore').strip()
        # except serial.SerialException as e:
        #     print(f"读取串口数据失败: {e}")
        #     return ''
        
        data = self.serial.readline()
        if not data:
            return ''
        # 解码并去除前后空白字符
        return data.decode('utf-8', errors='ignore').strip()
    
    def is_open(self):
        """检查串口是否打开"""
        return self.serial and self.serial.is_open


class SVMClassifier:
    """
    SVM 分类器类，负责模型加载和预测
    """
    
    def __init__(self, model_path):
        """
        初始化 SVM 分类器
        
        参数:
            model_path (str): 模型文件路径
        """
        self.model_path = model_path
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """加载 SVM 模型"""
        try:
            self.model = svm_load_model(self.model_path)
            print(f"成功加载 SVM 模型: {self.model_path}")
        except Exception as e:
            print(f"加载 SVM 模型失败: {e}")
            raise
    
    def predict(self, features):
        """
        对特征进行预测
        
        参数:
            features (list): 输入特征列表
            
        返回:
            tuple: (label, _, _) 预测结果元组
        """
        if self.model is None:
            print("SVM 模型未加载")
            return [0], [], []
        
        return svm_predict([0], [features], self.model)
    
    def get_model_path(self):
        """获取模型路径"""
        return self.model_path


class CSIPipeline:
    """
    CSI 处理流水线类，协调整个 CSI 数据处理流程
    """
    
    def __init__(self, config):
        """
        初始化 CSI 处理流水线
        
        参数:
            config (argparse.Namespace): 命令行参数配置
        """
        self.config = config
        
        # 初始化串口管理器
        self.serial_manager = SerialManager(
            port=config.port,
            baudrate=DEFAULT_BAUDRATE
        )
        
        # 初始化数据预处理器
        use_subcarrier_num = len(CSI_STBC_USE_SUBCARRIER_INDICES)
        sliding_window_len = DEFAULT_SLIDING_WINDOW_LEN
        
        self.data_process_len114 = DataPreprocess(
            use_subcarrier_num, sliding_window_len, sliding_window_len
        )
        self.data_process_len228 = DataPreprocess(
            use_subcarrier_num, sliding_window_len, sliding_window_len
        )
        
        # 初始化 SVM 分类器
        try:
            self.classifier_len114 = SVMClassifier(config.model114)
            self.classifier_len228 = SVMClassifier(config.model228)
        except Exception as e:
            print(f"初始化分类器失败: {e}")
            raise
        
        # 初始化显示界面
        self.figure = csi_feature_figure()
        
        # 初始化状态变量
        self.exist_st_cnt = 0
        self.cur_judged_state = 0
        
        # 初始化计数器
        self.csi_data_len_114_cnt = 0
        self.csi_data_len_228_cnt = 0
        self.csi_data_len_not_wanted_cnt = 0
        self.model_judge_exist_cnt = 0
        self.model_judge_none_cnt = 0
        
        # 初始化日志文件
        self.log_fd, self.ampl_fd, self.svm_fd = setup_logging()
        
        # 初始化显示标志
        self.fig_show_flag = 0
    
    def process_csi_data(self, csi_data_len, rcv_csi_list):
        """
        处理 CSI 数据（预处理 + 分类）
        
        参数:
            csi_data_len (int): CSI 数据长度
            rcv_csi_list (list): 接收到的 CSI 复数列表
            
        返回:
            tuple: (result, features) 预测结果和特征，如果失败则返回 (None, None)
        """
        # 计算 CSI 振幅
        csi_ampl_list = get_csi_amplitude(rcv_csi_list)
        
        # 归一化振幅数据
        div_list = normalize_csi_amplitude(csi_ampl_list)
        
        # 记录振幅数据到日志
        csi_ampl_formatted = format_csi_amplitude(div_list)
        self.ampl_fd.write(csi_ampl_formatted + '\n')
        
        # 根据数据长度选择对应的预处理器和分类器
        if csi_data_len == 114:
            self.csi_data_len_114_cnt += 1
            new_feat = self.data_process_len114.data_preprocess(csi_ampl_list)
            classifier = self.classifier_len114
        elif csi_data_len == 228:
            self.csi_data_len_228_cnt += 1
            new_feat = self.data_process_len228.data_preprocess(csi_ampl_list)
            classifier = self.classifier_len228
        else:
            self.csi_data_len_not_wanted_cnt += 1
            return None, None
        
        # 检查特征提取结果
        if len(new_feat) == 0:
            return None, None
        
        # 记录 SVM 输入数据
        self.svm_fd.write(','.join(f'{x:.3f}' for x in new_feat) + ',\n')
        
        # 进行 SVM 预测
        rst_label, _, _ = classifier.predict(new_feat)
        
        # 调整预测结果
        if csi_data_len == 114:
            if rst_label[0] > 0:
                rst_label[0] = 0.98
            elif rst_label[0] < 0:
                rst_label[0] = 0.02
        else:  # len228
            if rst_label[0] > 0:
                rst_label[0] = 0.8
            elif rst_label[0] < 0:
                rst_label[0] = 0.2
        
        print(f"SVM result: {rst_label[0]}")
        self.svm_fd.write(f'result: {int(rst_label[0])},\n')
        
        return rst_label[0], new_feat
    
    def update_display(self, result):
        """
        更新显示界面
        
        参数:
            result (float): SVM 预测结果
        """
        self.fig_show_flag += 1
        if self.fig_show_flag > 2:
            self.fig_show_flag = 0
            self.figure.reflash_figure(result)
        
        # 统计分类结果
        if result > 0.5:
            self.model_judge_exist_cnt += 1
        elif result < 0.5:
            self.model_judge_none_cnt += 1
    
    def print_statistics(self):
        """打印统计信息"""
        print(f"\nCSI 数据长度统计:")
        print(f"  len114: {self.csi_data_len_114_cnt}")
        print(f"  len228: {self.csi_data_len_228_cnt}")
        print(f"  其他: {self.csi_data_len_not_wanted_cnt}")
        print(f"\nSVM 分类统计:")
        print(f"  有人: {self.model_judge_exist_cnt}")
        print(f"  无人: {self.model_judge_none_cnt}")
    
    def run(self):
        """
        运行 CSI 处理主循环
        """
        # 打开串口
        if not self.serial_manager.open():
            print("串口打开失败，退出程序")
            return
        
        # 主循环
        try:
            while True:
                start_time = time.time()
                
                # 1. 从串口读取数据
                line = self.serial_manager.read_line()
                if not line:
                    print("读取串口数据失败")
                    continue
                
                # 记录原始日志
                self.log_fd.write(line + '\n')
                self.log_fd.flush()
                
                # 检查是否包含 CSI_DATA
                if 'CSI_DATA' not in line:
                    continue
                
                # 2. 提取 CSI 数据
                csi_data_len, rcv_csi_list = extract_csi_from_line(line)
                if len(rcv_csi_list) == 0:
                    print("未提取到有效的 CSI 数据")
                    continue
                
                # 3. 处理 CSI 数据
                result, _ = self.process_csi_data(csi_data_len, rcv_csi_list)
                if result is None:
                    continue
                
                # 4. 更新显示
                self.update_display(result)
                
                # 打印统计信息
                calc_time = time.time()
                print(f"耗时: {calc_time - start_time:.3f}秒, 总耗时: {time.time() - start_time:.3f}秒")
                print(f"  有人: {self.model_judge_exist_cnt}, 无人: {self.model_judge_none_cnt}")
        
        except KeyboardInterrupt:
            print('\n用户中断程序')
            self.print_statistics()
        
        finally:
            # 清理资源
            self.close()
    
    def close(self):
        """关闭所有资源"""
        print("关闭资源...")
        
        # 关闭显示
        self.figure.finish_flash()
        
        # 关闭日志文件
        self.ampl_fd.close()
        self.svm_fd.close()
        self.log_fd.close()
        
        # 关闭串口
        self.serial_manager.close()


# ==================== 主程序 ====================

def main():
    """主函数"""
    print("=" * 60)
    print("CSI 数据实时采集与 SVM 分类系统")
    print("=" * 60)
    
    # 解析命令行参数
    args = parse_args()
    
    print(f"\n配置信息:")
    print(f"  串口号: {args.port}")
    print(f"  模型114: {args.model114}")
    print(f"  模型228: {args.model228}")
    print(f"  子载波数量: {len(CSI_STBC_USE_SUBCARRIER_INDICES)}")
    print(f"  滑动窗口长度: {DEFAULT_SLIDING_WINDOW_LEN}")
    print()
    
    try:
        # 创建并运行 CSI 处理流水线
        pipeline = CSIPipeline(args)
        pipeline.run()
    except Exception as e:
        print(f"程序运行出错: {e}")
        sys.exit(1)


if __name__ == '__main__':
    if sys.version_info < (3, 6):
        print('Python 版本应该 >= 3.6')
        sys.exit(1)
    
    main()