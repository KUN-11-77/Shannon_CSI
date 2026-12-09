#!/usr/bin/env python3
# -*-coding:utf-8-*-

"""
批量处理CSI日志文件，生成SVM数据集

功能：
1. 从 csi_dataset_log/ 目录检索所有日志文件
2. 提取模长数据到 tmp/ 目录
3. 生成SVM数据集到 dataset/ 目录
4. 合并所有SVM数据到 dataset/merged_svmData.txt
"""

import os
import sys
import csv
import json
import glob
import time
import argparse
import pandas as pd
import numpy as np
from io import StringIO

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from csi_data_preprocess_class import DataPreprocess
from slidingWindow import SlidingWindow
from hampel import hampel
from merge_svmData import merge_svm_data_files

# 配置参数
CSI_VAID_SUBCARRIER_INTERVAL = 1
CSI_DATA_INDEX = 200
CSI_DATA_COLUMNS = 490

DATA_COLUMNS_NAMES_C5C6 = ['type', 'id', 'mac', 'rssi', 'rate', 'noise_floor', 'fft_gain', 'agc_gain', 'channel', 
                            'local_timestamp', 'sig_len', 'rx_state', 'len', 'first_word', 'data']
                            # 'local_timestamp', 'sig_len', 'rx_state', 'raw_C[0]', 'len', 'first_word', 'data']
DATA_COLUMNS_NAMES = ['type', 'id', 'mac', 'rssi', 'rate', 'sig_mode', 'mcs', 'bandwidth', 'smoothing', 'not_sounding', 
                      'aggregation', 'stbc', 'fec_coding', 'sgi', 'noise_floor', 'ampdu_cnt', 'channel', 'secondary_channel',
                      'local_timestamp', 'ant', 'sig_len', 'rx_state', 'len', 'first_word', 'data']

# 全局数据数组
csi_data_array = np.zeros([CSI_DATA_INDEX, CSI_DATA_COLUMNS], dtype=np.float64)
csi_data_phase = np.zeros([CSI_DATA_INDEX, CSI_DATA_COLUMNS], dtype=np.float64)
csi_data_complex = np.zeros([CSI_DATA_INDEX, CSI_DATA_COLUMNS], dtype=np.complex64)
agc_gain_data = np.zeros([CSI_DATA_INDEX], dtype=np.float64)
fft_gain_data = np.zeros([CSI_DATA_INDEX], dtype=np.float64)


#子载波编号：          28            85
#             28个  1个未用  56个  1个未用  28个 
#  一定不能使用的子载波编号: 0 28  85   
CSI_stbc_use_subcarrier_indices = [1,3,  7,9,  13,15,  19,21,  25,27,  31,33,  37,39,  43,45,  49,51,  55,57,59,61,  65,67,  71,73,  77,79,  83,  87,89,91,  95,97,  101,103,  107,109]
# CSI_stbc_use_subcarrier_indices = [1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39,41,43,45,47,49,51,53,55,57,59,61,63,65,67,69,71,73,75,]
CSI_unStbc_use_subcarrier_indices = [1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39,41,43,45,47,49,51,53,55]
# 数据预处理实例
SlidWindow_Len = 80 # 滑动窗口长度 40
use_CSI_subcarrier_num = len(CSI_stbc_use_subcarrier_indices) # 56 #  原56个子载波, 去除第一个子载波 乐鑫硬件可能无效的数据  
print("use_CSI_subcarrier_num: ", use_CSI_subcarrier_num)

def scale_feats(list_arr):
    """特征缩放"""
    max_val = max(list_arr)
    min_val = min(list_arr)
    val_width = max_val - min_val
    normal_data = [(item - min_val) / val_width for item in list_arr]
    return normal_data

def is_all_zero(lst):
    """检查列表是否全为0"""
    for x in lst:
        if x != 0.0:
            return False
    return True


def extract_mod_from_log(log_file_path, tmp_dir):
    """
    从日志文件中提取模长数据
    
    参数:
        log_file_path: 日志文件路径
        tmp_dir: 临时文件目录
    
    返回:
        mod_csv_path: 提取的模长CSV文件路径
    """
    filename = os.path.basename(log_file_path)
    base_name = os.path.splitext(filename)[0]
    
    # 输出文件路径
    mod_csv_path = os.path.join(tmp_dir, f"{base_name}_mod.csv")
    # log_output_path = os.path.join(tmp_dir, f"{base_name}_log.txt")
    
    # 统计计数
    csi_data_len__not_wanted_cnt = 0
    csi_data_len__114_cnt = 0
    csi_data_len__228_cnt = 0
    
    # 打开输出文件
    with open(log_file_path, 'r', encoding='utf-8') as log_file:
        with open(mod_csv_path, 'w', newline='') as mod_csv_file:
            mod_csv_writer = csv.writer(mod_csv_file)
            
            lines = log_file.readlines()
            line_num = 0
            
            while line_num < len(lines):
                strings = lines[line_num]
                line_num += 1
                
                if not strings:
                    break
                    
                # 清理字符串
                strings = strings.lstrip('b\'').rstrip('\\r\\n\'')
                index = strings.find('CSI_DATA')
                if index == -1:
                    continue
                
                # 解析CSI数据
                csv_reader = csv.reader(StringIO(strings))
                csi_data = next(csv_reader)
                
                if len(csi_data) != len(DATA_COLUMNS_NAMES) and len(csi_data) != len(DATA_COLUMNS_NAMES_C5C6):
                    continue
                
                try:
                    csi_raw_data = json.loads(csi_data[-1])
                except json.JSONDecodeError:
                    continue
                    
                csi_data_len = int(csi_data[-3])
                if csi_data_len != len(csi_raw_data):
                    print('csi_data_len is not equal',csi_data_len,len(csi_raw_data))
                    continue
                
                rx_format = int(csi_data[11])   #  原厂csi_recv_router程序是csi_data[11]  
                # rx_format = int(csi_data[9])   # 50Hz csi_recv_router程序是csi_data[9]  
                if rx_format != 2:
                    print('rx_format is not 2')
                    continue
                
                mod_list = []
                
                # 处理114长度的数据
                if csi_data_len == 114:
                    # for i in range(csi_data_len // 2):
                    #     csi_data_complex[-1][i] = complex(csi_raw_data[i * 2 + 1], csi_raw_data[i * 2])
                    #     mod_list.append(np.abs(csi_data_complex[-1][i]))
                    # del mod_list[0]
                    # del mod_list[28]
                    csi_data_len__114_cnt += 1
                    continue
                elif csi_data_len == 228:
                    for i in range(csi_data_len // 2):
                        csi_data_complex[-1][i] = complex(csi_raw_data[i * 2 + 1], csi_raw_data[i * 2])
                        # mod_list.append(np.abs(csi_data_complex[-1][i]) * np.sqrt(2) )
                        mod_list.append(np.abs(csi_data_complex[-1][i]))
                    #del mod_list[0]
                    # del mod_list[28]
                    extracted_mod_list = [mod_list[i] for i in CSI_stbc_use_subcarrier_indices]
                    csi_data_len__228_cnt += 1
                else:
                    csi_data_len__not_wanted_cnt += 1
                    continue
                
                # 除以10（芯片内乘以10）
                dev_list = [x / 10 for x in extracted_mod_list]
                mod_csv_writer.writerow(dev_list)
    
    print(f"  提取完成: {filename}")
    print(f"    114长度数据: {csi_data_len__114_cnt}")
    print(f"    228长度数据: {csi_data_len__228_cnt}")
    print(f"    其他长度数据: {csi_data_len__not_wanted_cnt}")
    
    return mod_csv_path


def sliding_window_to_libsvm(input_file, output_file, label, window_size=40, stride=2):
    """
    将模长数据转换为LIBSVM格式
    
    参数:
        input_file: 输入的模长CSV文件
        output_file: 输出的SVM数据文件
        label: 标签 (+1 或 -1)
        window_size: 窗口大小
        stride: 步长
    """
    with open(input_file, 'r') as f_in, open(output_file, 'w') as f_out:
        lines = f_in.readlines()
        total_lines = len(lines)
        
        if total_lines < window_size:
            raise ValueError(f"输入文件行数不足({total_lines})，无法构成一个完整窗口！需要至少 {window_size} 行")
        
        data_process_obj = DataPreprocess(use_CSI_subcarrier_num, SlidWindow_Len, SlidWindow_Len)
        print(f"数据预处理 将处理 {total_lines} 行数据")
        for line in lines:
            values = line.strip().split(',')
            raw_features = [float(v) for v in values if v]
            
            # 数据预处理
            newFeat = data_process_obj.data_preprocess(raw_features)
            if len(newFeat) == 0:
                continue
            
            # 生成LIBSVM格式行（特征索引从1开始）
            libsvm_line = ' '.join([f"{idx+1}:{val}" for idx, val in enumerate(newFeat)])
            
            # 写入文件
            f_out.write(f"{label} {libsvm_line}\n")

            # # 数据分析时保存 纯svm输入数据  ——  分析，算法研究的开发阶段使用     
            # svm_in_features =','.join([f"{val:.4f}" for idx, val in enumerate(newFeat)])
            # f_out.write(f"{svm_in_features}\n")


def get_label_by_filename(filename):
    """根据文件名获取标签"""
    if "exist" in filename.lower():
        return "+1"
    elif "none" in filename.lower():
        return "-1"
    else:
        print(f"  警告: 文件名 '{filename}' 既不包含'exist'也不包含'none'，默认使用 -1")
        sys.exit(2) # return "-1"


def process_single_log(log_file_path, tmp_dir, dataset_dir):
    """
    处理单个日志文件
    
    参数:
        log_file_path: 日志文件路径
        tmp_dir: 临时文件目录
        dataset_dir: 数据集输出目录
    
    返回:
        svm_file_path: 生成的SVM数据文件路径
    """
    filename = os.path.basename(log_file_path)
    print(f"\n处理文件: {filename}")
    
    # 步骤1: 提取模长
    print("  步骤1: 提取模长数据...")
    mod_csv_path = extract_mod_from_log(log_file_path, tmp_dir)
    
    # 步骤2: 生成SVM数据集
    print("  步骤2: 生成SVM数据集...")
    base_name = os.path.splitext(filename)[0]
    time_str = time.strftime('_%m%d_%H%M%S', time.localtime())
    svm_file_name = f"svmData_Pick_{base_name}_{time_str}.csv"
    svm_file_path = os.path.join(dataset_dir, svm_file_name)
    
    label = get_label_by_filename(filename)
    print(f"  标签: {label}")
    
    sliding_window_to_libsvm(mod_csv_path, svm_file_path, label, 
                            window_size=SlidWindow_Len, stride=2)
    
    print(f"  SVM数据文件: {svm_file_path}")
    
    return svm_file_path

def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='批量处理CSI日志文件，生成SVM数据集')
    parser.add_argument('-s', '--src', dest='src_dir', action='store', 
                        default='csi_dataset_log',
                        help='日志文件源目录 (默认: csi_dataset_log)')
    parser.add_argument('-o', '--output', dest='output_dir', action='store',
                        default='dataset',
                        help='输出目录 (默认: dataset)')
    parser.add_argument('-t', '--tmp', dest='tmp_dir', action='store',
                        default='tmp',
                        help='临时文件目录 (默认: tmp)')
    
    args = parser.parse_args()
    
    # 设置目录路径
    src_dir = args.src_dir
    output_dir = args.output_dir
    tmp_dir = args.tmp_dir
    
    # 创建目录
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(tmp_dir, exist_ok=True)
    
    print("=" * 60)
    print("CSI日志批量处理工具")
    print("=" * 60)
    print(f"源目录: {os.path.abspath(src_dir)}")
    print(f"输出目录: {os.path.abspath(output_dir)}")
    print(f"临时目录: {os.path.abspath(tmp_dir)}")
    print("=" * 60)
    
    # 检查源目录是否存在
    if not os.path.exists(src_dir):
        print(f"错误: 源目录不存在: {src_dir}")
        sys.exit(1)
    
    # 检查是否有日志文件
    log_files = glob.glob(os.path.join(src_dir, "*.txt"))
    if not log_files:
        print(f"错误: 在 {src_dir} 中未找到任何 .txt 日志文件")
        sys.exit(1)
    
    print(f"\n找到 {len(log_files)} 个日志文件\n")
    
    # 处理所有日志文件
    svm_files = []
    for log_file in log_files:
        try:
            svm_file = process_single_log(log_file, tmp_dir, output_dir)
            if svm_file:
                svm_files.append(svm_file)
        except Exception as e:
            print(f"  错误: 处理文件 {log_file} 时出错: {e}")
            continue
    
    if not svm_files:
        print("\n没有成功处理的文件")
        sys.exit(1)
    
    # 合并SVM数据
    print("\n" + "=" * 60)
    print("步骤3: 合并SVM数据")
    print("=" * 60)
    
    # merged_file = merge_svm_data_files(output_dir, "merged_svmData.txt")
    merged_file = merge_svm_data_files(output_dir, "merged_svmData.txt")
    
    
    if merged_file:
        print("\n" + "=" * 60)
        print("处理完成!")
        print("=" * 60)
        print(f"总处理文件数: {len(log_files)}")
        print(f"成功生成SVM文件数: {len(svm_files)}")
        print(f"合并文件: {os.path.abspath(merged_file)}")
        
        # 显示合并文件统计
        with open(merged_file, 'r') as f:
            lines = f.readlines()
            print(f"合并后总行数: {len(lines)}")
    else:
        print("\n合并失败")
        sys.exit(1)


if __name__ == '__main__':
    main()