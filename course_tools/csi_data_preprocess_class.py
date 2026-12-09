
import sys
import os
import time
from datetime import datetime
import numpy as np
from slidingWindow import SlidingWindow
from hampel import hampel
import pandas as pd
import glob
from scipy import stats
from scipy.fft import fft
from scipy import signal


def scale_feats(list_arr):
    max_val = max(list_arr)
    min_val = min(list_arr)
    val_width = max_val-min_val
    normal_data = [(item - min_val)/val_width for item in list_arr ]
    return normal_data

def scale_feats_axis0(block):
    # max_val = np.max(block,axis=0)
    # min_val = np.min(block,axis=0)
    # # val_width = max_val-min_val
    # # val_width = val_width/2
    avg_val = np.mean(block,axis=0)

    # # 判断 val_width（NumPy 数组）中是否有元素为 0
    # # 使用 np.any() 检测是否存在零值，避免后续除零错误
    # if np.any(val_width == 0):
    #     # 若存在零值，将其替换为一个极小的正数（例如 1e-10），保留其他元素不变
    #     val_width = np.where(val_width == 0, 1e-10, val_width)
    #     val_width = 1
    #     print("scale_feats_axis0 val_width is 0")
    #     print(block)
    # scaled_data = (block- min_val)/val_width
    scaled_data = block / avg_val
    return scaled_data


# def extract_frequency_features(window_data):
#     """
#     提取频域特征（对每列做 FFT）
#     返回：FFT 幅度均值、FFT 幅度方差、主频位置、主频幅度、频谱熵
#     """
#     features = []
    
#     for col in range(window_data.shape[1]):
#         col_data = window_data[:, col]
        
#         # 均值
#         mean = np.mean(col_data)
#         col_data -= mean
#         # 计算 FFT
#         fft_result = fft(col_data)
#         fft_magnitude = np.abs(fft_result)
        
#         # FFT 幅度均值
#         fft_mean = np.mean(fft_magnitude)
#         # FFT 幅度方差
#         fft_var = np.var(fft_magnitude)
#         # 主频位置（最大 FFT 系数的位置，归一化）
#         max_idx = np.argmax(fft_magnitude)
#         max_freq_idx = max_idx / len(fft_magnitude)  # 归一化到 [0, 0.5]
#         # 主频幅度
#         max_magnitude = np.max(fft_magnitude)
#         # 频谱熵
#         fft_normalized = fft_magnitude / (np.sum(fft_magnitude) + 1e-10)
#         spectral_entropy = -np.sum(fft_normalized * np.log(fft_normalized + 1e-10))
        
#         features.extend([fft_mean, fft_var, max_freq_idx, max_magnitude, spectral_entropy])
    
#     return features


def extract_statistics_features(window_data):
    """
    提取统计特征（每列40个子载波）
    返回：均值、方差、标准差、最大值、最小值、峰值因子、偏度、峰度
    """
    features = []
    peak_factor_list = []
    std_list = []
    volati_list = []
    
    for col in range(window_data.shape[1]):
        col_data = window_data[:, col]
        
        # 均值
        mean = np.mean(col_data)
        # # 方差
        # var = np.var(col_data)
        # 标准差
        # std = np.std(col_data, ddof=0, axis=0)
        std = np.std(col_data, ddof=0)
        # 最大值
        max_val = np.max(col_data)
        # 最小值
        min_val = np.min(col_data)
        # 峰值因子（峰值/均方根值）
        rms = np.sqrt(np.mean(col_data**2))
        peak_factor = max_val / rms if rms > 0 else 0
        # # 偏度
        # skewness = stats.skew(col_data)
        # # 峰度（超额峰度）
        # kurtosis = stats.kurtosis(col_data)
        
        # max_val = np.max(col_data)
        # min_val = np.min(col_data)
        val_width = max_val-min_val
        # val_width = val_width/2
        # avg_val = np.mean(col_data)
        # 波动率 
        # volati = val_width/avg_val
        volati = val_width/mean

        # features.extend([mean, var, std, max_val, min_val, peak_factor, skewness, kurtosis])
        # features.extend([peak_factor, std, volati])
        peak_factor_list.extend([peak_factor])
        std_list.extend([std])
        volati_list.extend([volati])
    
    # 计算均值
    peak_factor_mean = np.mean(peak_factor_list)
    std_mean = np.mean(std_list)
    volati_mean = np.mean(volati_list)
    features.extend([peak_factor_mean, std_mean, volati_mean])
    return features


def extract_jmp_features(window_data):
    """
    提取统计特征（按子载波维度）
    返回： 
    """
    features = []
    
    print("extract_jmp_features()  window_data.shape[1]: ", window_data.shape[1])
    for col in range(window_data.shape[1]):
        col_data = window_data[:, col]
        
        # 均值
        mean = np.mean(col_data)
        # # 方差
        # var = np.var(col_data)
        # # 标准差
        # std = np.std(col_data)
        # 最大值
        max_val = np.max(col_data)
        # 最小值
        min_val = np.min(col_data)
        # 峰值因子（峰值/均方根值）
        rms = np.sqrt(np.mean(col_data**2))
        peak_factor = max_val / rms if rms > 0 else 0
        # # 偏度
        # skewness = stats.skew(col_data)
        # # 峰度（超额峰度）
        # kurtosis = stats.kurtosis(col_data)
        
        # features.extend([mean, var, std, max_val, min_val, peak_factor, skewness, kurtosis])
        features.extend([peak_factor])
    
    return features



# def is_all_zero(lst):
#     return all(x == 0.0 for x in lst)

def is_all_zero(lst):
    for  x in lst:
        if x != 0.0:
            return False
    return True

class DataPreprocess:
    def __init__(self,csi_len, filter_wind_size=40, feat_seq_len=30):
        # self.length=histroy_len
        self.csi_subcarrier_num = csi_len
        self.filter_wind_size = filter_wind_size
        self.feat_seq_size = feat_seq_len
        self.filter_pool_len =0  # 滤波队列中的元素个数   
        self.filter_pool = np.empty( [filter_wind_size+1,csi_len])  # 用于存储历史输入的列表   filter_mod_pool 
        self.sw = SlidingWindow(self.feat_seq_size, self.csi_subcarrier_num)
        self.var_sw = SlidingWindow(self.feat_seq_size, self.csi_subcarrier_num)

        # ============= 打开以下代码， 可用于调试输出 滤波后数据 ==============
        time_str = time.strftime('_%m%d_%H%M%S',time.localtime())
        filter_ampl_file="filted_ampl_log"+time_str+".csv"
        self.filted_ampl_fd=open(filter_ampl_file,'a')
        # ============= end of 打开以下代码， 可用于调试输出 滤波后数据 ==============
    
    def hampel_filter_serizl__lenAdapt(self,mod_list, filter_sigma=1.5) -> list:
        if len(mod_list) < 20:
            print(" input csi len err, is " , len(mod_list))
            return []

        if self.filter_pool_len < (self.filter_wind_size+1):  #41:
            self.filter_pool[self.filter_pool_len, :] = mod_list
            self.filter_pool_len += 1
            out_mod = []
        else:
            self.filter_pool[:-1, :] = self.filter_pool[1:, :]
            self.filter_pool[-1, :] = mod_list

            out_mod = np.zeros(self.csi_subcarrier_num)
            for i in range(0, self.csi_subcarrier_num):
                raw_data = self.filter_pool[:, i]
                # print(f"\n \tinput {i} hampel raw data: {raw_data} ")
                filter_rst = hampel(raw_data, window_size=self.filter_wind_size, n_sigma=filter_sigma)
                # print(f"\tout hampel result: \n filtered_data: {filter_rst.filtered_data} \n outlier_indices= {filter_rst.outlier_indices} \n "
                #     f"medians= {filter_rst.medians}  median_absolute_deviations= {filter_rst.median_absolute_deviations} thresholds= {filter_rst.thresholds}")

                filter_rst_data = filter_rst.filtered_data.tolist()
                # out_mod[i] = round(filter_rst_data[10], 3)  # round(filter_rst_data[half_window = window_size // 2],3)
                out_mod[i] = filter_rst_data[self.filter_wind_size // 2]
                # print("filtered_data[",i,"] out: ",filter_rst_data[10], out_mod[i] )
            filter_ampl_formatted = ','.join(f'{x:.3f}' for x in out_mod)
            # ============= 打开以下代码， 可用于调试输出 滤波后数据 ==============
            self.filted_ampl_fd.write(filter_ampl_formatted)
            self.filted_ampl_fd.write('\n')
            # ============= end of 打开以下代码， 可用于调试输出 滤波后数据 ==============

        return out_mod

    def data_preprocess(self,data_list):
        # if(len(data_list) < 20):
        if(len(data_list) != self.csi_subcarrier_num):
            print("input len: ", len(data_list), " error")
            return []
        usefull_values=data_list #[2:54]
        filted_values = self.hampel_filter_serizl__lenAdapt(usefull_values,filter_sigma=2.5)
        if len(filted_values)==0 or is_all_zero(filted_values):
            return []
        # print(f'filted_values type: {type(filted_values)}')

        value_block = self.sw.process_input(filted_values.tolist())
        if len(value_block) == 0:
            return []
        # print(f'value_block len({len(value_block)}):  {value_block} ')

        # 如果存在突变数据，则直接返回 
        # 用于解决底层芯片 应增益突变等导致的 输出模长值突变的情况  
        if self.detect_has_jump(value_block, threshold=0.8, axis=0) == True:
            return []

        # value_block = np.array(value_block) 
        # value_block = signal.detrend(value_block, axis=0) # 去处直流分量，会对后面的scale_feats_axis0处理产生影响；  

        # value_list = list(np.array(value_block).flatten())
        # # value_list = [i for sublilst in value_block for i in sublilst]
        # features = scale_feats(value_list)
        # csi_sample = np.array(features)
        # csi_sample = csi_sample.reshape(self.feat_seq_size, len(data_list))
        #  二维数组 沿各子载波方向独立 计算标准化;   
        csi_sample = scale_feats_axis0( np.array(value_block) )
        # csi_sample = signal.detrend(csi_sample, axis=0) # 预留处理随环境单调变化的处理方法, 如果采用时extract_statistics_features中的部分处理需做适配;   

        vari_each_subCarrier = np.var(csi_sample, axis=0)
        # print(f"vari_each_subCarrier(shape={vari_each_subCarrier.shape}): {vari_each_subCarrier}" )
        vari_datas2 = np.var(csi_sample, axis=1)
        # print('vari_datas2: ', vari_datas2)
        newFeat = vari_each_subCarrier.tolist()

        # var_block = self.var_sw.process_input(vari_each_subCarrier.tolist())
        # if len(var_block) == 0:
        #     return []
        # # print("\n var_block: ", var_block)
        # var_vari_each_subCarrier = np.var( np.array(var_block).reshape(self.feat_seq_size, self.csi_subcarrier_num), axis=0)
        # var_vari_each_subCarrier = 100*var_vari_each_subCarrier
        # # print('var_vari_each_subCarrier: ', var_vari_each_subCarrier)

        # newFeat = vari_each_subCarrier.tolist() + var_vari_each_subCarrier.tolist() + vari_datas2.tolist()
        # # newFeat = scale_feats(newFeat)
        # # newFeat.extend(extract_frequency_features( np.array(value_block)))
        # newFeat.extend(extract_frequency_features( csi_sample))
        newFeat.extend(extract_statistics_features(csi_sample))

#  峰值因子（峰值/均方根值） 
#  原始方差/平均值 

        # newFeat = vari_each_subCarrier.tolist()
        # return filted_values.tolist() #   测试分析滤波效果时使用;  
        return newFeat

    def detect_has_jump(self, data_block,threshold=1.0, axis=1):
        """
        检测二维数据中是否存在跳变
        
        参数:
            data: 二维数组 (n行, m列)
            threshold: 跳变阈值，默认10.0
            axis: 检测方向，0表示按列检测，1表示按行检测（默认）
        
        返回:
            jump_positions: 列表，包含跳变的位置 [(行, 列), ...]
            has_jump: 布尔值，是否存在跳变
        """
        data = np.array(data_block, dtype=float)
        jump_positions = []
        
        if axis == 1:  # 按行检测（水平方向）
            for j in range(data.shape[1] - 1):
                sum1 = np.sum(data[:, j])
                sum2 = np.sum(data[:, j+1])
                avg = (sum1 + sum2) / 2
                diff = abs(sum2 - sum1)
                dif_coef = diff / avg
                if dif_coef > threshold:
                    jump_positions.append((0,j,0,j+1,dif_coef))
        else:  # 按列检测（垂直方向）
            for i in range(data.shape[0] - 1):
                sum1 = np.sum(data[i,:])
                sum2 = np.sum(data[i+1,:])
                avg = (sum1 + sum2) / 2
                diff = abs(sum2 - sum1)
                dif_coef = diff / avg
                if dif_coef > threshold:
                    jump_positions.append((i, 0, i+1, 0, dif_coef))
        
        if len(jump_positions) > 0:
            for pos in jump_positions:
                print(f"  行{pos[0]}列{pos[1]} -> 行{pos[2]}列{pos[3]}, 差值比例: {pos[4]:.2f}")
            return True
        else:
            return False



