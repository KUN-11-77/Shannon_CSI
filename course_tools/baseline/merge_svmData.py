import os
import argparse

def merge_svm_data_files(in_dir, output_filename="merged_svmData.txt"):
    """
    合并当前目录下所有以'svmData_'开头的文件到一个新文件中
    
    参数:
        output_filename: 合并后的输出文件名
    """
    # 获取当前目录下所有以'svmData_'开头的文件
    # input_files = [f for f in os.listdir(in_dir) 
    #               if os.path.isfile(f) and f.startswith('svmData_')]
    input_files = [f for f in os.listdir(in_dir) 
                   if os.path.isfile(os.path.join(in_dir, f)) and f.startswith('svmData_Pick_')]
    
    if not input_files:
        print("未找到以'svmData_'开头的文件")
        return
    
    print(f"找到 {len(input_files)} 个匹配的文件，开始合并...")
    
    # 按文件名排序（可选）
    # input_files.sort()

    output_path = os.path.join(in_dir, output_filename)
    
    try:
        with open(output_path, 'w', encoding='utf-8') as outfile:
            for filename in input_files:
                print(f"正在处理: {filename}")
                file_path = os.path.join(in_dir, filename)
                with open(file_path, 'r', encoding='utf-8') as infile:
                    # 写入原文件名作为分隔标记（可选）
                    # outfile.write(f"\n\n===== 文件: {filename} =====\n\n")
                    
                    # 写入文件内容
                    outfile.write(infile.read())
                    
        print(f"合并完成！结果已保存到: {output_path}")
        return output_path
        
    except Exception as e:
        print(f"合并过程中出错: {e}")
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Read separate CSI_dataSet files from dir, to merge all files to one file")
    parser.add_argument('-s', '--srcDir', dest='srcDir', action='store', default='.',
                        help="CSI_dataSet files dirtory")

    args = parser.parse_args()
    in_dir = args.srcDir
    merge_svm_data_files(in_dir)
	
	