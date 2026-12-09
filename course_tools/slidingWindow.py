
class SlidingWindow:
    def __init__(self,histroy_len,input_list_len=0):
        self.history = []  # 用于存储历史输入的列表
        self.length=histroy_len
        self.list_len=input_list_len
    
    def process_input(self, input_list):
        """
        处理输入的一维列表，返回相应的二维列表
        
        参数:
            input_list: 长度为52的一维列表
            
        返回:
            二维列表，形状为15×52（前14次输入返回空列表）
        """
        if self.list_len!=0 and len(input_list) != self.list_len:
            raise ValueError("输入列表长度必须为: ", self.list_len)
            
        # 将当前输入添加到历史记录中
        self.history.append(input_list.copy())
        
        # 前14次输入返回空列表
        if len(self.history) < self.length:
            return []
        elif len(self.history) > self.length:
            self.history.pop(0)  # 移除最旧的数据
        
        # 从第15次开始，返回最近的15次输入
        # return self.history[-15:].copy()
        return self.history.copy()

# 使用示例
if __name__ == "__main__":
    sw = SlidingWindow()
    
    # 模拟输入过程
    for i in range(20):  # 模拟20次输入
        # 创建一个示例输入列表（长度为52，内容为i的重复）
        input_data = [i] * 52
        
        # 处理输入
        output = sw.process_input(input_data)
        
        # 打印结果
        print(f"第{i+1}次输入后:")
        print(f"输出列表长度: {len(output)}")
        if output:
            print(f"输出形状: {len(output)}×{len(output[0])}")
            print(f"第一个元素内容: {output[0][:5]}...")  # 只打印前5个元素作为示例
            print(f"第一个元素内容: {output}")  # 只打印前5个元素作为示例
        else:
            print("输出: []")
        print("-" * 30)







