import matplotlib.pyplot as plt

from matplotlib.pylab import mpl
mpl.rcParams['font.sans-serif'] = ['SimHei']
mpl.rcParams['axes.unicode_minus'] = False

import argparse
# import csv
import numpy as np
# import pandas as pd

from datetime import datetime
import time


class csi_feature_figure:
    def __init__(self, x_scale=150, y_scale=1.1):   #  y_scale=100000
        self.px_cnt = 0
        self.x_range = x_scale
        self.y_range = y_scale
        
        self.pic_x =[]
        self.pic_y =[]
        # self.pic_x2 =[]
        # self.pic_y2 =[]
        # self.pic_x3 =[]
        # self.pic_y3 =[]
        
        plt.ion()
        # # self.fig, self.ax = plt.subplots(1, 1, figsize=(16, 6))
        # # self.fig = plt.figure( figsize=(16, 6))
        # # f, ([self.ax1,self.ax2],[self.ax3,self.ax4]) = plt.subplots(2, 2, figsize=(16, 6))
        # self.fig, self.ax1 = plt.subplots(1, 1, figsize=(16, 6))
        # # self.ax2 = plt.subplots(2, 2,2, figsize=(16, 6))
        # # self.ax3 = plt.subplots(2, 2,3, figsize=(16, 6))
        # # self.fig.suptitle('大标题')
        # self.ln, = self.ax1.plot(self.pic_x, self.pic_y, 'g-')
        # # self.ln2, = self.ax2.plot(self.pic_x2, self.pic_y2, 'r-.')
        # # self.ln3, = self.ax3.plot(self.pic_x3, self.pic_y3, 'b--')
        
        self.fig, self.ax1 = plt.subplots(1, 1, figsize=(16, 6))
        # self.fig.suptitle('大标题')
        self.ln, = self.ax1.plot(self.pic_x, self.pic_y, 'g-',linewidth=6.0)
        self.ax1.set_xlim(1, x_scale)
        # self.ax.set_ylim(0, 110000)
        self.ax1.set_ylim(0, self.y_range)
        self.ax1.autoscale(enable=True, axis='y', tight=None)
        self.ax1.set_xlabel('时间', fontsize=20)
        self.ax1.set_ylabel('检测结果', fontsize=20)
        self.ax1.set_title("基于Wifi雷达的人员存在检测", fontsize=24)

    # def reflash_figure(self,y1,y2=[],y3=[]):
    def reflash_figure(self,y ):
        # print("paint  y:",y) #," y2: ",y2, " y3: ",y3)
        self.pic_y.append([y])
        if len(self.pic_x) ==0: 
            self.px_cnt = 0
        else:
            self.px_cnt = self.pic_x[-1]

        # for i in range(len(y)):
        self.px_cnt += 1
        self.pic_x.append(self.px_cnt)
        
        if len(self.pic_x) > self.x_range :
            self.pic_x = self.pic_x[1:]
            self.pic_y = self.pic_y[1:]
            # self.ax1.autoscale(enable=True, axis='both', tight=True)
            self.ax1.set_xlim(self.pic_x[0], self.pic_x[-1])
        self.ln.set_xdata(self.pic_x)
        self.ln.set_ydata(self.pic_y)

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        
        # plt.pause(0.001)
    def finish_flash(self):
        plt.ioff()
        plt.show()


if __name__ == '__main__':
    T0 = time.time()
    print("T0 =", T0)
    parser = argparse.ArgumentParser(
        description="Read CSI data from serial port and display it graphically")
    parser.add_argument('-p', '--port', dest='port', action='store', required=True,
                        help="Serial port number of csv_recv device")
    args = parser.parse_args()
    COM_PORT = args.port
    print("com port is: "+COM_PORT)

    print("start test_time: " + datetime.now().strftime("%m-%d %H:%M:%S.%f") )
    exit()
    
    px_cnt =0
    csi_figure = csi_feature_figure()
    T1 = time.time() - T0
    print("T1 = ", T1)
    for i in range(0):
        # csi_sample = read_one_csi_sample(com_port)
        csi_sample = [] # orgn_csi_samples_and_getOneSample(com_port, g_raw_mod_csv_writer)
        # print(f"len(csi_sample)= {len(csi_sample)},  csi_sample= {csi_sample}")
        if len(csi_sample) == 0:
            continue
        # print(f"One csi eval data: index= {i}\n csi_sample = {csi_sample}")
   #     csi_samplle.write_sample_csi_to_csv(csi_sample)
        
        if px_cnt == 0:
            print("start get CSI time: " + datetime.now().strftime("%m-%d %H:%M:%S.%f") )

        vari_datas = np.var(csi_sample, axis=0)
        avr = np.average(vari_datas)
        var = np.var(vari_datas)
        raw_log = [avr, var]

        px_cnt += 1
        csi_figure.reflash_figure( avr, var)
        # px_cnt+=1
        # if px_cnt>300:
        #     pic_x = pic_x[1:]
        #     pic_y = pic_y[1:]
        #     pic_z = pic_z[1:]
        # pic_y.append(avr)
        # pic_z.append(var)
        # pic_x.append(px_cnt)
        # plt.plot(pic_x, pic_y,'g-')
        # #plt.plot(pic_x, pic_z,'r*')
        # plt.pause(0.001)
        if i == 50:
            Tt0 = time.time()
            print("Tt0 = ",Tt0)

    print("finished test_time: "+datetime.now().strftime("%m-%d %H:%M:%S.%f"))

    T2 = time.time() - T0
    Tnow = time.time() - Tt0
    print("T2 = ", T2)
    print("Tnow - Tt0 = ", Tnow)
    csi_figure.finish_flash()









