# 4.2.2 基于iris数据集的可视化分析

from sklearn.datasets import load_iris   # 导入数据集
from sklearn.decomposition import PCA   #导入函数库
# from 第四章 import k_means
import matplotlib.pyplot as plt
import numpy as np
iris=load_iris()
pca=PCA(n_components=2,random_state=17) #PCA降维设置保留的主成分个数为2
trans_data=pca.fit_transform(iris.data) # 调用fit transform方法，返回新的数据集
index1=np.where(iris.target==0)    # 指数1
index2=np.where(iris.target==1)    # 指数2 
index3=np.where(iris.target==2)    # 指数3
labels=['setosa', 'versicolor','virginica']
plt.plot(trans_data[index1][:,0],trans_data[index1][:,1],'r*', marker='o')  #指数1用原点表示
plt.plot(trans_data [index2][:,0],trans_data[index2][:,1], 'g*',marker='^')  #指数2用三角形表示
plt.plot(trans_data[index3][:,0],trans_data[index3][:,1],'b*',marker='*')  #指数3用*表示
plt.legend (labels)
plt.show ()

