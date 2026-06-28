# 4.2.1 经典K-means算法的python实现
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris

iris=load_iris()    #上传鸢尾花数据
X=iris.data  #数据表为X
print(X)   #打印数据表

from sklearn.cluster import KMeans  #导入Kmeans模块

est=KMeans(n_clusters=3)  # 分成3个聚类中心
est.fit(X)   # fit()函数是指机器学习中的模型拟合函数，它用于训练模型。在训练过程中，模型根据给定的训练数据进行学习，并调整模型的参数，使得模型能够更好地适应训练数据。在fit()函数中，我们可以指定训练数据集、训练的迭代次数、优化算法等。
kc=est.cluster_centers_    # 自动分类后的聚类中心
y_kmeans=est.predict(X)    # 预测Y值

print(y_kmeans,kc)    #打印y_kmeans,kc
print(kc.shape,y_kmeans.shape,X.shape)    # 打印kc.shape,y_kmeans.shape,X.shape
plt.scatter(X[:,0],X[:,1],c=y_kmeans,s=100,cmap='rainbow');    # 画散点图，cmap=‘rainbow为彩虹图

plt.show()    # 输出结果

from sklearn.cluster import KMeans    
import numpy as np
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt

data = load_iris()
iris = data.data
petal_len = iris    #导入数据集
print(petal_len)    # 打印数据集
k_means = KMeans(n_clusters=3)  # 三个聚类中心
result = k_means.fit(petal_len)  # Kmeans自动分类
kc = result.cluster_centers_  # 自动分类后的聚类中心
y_means = k_means.predict(petal_len)  # 预测Y值
plt.scatter(petal_len[:, 0], petal_len[:, 2], c=y_means, marker='*', label='see')    #画散点图
plt.show()

# 运行结果：


