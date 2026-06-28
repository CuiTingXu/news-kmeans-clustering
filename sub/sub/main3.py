#4.2.3 基于k_means的在线新闻热度聚类分析
import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler,OneHotEncoder
from sklearn.metrics import silhouette_score # 导入轮廓系数指标
from sklearn.cluster import KMeans # KMeans模块

## 设置属性防止中文乱码
mpl.rcParams['font.sans-serif'] = [u'SimHei']
mpl.rcParams['axes.unicode_minus'] = False  #设置一个配置参数
plt.rcParams['axes.unicode_minus']

# 是一个配置参数，它决定了坐标轴上负号的显示方式。
# 如果设置为True（默认值），则使用Unicode字符U+2212表示负号，这个字符比ASCII字符U+002D更长。
# 如果设置为False，则使用ASCII字符U+002D表示负号，这个字符可能与减号混淆。
# 有时候，使用Unicode负号会导致图像保存时出现乱码或无法显示的问题，所以可以将plt.rcParams['axes.unicode_minus']设置为False来解决。

raw_data = pd.read_csv(r'OnlineNewsPopularity.csv')
print(raw_data.head())

print(raw_data.info())
print(raw_data.describe().round(2).T)  #打印统计性描述，round(2)只保留2位小数


na_cols = raw_data.isnull().any(axis=0)
print(na_cols)


print(raw_data.isnull().sum().sort_values(ascending=False))  # 查看具有缺失值的行总记录数)


# 2. 自动筛选数值列，删除非数值列
raw_data_clean = raw_data.select_dtypes(include=['int64', 'float64'])

# 3. 处理缺失值（可选，corr()会自动忽略NaN，但手动处理更稳妥）
raw_data1 = raw_data_clean.fillna(raw_data_clean.mean())  # 用均值填充NaN

# 第二步数据探查
print(raw_data1.corr().round(2).T)   # 打印原始数据相关性信息

# 特征工程：对变量进行相关性分析
# var_cor = raw_data.corr()# 计算变量相关性系数
# print('变量相关性分析：\n')
# var_cor.head().round(2).T



import seaborn as sns

# 设置seaborn字体，避免中文乱码
sns.set(font='SimHei')

corr = raw_data1.corr().round(2)
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, cmap='Reds', annot=True, fmt='.2f', ax=ax, 
            annot_kws={'size': 8}, cbar_kws={'shrink': 0.8})
ax.set_title('特征相关性热力图', fontsize=16, fontproperties='SimHei')
plt.tight_layout()
plt.show()


# print('----------------------')
# print(raw_data)
# exit()

# # 2. 自动筛选数值列，删除非数值列
# raw_data_clean2 = raw_data.select_dtypes(include=['int64', 'float64'])

# # 3. 处理缺失值（可选，corr()会自动忽略NaN，但手动处理更稳妥）
# raw_data2 = raw_data_clean2.fillna(raw_data_clean2.mean())  # 用均值填充NaN
# 第三步  数据处理
# 删除url列，只保留数值型特征
raw_data2 = raw_data.drop(['url'],axis=1)
print('----------------------')
print(raw_data2)

# OnlineNewsPopularity数据集几乎全是数值型，没有字符串分类变量
# 直接对所有数值型数据进行标准化处理
sacle_matrix = raw_data2  # 获得要转换的矩阵（所有数值列）
model_scaler = MinMaxScaler()  # 建立MinMaxScaler模型对象
X = model_scaler.fit_transform(sacle_matrix)  # MinMaxScaler标准化处理


# 第四步：模型的建立

# 通过平均轮廓系数检验得到最佳KMeans聚类模型
score_list = list()  # 用来存储每个K下模型的平局轮廓系数
silhouette_int = -1  # 初始化的平均轮廓系数阀值
for n_clusters in range(2, 8):  # 遍历从2到5几个有限组
    model_kmeans = KMeans(n_clusters=n_clusters)  # 建立聚类模型对象
    labels_tmp = model_kmeans.fit_predict(X)  # 训练聚类模型
    silhouette_tmp = silhouette_score(X, labels_tmp)  # 得到每个K下的平均轮廓系数
    if silhouette_tmp > silhouette_int:  # 如果平均轮廓系数更高
        best_k = n_clusters  # 保存K将最好的K存储下来
        silhouette_int = silhouette_tmp  # 保存平均轮廓得分
        best_kmeans = model_kmeans  # 保存模型实例对象
        cluster_labels_k = labels_tmp  # 保存聚类标签
    score_list.append([n_clusters, silhouette_tmp])  # 将每次K及其得分追加到列表

print('{:*^60}'.format('K值对应的轮廓系数:'))
print(np.array(score_list))  # 打印输出所有K下的详细得分
print('最优的K值是:{0} \n对应的轮廓系数是:{1}'.format(best_k, silhouette_int))

# 绘制KMeans聚类结果散点图（使用PCA降维到2维进行可视化）
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

fig, ax = plt.subplots(figsize=(10, 8))
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels_k, 
                    cmap='viridis', alpha=0.6, edgecolors='w', linewidth=0.5)
ax.set_xlabel('主成分1', fontproperties='SimHei', fontsize=12)
ax.set_ylabel('主成分2', fontproperties='SimHei', fontsize=12)
ax.set_title('KMeans聚类结果可视化（PCA降维）', fontproperties='SimHei', fontsize=14)
plt.colorbar(scatter, label='聚类类别')
plt.tight_layout()
plt.show()


# 第五步：聚类结果特征分析与展示
# 将原始数据与聚类标签整合
cluster_labels = pd.DataFrame(cluster_labels_k, columns=['clusters'])  # 获得训练集下的标签信息
merge_data = pd.concat((raw_data2, cluster_labels), axis=1)  # 将原始处理过的数据跟聚类标签整合
print(merge_data.head())


# 计算每个聚类类别下的样本量和样本占比
clustering_count = pd.DataFrame(merge_data[' timedelta'].groupby(merge_data['clusters']).count()).T.rename({' timedelta': 'counts'})  # 计算每个聚类类别的样本量
clustering_ratio = (clustering_count / len(merge_data)).round(2).rename({'counts': 'percentage'})  # 计算每个聚类类别的样本量占比
print(clustering_count)
print("# "*30)
print(clustering_ratio)


# 计算各个聚类类别内部最显著特征值
cluster_features = []  # 空列表，用于存储最终合并后的所有特征信息
for line in range(best_k):  # 读取每个类索引
    label_data = merge_data[merge_data['clusters'] == line]  # 获得特定类的数据

    # 选择前6个数值型特征进行分析
    part1_data = label_data.iloc[:, 0:6]  # 获得数值型数据特征
    part1_desc = part1_data.describe().round(3)  # 得到数值型特征的描述性统计信息
    merge_data1 = part1_desc.iloc[2, :]  # 得到数值型特征的均值

    merge_line = merge_data1  # 只使用数值型特征
    cluster_features.append(merge_line)  # 将每个类别下的数据特征追加到列表

#  输出完整的类别特征信息
cluster_pd = pd.DataFrame(cluster_features).T  # 将列表转化为矩阵
print('{:*^60}'.format('每个类别主要的特征:'))

# 为了合并，重命名索引
all_cluster_set = pd.concat(
    [clustering_count.assign(metric='counts'), 
     clustering_ratio.assign(metric='percentage'), 
     cluster_pd.T.assign(metric=lambda x: ['mean_' + str(i) for i in range(len(cluster_pd.T))])],
    axis=0, ignore_index=True
)
print(all_cluster_set)


#各类别数据预处理
num_sets = cluster_pd.iloc[:6, :].T.astype(np.float64)  # 获取前6个特征
num_sets_max_min = model_scaler.fit_transform(num_sets)  # 获得标准化后的数据

# 画图
fig = plt.figure(figsize=(6,6))  # 建立画布
ax = fig.add_subplot(111, polar=True)  # 增加子网格，注意polar参数
labels = num_sets.columns  # 设置要展示的数据标签
cor_list = ['g', 'r', 'y', 'b',"beige","floralwhite","indigo"]  # 定义不同类别的颜色
angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)  # 计算各个区间的角度
angles = np.concatenate((angles, [angles[0]]))  # 建立相同首尾字段以便于闭合
# 画雷达图


for i in range(len(num_sets)):  # 循环每个类别
    data_tmp = num_sets_max_min[i, :]  # 获得对应类数据
    data = np.concatenate((data_tmp, [data_tmp[0]]))  # 建立相同首尾字段以便于闭合
    ax.plot(angles, data, 'o-', c=cor_list[i], label="第%d类新闻"%(i))  # 画线
    ax.fill(angles, data,alpha=0.1)
# 设置图像显示格式
print(angles)
ax.set_title("各聚类类别显著特征对比", fontproperties="SimHei")  # 设置标题放置
ax.set_rlim(-0.2, 1.2)  # 设置坐标轴尺度范围
plt.legend(loc="upper right" ,bbox_to_anchor=(1.2,1.0))  # 设置图例位置
plt.show()

