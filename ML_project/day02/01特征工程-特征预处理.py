"""
特征工程：
    流程：
    1.特征提取
    2.特征预处理（归一化、标准化）
    3.特征降维
    4.特征选择
    5.特征组合
"""
#特征预处理-归一化
#导包
from sklearn.preprocessing import MinMaxScaler, StandardScaler

#数据获取

data=[[13,45,67],[23,45,65],[34,55,76]]

#归一化/标准化对象创建
scaler=MinMaxScaler()
stand=StandardScaler()

#归一化/标准化
data_new=scaler.fit_transform(data)
data_new1=stand.fit_transform(data)

print(data_new)
print(data_new1)
print(f"标准化的平均值：{stand.mean_}")
print(f"标准化的方差：{stand.var_}")
print(f"标准化的平均值：{stand.scale_}")