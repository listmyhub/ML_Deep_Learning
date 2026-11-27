"""
利用鸢尾花数据集来模拟决策树分类
决策树原理：
    1.针对各个特征，通过计算每个特征的基尼系数，优先选出某个特征作为第一颗叶子，然后以此类推
    2。注意在挑选第二颗叶子的时候，需要重新计算个特征的基尼系数。
    3.对于特征是连续数值时，需要将其升序排列，以此取中间值划分两段，找出最小的基尼系数

基尼系数：
    描述某个特征的类别的混乱程度，基尼系数越大，说明越混乱，反之，越干净。
"""
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,classification_report
from matplotlib import pyplot as plt

#2.获取数据
data=load_iris()
df=pd.DataFrame(data.data,columns=data.feature_names)
df["label"]=data.target
print(df)
print(df["label"].value_counts())
# df.info()

#3.数据预处理
#3.1 将数据切分为训练集和测试集
x_train,x_test,y_train,y_test=train_test_split(data.data,data.target,test_size=0.2,stratify=data.target,random_state=1)

#4.特征工程，不需要

#5.模型训练
#5.1 创建模型对象
estimator=DecisionTreeClassifier(max_depth=4,random_state=1)

#5.2 模型训练
estimator.fit(x_train,y_train)

#6 模型预测
y_pred=estimator.predict(x_test)
print(y_pred)
#7模型评估
print(estimator.score(x_test,y_test))
print(accuracy_score(y_test,y_pred))
print(classification_report(y_test,y_pred))

#8.绘制决策树
plt.figure(figsize=(14,8),dpi=100)
plot_tree(estimator,filled=True,feature_names=data.feature_names,max_depth=4)
plt.show()