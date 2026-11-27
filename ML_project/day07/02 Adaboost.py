"""
Adaboost 原理：
        采用boost思想，通过串行训练多个弱学习器，以改变样本权重以及模型权重的方式，进而加权投票得到结果
"""
from matplotlib import pyplot as plt
from sklearn.datasets import load_wine
from sklearn.ensemble import AdaBoostRegressor, AdaBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree

#获取数据
data=load_wine()
# print(data.data)
# print(data.feature_names)
# print(data.target_names)

#数据预处理
#将数据集进行切分为训练集和测试集
x_train,x_test,y_train,y_test=train_test_split(data.data,data.target,test_size=0.2,stratify=data.target,random_state=0)

#特征工程，不需要
#模型训练
#场景1：单颗决策树
estimator1=DecisionTreeClassifier(random_state=0,max_depth=1)
# estimator1.fit(x_train,y_train)
# y_pred1=estimator1.predict(x_test)
# print(y_pred1)
# print(estimator1.score(x_test,y_test))

#场景2：Adaboost
estimator2=AdaBoostClassifier(estimator=estimator1,random_state=0)
estimator2.fit(x_train,y_train)
y_pred2=estimator2.predict(x_test)
print(y_pred2)
print(estimator2.score(x_test,y_test))

es=estimator2.estimators_
print(estimator2.estimator_errors_)
print(estimator2.estimator_weights_)
plt.figure(figsize=(10,10))
plot_tree(es[1],feature_names=data.feature_names,filled=True)
plt.show()