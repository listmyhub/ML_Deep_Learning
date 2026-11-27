"""
随机森林原理：
    采用多个决策树，通过有放回的取样本以及特征，进行并行训练，然后根据各个决策树的结果进行投票决定。
下面采用鸢尾花数据集来训练各个决策树
"""
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split, GridSearchCV

#1.获取数据
data=load_iris()

#2.数据预处理
#2.1 数据未缺失，不需要
#2.2 将数据集进行切分成训练集和测试集
x_train,x_test,y_train,y_test=train_test_split(data.data,data.target,test_size=0.2,random_state=0)
print(y_test)
#3.特征工程
#3.1 标准化不需要

#4. 模型训练
#4.1 创建模型对象
estimator=RandomForestClassifier(n_estimators=50,random_state=2,max_depth=4,bootstrap=True)

#4.2 模型训练
estimator.fit(x_train,y_train)

#5.模型预测
y_pred=estimator.predict(x_test)
print(y_pred)

#6. 模型评估
print(estimator.score(x_test,y_test))
# print(accuracy_score(y_test,y_pred))
# print(classification_report(y_test,y_pred))

#7.网格搜索与交叉验证
#7.1.创建对象
es=RandomForestClassifier(random_state=2,bootstrap=True)
#7.2 网格搜索与交叉验证
es=GridSearchCV(es,{"n_estimators":[30,40,50,60],"max_depth":[3,4,5,6]},cv=2)
#7.3 模型训练
es.fit(x_train,y_train)
#7.4查看最优参数
print(es.best_params_)
print(es.best_score_)
print(es.best_estimator_)

#7.5 模型预测
y_pred=es.predict(x_test)
print(y_pred)
#7.6 模型评估
print(es.score(x_test,y_test))

