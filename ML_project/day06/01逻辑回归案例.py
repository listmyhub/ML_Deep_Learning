"""逻辑回归的原理：
    利用线性回归输出，通过激活函数，转成发生的概率。
    再用负的极大似然估计，求得损失函数，然后可利用梯度下降算法进行求解
"""
#导包
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, confusion_matrix,precision_score,recall_score,f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

#获取数据
data=load_breast_cancer()
# print(data)
# print(data.keys())
# print(data.target)
#数据预处理
# #将数据转成datafram结构
# df=pd.DataFrame(data.data, columns=data.feature_names)
# df["label"]=data.target
# print(df)
# df.info()
#将数据切分为训练集和测试集
x_train,x_test,y_train,y_test=train_test_split(data.data,data.target,test_size=0.2,stratify=data.target,random_state=10)
print(x_train)
#特征工程
#特征数据标准化
stand=StandardScaler()
x_train=stand.fit_transform(x_train)
x_test=stand.transform(x_test)
#模型训练
#创建对象
estimator = LogisticRegression(random_state=10)
estimator.fit(x_train,y_train)
print(estimator.coef_)
print(estimator.intercept_)
#模型预测
y_pred=estimator.predict(x_test)
#模型评估
# print(estimator.score(x_train,y_train))
# print(accuracy_score(y_test,y_pred))
#混淆矩阵
labels=[1,0]
df_labels=["恶性（正例）","良性（反例）"]
cm=confusion_matrix(y_test,y_pred,labels=labels)
df_cm=pd.DataFrame(cm,index=df_labels,columns=df_labels)
print(df_cm)
#精准率，召回率，以及F1
print(f"精确率:{precision_score(y_test,y_pred,pos_label=1)}")
print(f"召回率：:{recall_score(y_test,y_pred,pos_label=1)}")
print(f"f1:{f1_score(y_test,y_pred,pos_label=1)}")

