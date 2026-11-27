#导包
from sklearn.linear_model import LinearRegression

#数据准备
x_train=[[1],[2],[3],[4],[5],[6],[7],[8],[9],[10]]
y_train=[1,2,3,4,5,6,7,8,9,10]
x_test=[[50]]

#数据预处理。此处不需要
#特征工程，此处不需要
#模型训练
#创建模型对象
estimator=LinearRegression()
#模型训练
estimator.fit(x_train,y_train)
#查看模型参数
print(estimator.coef_)
print(estimator.intercept_)

#模型预测
print(estimator.predict(x_test))

#模型评估


