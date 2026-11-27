from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_squared_error, mean_squared_log_error, root_mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

#获取数据
data=fetch_california_housing()
# print(data)
# print(data.target)
# print(data.keys())
# print(data.target_names)
# print(data.feature_names)

#数据预处理,数据分割
x_train,x_test,y_train,y_test=train_test_split(data.data,data.target,test_size=0.2,random_state=0)

#特征工程
#数据标准化
stand=StandardScaler()
x_train=stand.fit_transform(x_train)
x_test=stand.transform(x_test)
#模型训练
#创建回归对象（正规方程）
linear_regression=LinearRegression(fit_intercept=True)
#创建回归对象（随机梯度下降）
sgd=SGDRegressor(fit_intercept=True,learning_rate="constant",eta0=0.0001)

#模型训练
# linear_regression.fit(x_train,y_train)
sgd.fit(x_train,y_train)
#查看模型参数
# print(linear_regression.intercept_)
# print(linear_regression.coef_)
print(sgd.coef_)
print(sgd.intercept_)
#模型预测
# y_pred=linear_regression.predict(x_test)
y_pred=sgd.predict(x_test)
print(y_pred)
print(y_test)
#模型评估
print(mean_squared_error(y_test,y_pred))
print(root_mean_squared_error(y_test,y_pred))
print(mean_absolute_error(y_test,y_pred))
# print(mean_absolute_error(y_test,linear_regression.predict(x_test)))
