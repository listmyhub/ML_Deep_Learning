#导包
from sklearn.neighbors import KNeighborsRegressor

#准备数据集
x_train=[[0],[2],[3],[4]]
y_train=[1,4,6,8]
x_test=[[6]]

#创建回归对象
knn_regressor=KNeighborsRegressor(n_neighbors=2)

#训练回归模型
knn_regressor.fit(x_train,y_train)

#模型预测
y_pred=knn_regressor.predict(x_test)

print(y_pred)