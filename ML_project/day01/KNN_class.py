#导包
from sklearn.neighbors import KNeighborsClassifier
#数据处理
x_train=[[0,1,3],[1,4,5],[2,2,5],[3,6,9]]
y_train=[0,0,1,1]
x_test=[[5,7,8]]
#创建分类对象
knn_class=KNeighborsClassifier(n_neighbors=3)

#训练模型
knn_class.fit(x_train,y_train)

#预测模型
y_pred=knn_class.predict(x_test)

print(y_pred)

