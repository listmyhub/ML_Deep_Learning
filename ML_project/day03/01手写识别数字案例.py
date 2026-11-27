"""
拉取mnist数据
"""
import joblib
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split,GridSearchCV
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from collections import Counter

#1.定义函数，读取某个数据样本的图像
def read_digits(index:int):
    # 加载数据
    digits = load_digits()
    # print(digits)
    # print(digits.keys())
    # 转成df格式
    df = pd.DataFrame(digits.data, columns=digits.feature_names)
    # print(df)
    # 增加label列
    df["label"] = digits.target
    print(df)
    #判断索引是否有效
    if index<0 and index>=len(df):
        print("索引超出了边界")
        return
    #索引有效，进行可视化
    #将数据转化成8*8的格式
    x=df.iloc[:,:-1]
    y=df.iloc[:,-1]
    # print(x)
    # print(y)
    # print(x.iloc[index].values.shape)
    x=x.iloc[index].values.reshape(8,8)
    # print(x)
    #转成灰度提图
    plt.imshow(x, cmap="gray")
    plt.axis("off")
    plt.show()

#2.定义函数，评估模型
def estimate_model():
    #2.1 获取数据,并将数据封装成datafram结构
    digits=load_digits()
    df=pd.DataFrame(digits.data, columns=digits.feature_names)
    df["label"] = digits.target
    #2.2 特征工程，预处理归一化
    x=df.iloc[:,:-1]
    y=df.iloc[:,-1]
    x=x/255.0
    #2.3 将上述数据切分为训练组和测试组
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,stratify=y,random_state=0)
    print(x_train)
    print(y_train)
    print(Counter(y_train))
    print(x_test)
    print(y_test)
    print(Counter(y_test))
    #2.4 模型训练
    #2.4.1 创建估计对象
    knn_class=KNeighborsClassifier()
    #2.4.2 创建参数字典
    param_dict={"n_neighbors":[i for i in range(1,11)]}
    #2.4.3 网格搜索+交叉验证
    knn_class=GridSearchCV(estimator=knn_class,param_grid=param_dict,cv=5)
    #2.4.4 新模型训练
    knn_class.fit(x_train,y_train)
    print(knn_class.best_params_)
    #2.5 模型预测
    y_pred=knn_class.predict(x_test)
    #2.6 模型评估
    accuracy=accuracy_score(y_test,y_pred)
    print(accuracy)
    #2.6 保存模型
    joblib.dump(knn_class,filename="./model/手写数字识别.pkl")
    print("模型保存成功")
#3.定义函数，测试模型
def use_model():
    # digits=load_digits()
    # x=digits.data[1700]
    # print(x.shape)
    x=plt.imread("./model/数字图像.png")
    # plt.imshow(x, cmap="gray")
    # plt.show()
    # print(x.shape)
    # print(x)
    #将8*8转化为64的形式
    x=x.reshape(1,64)
    print(x.shape)
    #加载模型
    estimator=joblib.load("./model/手写数字识别.pkl")
    #模型预测
    # x=x/255.0
    print(x)
    y_pred=estimator.predict(x)
    print(y_pred)
if __name__=="__main__":
    # read_digits(1700)
    # estimate_model()
    use_model()