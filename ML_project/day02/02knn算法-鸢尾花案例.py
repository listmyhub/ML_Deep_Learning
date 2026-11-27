"""
鸢尾花数据的提取
"""
from sklearn.datasets import load_iris
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

#1.加载鸢尾花数据集，并查看前五项数据
def iris_data():
    iris=load_iris()
    # print(iris)
    print(type(iris))
    print(iris.keys())
    print(iris.data[:5])
    print(iris.target[:5])
    print(iris.feature_names)
    print(iris.target_names)
    # print(iris.DESCR)
#2.定义函数，绘图鸢尾花数据
def iris_draw():
    #加载数据
    mydata=load_iris()
    print(mydata.feature_names)
    #将数据封装成datafram
    df=pd.DataFrame(mydata.data,columns=mydata.feature_names)
    # print(df.head())
    #新增一列label
    df["label"]=mydata.target
    # print(df.head())
    #绘制图像
    sns.lmplot(data=df,x="sepal length (cm)",y='sepal width (cm)',hue="label",fit_reg=True)
    plt.title("iris_data")
    plt.tight_layout()
    plt.show()
#3.定义函数，切分训练集和测试机
def split_data():
    #加载数据集
    iris_data=load_iris()

    #按8：2的比例切分训练集和测试机
    x_train,x_test,y_train,y_test=train_test_split(iris_data.data,iris_data.target,test_size=0.2,random_state=0)
    print(x_train,len(x_train))
    print(y_train,len(y_train))
    print(x_test,len(x_test))
    print(y_test,len(y_test))

#4.定义函数，鸢尾花案例的完整流程：
def estimate_iris():
    #1.数据集获取
    iris_data=load_iris()
    #2.数据预处理，也就是切分训练集和测试机
    x_train,x_test,y_train,y_test=train_test_split(iris_data.data,iris_data.target,test_size=0.2,random_state=6)
    #3.特征工程：
    #3.1 特征提取，不需要
    #3.2 数据预处理，归一化或标准化
    scaler=StandardScaler() #创建标准化对象
    scaler.fit_transform(x_train)
    scaler.transform(x_test)
    #3.3和3.4 3.5特征降维和特征选择及组合在这里不需要
    #4.模型训练
    #4.1创建分类对象
    knn_class=KNeighborsClassifier(n_neighbors=3)
    #4.2模型训练
    knn_class.fit(x_train,y_train)
    #模型预测
    y_pre=knn_class.predict(x_test)
    #模型评估
    #方式1：利用训练集自身的正确率，直接评分。
    score=knn_class.score(x_test,y_test)
    print(score)
    #方式2：利用测试机的预测和真实标签计算准确率
    accuracy=accuracy_score(y_test,y_pre)
    print(accuracy)


"""
超参数估计，寻找最优参数
采用网格搜索+交叉验证
"""
def find_param():
    # 1.数据集获取
    iris_data = load_iris()
    # 2.数据预处理，也就是切分训练集和测试机
    x_train, x_test, y_train, y_test = train_test_split(iris_data.data, iris_data.target, test_size=0.3, random_state=6)
    # 3.特征工程：
    # 3.1 特征提取，不需要
    # 3.2 数据预处理，归一化或标准化
    scaler = StandardScaler()  # 创建标准化对象
    scaler.fit_transform(x_train)
    scaler.transform(x_test)
    # 3.3和3.4 3.5特征降维和特征选择及组合在这里不需要
    # 4.模型训练
    # 4.1创建分类对象
    estimator=KNeighborsClassifier()
    #4.2创建所有可能的参数组合
    prama_dict={"n_neighbors":[i for i in range(1,21)]}
    #模型对象搜索
    estimator=GridSearchCV(estimator=estimator,param_grid=prama_dict,cv=4)
    #新模型训练
    estimator.fit(x_train,y_train)
    #查看最优参数的具体结果
    print(f"模型最优得分：{estimator.best_score_}")
    print(f"模型参数最优组合：{estimator.best_params_}")
    print(f"模型交叉验证结果：{estimator.cv_results_}")
    #模型预测
    y_pre=estimator.predict(x_test)
    #模型评估
    print(f"模型的准确率：{accuracy_score(y_test,y_pre)}")



if __name__ == "__main__":
    # iris_data()
    # iris_draw()
    # split_data()
    # estimate_iris()
    find_param()