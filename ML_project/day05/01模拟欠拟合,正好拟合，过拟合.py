from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error
def dm01_under_fitting():
    # 1.准备数据
    # 1.1 随机种子
    np.random.seed(66)
    # 1.2 模拟特征数据
    x = np.random.uniform(-3, 3, 100)
    # 1.3 生成标签数据
    y = 2 * x ** 2 + x + np.random.normal(0, 1, 100)
    # 2.数据预处理
    # 2.1 将特征数据转成多行一列的形式
    x = x.reshape(-1, 1)
    # 3特征工程，此处先不做
    # 4.模型训练
    estimator = LinearRegression()
    estimator.fit(x, y)
    # 模型预测
    y_pred = estimator.predict(x)
    # 对数据进行可视化
    plt.scatter(x, y)
    plt.plot(x, y_pred, color='red')
    plt.show()

    # 模型评估
    print(mean_squared_error(y, y_pred))

def dm02_just_fitting():
    # 1.准备数据
    # 1.1 随机种子
    np.random.seed(66)
    # 1.2 模拟特征数据
    x = np.random.uniform(-3, 3, 100)
    # 1.3 生成标签数据
    y = 2 * x ** 2 + x + np.random.normal(0, 1, 100)
    # 2.数据预处理
    # 2.1 将特征数据转成多行一列的形式
    x1 = x.reshape(-1, 1)
    #2.2 增加特征数据的复杂度
    x2=np.hstack((x1,x1**2))
    print(x2)
    # 3特征工程，此处先不做
    # 4.模型训练
    estimator = LinearRegression()
    estimator.fit(x2, y)
    # 模型预测
    y_pred = estimator.predict(x2)
    print(y_pred)
    # 对数据进行可视化
    plt.scatter(x, y)
    plt.plot(np.sort(x), y_pred[np.argsort(x)], color='red')
    plt.show()

    # 模型评估
    print(mean_squared_error(y, y_pred))
def dm03_over_fitting():
    # 1.准备数据
    # 1.1 随机种子
    np.random.seed(66)
    # 1.2 模拟特征数据
    x = np.random.uniform(-3, 3, 100)
    # 1.3 生成标签数据
    y = 2 * x ** 2 + x + np.random.normal(0, 1, 100)
    # 2.数据预处理
    # 2.1 将特征数据转成多行一列的形式
    x1 = x.reshape(-1, 1)
    #2.2 继续增加特征数据的复杂度
    x2=np.hstack((x1,x1**2,x1**3,x1**4,x1**5,x1**6,x1**7,x1**8,x1**9,x1**10,x1**11,x1**12,x1**13))
    print(x2)
    # 3特征工程，此处先不做
    # 4.模型训练
    estimator = LinearRegression()
    estimator.fit(x2, y)
    # 模型预测
    y_pred = estimator.predict(x2)
    # 对数据进行可视化
    plt.scatter(x, y)
    plt.plot(np.sort(x), y_pred[np.argsort(x)], color='red')
    plt.show()

    # 模型评估
    print(mean_squared_error(y, y_pred))

if __name__ == '__main__':
    # dm01_under_fitting()
    # dm02_just_fitting()
    dm03_over_fitting()