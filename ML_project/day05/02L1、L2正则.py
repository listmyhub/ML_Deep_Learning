import numpy as np
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression, Lasso,Ridge
from sklearn.metrics import mean_squared_error


def dm03_over_fitting():
    # 1.准备数据
    # 1.1 随机种子
    np.random.seed(66)
    # 1.2 模拟特征数据
    x = np.random.uniform(-3, 3, 100)
    # 1.3 生成标签数据
    y = 2 * x ** 2 + x + np.random.normal(0, 3, 100)
    # 2.数据预处理
    # 2.1 将特征数据转成多行一列的形式
    x1 = x.reshape(-1, 1)
    #2.2 继续增加特征数据的复杂度
    x2=np.hstack((x1,x1**2,x1**3,x1**4,x1**5,x1**6,x1**7,x1**8))
    print(x2)
    # 3特征工程，此处先不做
    # 4.模型训练
    #L1正则化
    # estimator=Lasso(alpha=0.01,fit_intercept=True)
    #L2正则化
    # estimator = Ridge(alpha = 0.01, fit_intercept = True)
    #过拟合
    estimator = LinearRegression()
    estimator.fit(x2, y)
    #查看模型参数
    print(estimator.coef_)
    print(estimator.intercept_)
    # 模型预测
    y_pred = estimator.predict(x2)
    # 对数据进行可视化
    plt.scatter(x, y)
    plt.plot(np.sort(x), y_pred[np.argsort(x)], color='red')
    plt.show()

    # 模型评估
    print(mean_squared_error(y, y_pred))

if __name__ == '__main__':
    dm03_over_fitting()