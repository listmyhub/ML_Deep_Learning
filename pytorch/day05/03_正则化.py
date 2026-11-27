"""
 演示正则化的方式：
    包括两种方式：
        dropout以及BN层
        dropout:是设置一个超参数p,让部分神经元死亡，避免记录一些噪声特征过拟合。
        BN:批量归一化，降低个特征之间的协方差，先对数据进行标准化，但标准化可能会丢失部分信息，所以然后再对其缩放和平移
"""
import torch


def dm01():
    input_=torch.randint(0,10,size=(4,4),dtype=torch.float)
    print(input_)
    print(input_)
    linear=torch.nn.Linear(4,5)
    print(f"加权求和：{linear(input_)}")
    x=torch.sigmoid(linear(input_))
    print(f"激活函数后:{x}")
    x=torch.dropout(x,0.5,train=True)
    print(f"dropout之后的x:{x}")
#演示批量归一化
def dm02():
    # #二维图像
    # x=torch.randn((1,2,3,4))
    # print(x)
    # b2=torch.nn.BatchNorm2d(num_features=2,affine=True)
    # print(b2(x))
    #一维数据
    x=torch.randn(size=(3,4))
    print(x)
    b1=torch.nn.BatchNorm1d(num_features=4,affine=False)
    print(b1(x))


if __name__=="__main__":
    # dm01()
    dm02()