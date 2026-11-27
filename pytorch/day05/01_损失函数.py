"""
损失函数：
    分类问题：
    多元交叉熵：-求和y*log(s(f(x))，其中s表示softmax激活函数,f表示加权求和，y表示真是标签的概率
    二元交叉熵：-ylog(p)-(1-y)*log(1-p)
    回归问题：
    MAS:平均绝对误差，在0处不可导，可能导致找不到最小值；权重可以为0
    MSE:均方误差，权重不可能为0；但是在误差较大时，可能会导致梯度爆炸
    smoothL1:在[-1,1]之间用L2,在其他区域用L1,这样就避免了梯度爆炸以及0处不可导。
"""
import torch
import torch.nn as nn


def dm01():
    torch.manual_seed(0)
    #演示分类问题的误差函数
    #定义真实标签概率，假设有三个标签
    y_true=torch.tensor([[0,1,0],[1,0,0],[0,1,0]],dtype=torch.float)
    #另一种方式，也可以使用标签的方式
    # y_true=torch.tensor([1,0,1])
    #定义预测值
    y_pred=torch.randn((3,3),dtype=torch.float32)
    print(y_pred)
    #创建多元交叉熵误差函数
    criterion=nn.CrossEntropyLoss()
    #计算误差
    loss=criterion(y_pred,y_true)
    #打印误差
    print(loss)
#演示二元交叉熵损失
def dm02():
    y_true=torch.tensor([[0],[1],[0]],dtype=torch.float)
    y_pred=torch.randn((3,1),dtype=torch.float32)
    #在二元交叉熵中需要自己用sigmoid函数转
    y_pred=torch.sigmoid(y_pred)
    #计算二元交叉熵损失
    criterion=nn.BCELoss()
    loss=criterion(y_pred,y_true)
    print(loss)

#演示回归问题MAS,MSE,SmoothL1
def dm03():
    y_pred=torch.tensor([[0.24],[0.56],[0.34],[0.73]],dtype=torch.float)
    y_true=torch.tensor([[0],[0],[1],[1]],dtype=torch.float)
    #MAE:
    criterion1=nn.L1Loss()
    loss=criterion1(y_pred,y_true)
    print(loss)
    #MSE
    criterion2=nn.MSELoss()
    loss2=criterion2(y_pred,y_true)
    print(loss2)
    #SmoothL1
    criterion3=nn.SmoothL1Loss()
    loss3=criterion3(y_pred,y_true)
    print(loss3)
if __name__=="__main__":
    # dm01()
    # dm02()
    dm03()