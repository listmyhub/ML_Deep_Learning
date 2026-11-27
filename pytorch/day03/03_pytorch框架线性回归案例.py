"""
利用pytorch框架，来求解线性回归模型的最优参数
"""
#导包
import torch
from sklearn.datasets import make_regression
from torch import nn
from torch.nn import Linear
from torch.utils.data import  DataLoader, TensorDataset
import matplotlib.pyplot as plt

#创建线性回归的数据集
x,y,coef=make_regression(n_samples=100, n_features=10,bias=10,noise=10,random_state=0,coef=True)
# print(type(x))
#将numpy结构转变成张量格式
print(coef)
x1=torch.tensor(x,dtype=torch.float)
y1=torch.tensor(y,dtype=torch.float)
# print(x.shape)
# print(y.shape)
#将张量封装成数据集
dataset=TensorDataset(x1,y1)
#生成一个批次加载器
dataloader=DataLoader(dataset,batch_size=16,shuffle=True)
#定义训练模型
model=Linear(in_features=10,out_features=1,bias=True)
#定义损失函数
criterion=nn.MSELoss()
#定义优化器
optimizer=torch.optim.SGD(model.parameters(),lr=0.01)

#模型训练
#定义变量，训练轮数、总损失、批次数
epoches=100
epoches_loss=[]
for epoch in range(epoches):
    total_loss = 0.0
    sample_batches = 0
    for x_train,y_train in dataloader:
        #计算预测值
        y_pred=model(x_train)
        #计算平均总损失
        loss=criterion(y_pred,y_train.reshape(-1,1))
        # print(loss)
        total_loss+=loss.item()
        # print(total_loss)
        sample_batches+=1
        #参数梯度清零
        optimizer.zero_grad()
        #自动微分
        loss.backward()
        #更新参数
        optimizer.step()
    epoches_loss.append(total_loss/sample_batches)
print(f"模型参数：{model.weight},模型偏置：{model.bias}")
# print(epoches_loss)
#损失函数图像绘制
# plt.plot(range(epoches),epoches_loss)
# plt.grid()
# plt.show()
#绘制真实值和预测值之间的残差
plt.plot(range(100),y,label="真实值")
y_pred=model(torch.tensor(x,dtype=torch.float))
plt.plot(range(100),y_pred.detach().numpy(),label="预测值")
plt.legend()
plt.grid()
plt.show()







