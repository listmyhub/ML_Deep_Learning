"""
ANN的流程：
    1.获取数据集
    2.搭建神经网络
    3.模型训练
    4.模型预测
    5.模型评估
"""
#导包
import torch
import torch.nn as nn
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import optim
from torch.nn.functional import affine_grid
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from torchsummary import summary
import time

#获取数据集
def create_dataset():
    # Download latest version
    data=pd.read_csv("./data/手机价格分类.csv")
    # print(data)
    x=data.iloc[:,:-1]
    y=data.iloc[:,-1]
    # print(x.shape)
    # print(y.shape)
    #将数据切分为训练集和测试集
    x_train,x_test,y_train,y_test=train_test_split(x.values,y.values,test_size=0.2,random_state=0,stratify=y)
    # print(type(x_train))
    # 对特征数进行标准化
    standard = StandardScaler()
    x_train= standard.fit_transform(x_train)
    x_test= standard.transform(x_test)
    # #将numpy->张量->转成数据集对象->加载器
    x_train=torch.tensor(x_train,dtype=torch.float)
    x_test=torch.tensor(x_test,dtype=torch.float)
    y_train=torch.tensor(y_train,dtype=torch.long)
    y_test=torch.tensor(y_test,dtype=torch.long)
    train_dataset=TensorDataset(x_train,y_train)
    test_dataset=TensorDataset(x_test,y_test)
    return train_dataset,test_dataset,x_train.shape[1],len(np.unique(y_train))
#搭建神经网络
class ANN(nn.Module):
    def __init__(self,input_dim,output_dim):
        super().__init__()
        #搭建隐藏层和输出层
        self.linear1=nn.Linear(input_dim,256)
        self.linear2=nn.Linear(256,500)
        self.linear3=nn.Linear(500,200)
        self.output=nn.Linear(200,output_dim)
        # #参数初始化
        # nn.init.kaiming_normal_(self.linear1.weight)
        # nn.init.zeros_(self.linear1.bias)
        # nn.init.kaiming_normal_(self.linear2.weight)
        # nn.init.zeros_(self.linear2.bias)
    def forward(self, x):
        #前向传播，加权求和+激活函数
        x=torch.relu(self.linear1(x))
        x=torch.relu(self.linear2(x))
        x=torch.relu(self.linear3(x))
        #输出层，加权求和+softmax
        output=self.output(x)
        return output

#模型训练
def train(train_dataset,input_dim,output_dim):
    # torch.manual_seed(1)
    #将训练集转成加载器
    loader=DataLoader(train_dataset,batch_size=16,shuffle=True)
    #实例化模型对象
    my_model=ANN(input_dim,output_dim)
    my_model.train()
    #定义损失函数
    criterion=nn.CrossEntropyLoss()
    #优化器
    # optimizer=optim.Adam(my_model.parameters(),lr=0.001)
    optimizer=optim.Adam(my_model.parameters(),lr=0.0001,betas=(0.9,0.999))
    #定义变量循环轮数epoches，总损失total_loss,批数batch,损失：epoch_loss
    epoches=50
    epoch_loss=[]
    #循环更新
    for epoch in range(epoches):
        total_loss = 0
        start=time.time()
        batch = 0
        for x_train,y_train in loader:
            y_pred=my_model(x_train)
            loss=criterion(y_pred,y_train)
            total_loss+=loss.item()
            batch+=1
            #梯度清零
            optimizer.zero_grad()
            #反向传播
            loss.sum().backward()
            #更新参数
            optimizer.step()
        epoch_loss.append(total_loss/batch)
        print(f"第{epoch+1}轮，误差：{total_loss/batch},时间：{time.time()-start:.2f}s")
    #打印结果
    # print(f"模型第一层的参数：{my_model.linear1.weight},模型第一层的偏置：{my_model.linear1.bias}")
    # print(f"模型第二层的参数：{my_model.linear2.weight},模型第二层的偏置：{my_model.linear2.bias}")
    # print(epoch_loss)
    # summary(my_model)
    torch.save(my_model.state_dict(),"./model/my_model.pth")

#模型预测
def use_model(test_dataset,input_dim,output_dim):
    #加载模型
    model=ANN(input_dim,output_dim)
    model.eval()
    model.load_state_dict(torch.load("./model/my_model.pth"))
    loader=DataLoader(test_dataset,batch_size=8,shuffle=False)
    conrrect=0
    for x_test,y_test in loader:
        y_pred=model(x_test)
        y_pred=torch.argmax(y_pred,dim=1)
        print(y_pred)
        print(y_test)
        conrrect+=(y_test==y_pred).sum()
    accuracy=conrrect/len(test_dataset)
    return accuracy

if __name__=="__main__":
    train_dataset,test_dataset,input_dim,output_dim=create_dataset()
    # # model=ANN(input_dim,output_dim)
    # # summary(model,input_size=(20,input_dim))
    train(train_dataset,input_dim,output_dim)
    accuracy=use_model(test_dataset,input_dim,output_dim)
    print(accuracy.item())















