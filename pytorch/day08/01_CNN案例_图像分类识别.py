"""
CNN:包含卷积层和池化层的神经网络，主要分成三部分，卷积层、池化层、全连接层
一般构建流程：
    1.数据获取
    2.构建CNN神经网络
    3.模型训练
    4.模型预测
"""
import time

#导包
import torch
import torch.nn as nn
from torchsummary import summary
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt
#数据获取
def creat_datasets():
    train_datasets=CIFAR10(root='./data',train=True,transform=ToTensor(),download=True)
    print(train_datasets)
    test_datasets=CIFAR10(root='./data',train=False,transform=ToTensor(),download=True)
    return train_datasets,test_datasets
#模型构建
class CNNmodel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cov1=nn.Conv2d(3,8,3,1,0)#32-3+0/1+1=30
        self.pool1=nn.MaxPool2d(2,2)#30-2=0/2+1=15
        self.cov2=nn.Conv2d(8,16,3,1,0)#15-3/1+1=13
        self.pool2=nn.MaxPool2d(2,2)#13-2/2+1=6
        #全连接层
        self.linear1=nn.Linear(576,120)
        self.linear2=nn.Linear(120,84)
        self.output=nn.Linear(84,10)
    def forward(self,x):
        x=self.pool1(torch.relu(self.cov1(x)))
        x=self.pool2(torch.relu(self.cov2(x)))
        #将x.shape=（16，6，6）转成一行的形状
        x=x.reshape(x.shape[0],-1)
        # print(x.shape)
        x=torch.relu(self.linear1(x))
        x=torch.relu(self.linear2(x))
        output=self.output(x)
        return output
#模型训练
def train(train_datasets):
    train_loader=torch.utils.data.DataLoader(train_datasets,batch_size=32,shuffle=True)
    #创建模型对象
    model=CNNmodel()
    #创建损失函数
    criterion=nn.CrossEntropyLoss()
    #创建优化器
    optimizer=torch.optim.Adam(model.parameters(),lr=0.001)
    #定义变量
    epoches=15
    #更新参数
    for epoch in range(epoches):
        total_loss = 0
        batch_num = 0
        start=time.time()
        for x_train,y_train in train_loader:
            model.train()
            #将x_train交换维度
            # x_train=x_train.permute(2,0,1)
            batch_num+=1
            y_pred=model(x_train)
            loss=criterion(y_pred,y_train)
            total_loss+=loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"第{epoch+1}轮：平均损失：{total_loss/batch_num},时间：{time.time()-start:.2f}s")
    torch.save(model.state_dict(),"./model/图片识别.pth")

def evaluate(test_datasets):
    test_loader=torch.utils.data.DataLoader(test_datasets,batch_size=16,shuffle=True)
    model=CNNmodel()
    model.load_state_dict(torch.load("./model/图片识别.pth"))
    correct=0
    for x_test,y_test in test_loader:
        # print(y_test.shape)
        print(x_test.shape)
        model.eval()
        y_pred=model(x_test)
        y_pred=torch.argmax(y_pred,dim=1)
        # print(y_pred.shape)
        correct+=(y_test==y_pred).sum()
    acc=correct/len(test_datasets)
    return acc







if __name__=="__main__":
    train_datasets,test_datasets=creat_datasets()
    # print(train_datasets.data.shape)
    # print(train_datasets.class_to_idx)
    # plt.imshow(train_datasets.data[20])
    # plt.title(train_datasets.targets[20])
    # plt.show()
    # CNN=CNNmodel()
    # summary(CNN,(3,32,32),batch_size=8)
    # train(train_datasets)
    acc=evaluate(test_datasets)
    print(acc)