"""
案例：
    搭建神经网络
深度学习的基本流程：
    1.获取数据
    2.搭建神经网络
    3.模型训练
    4.模型测试
搭建神经网络模型流程：
    1。定义一个继承nn.module的类
    2.修改__init__函数，搭建模型
    3.定义forward函数，向前向传播
"""
import torch
#导包
import torch.nn as nn
from torchsummary import summary

#定义继承nn.Module的类
class Mymodel(nn.Module):
    def __init__(self):
        #初始化父类对象
        super().__init__()
        #定义隐藏层1
        self.linear1=nn.Linear(3,3)
        #定义隐藏层2
        self.linear2=nn.Linear(3,3)
        #定义输出层
        self.output=nn.Linear(3,2)
        #参数化初始化(可省略，因为在调用Linear时内部会自动初始化）
        #第一个隐藏层采用xavier
        nn.init.xavier_normal_(self.linear1.weight)
        nn.init.zeros_(self.linear1.bias)
        #第二层采用kaiming
        nn.init.kaiming_normal_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)
        #输出层采用默认的初始化方式

    #定义向前传播函数,x表示输入数据
    def forward(self,x):
        #第一层加权求和+sigmoid激活函数
        x=torch.sigmoid(self.linear1(x))
        #第二层加权求和+relu激活函数
        x=torch.relu(self.linear2(x))
        #输出层，加权求和+softmax()
        x=torch.softmax(self.output(x),dim=1)
        return x


#模型测试
def train():
    #创建模型对象
    my_model=Mymodel()
    # print(my_model)
    #创建输入数据
    x=torch.randn(10,3)
    print(x)
    # print(x.requires_grad)
    #模型预测
    output=my_model(x)
    print(output)
    # print(output.shape)
    # print(output.requires_grad)
    print("-"*30)

    summary(my_model,input_size=(10,3))
    for name,param in my_model.named_parameters():
        print(name)
        print(param)



if __name__=='__main__':
    train()






