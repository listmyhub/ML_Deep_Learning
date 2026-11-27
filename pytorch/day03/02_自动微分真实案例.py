"""
演示自动微分真实案例，不在自定义损失函数，利用真实函数
"""
#导包
import torch
torch.manual_seed(1)
#定义特征数据
x=torch.ones(3,4) #三个样本，四个特征
#定义真实标签
y=torch.zeros(3,2) #三个样本，两个真实值

#定义初始权重值,偏置
w=torch.randn((4,2),requires_grad=True)
print(w)
b=torch.randn(2,requires_grad=True)
print(b)

#定义预测值
y_pre=x@w+b
print(y_pre)

#定义损失函数
l=torch.nn.MSELoss()
loss=l(y,y_pre)
print(f"开始：w:{w},b:{b},loss:{loss}")
# #自动微分
# loss.backward()
# print(w.grad)
# print(b.grad)
#循环更新权重和偏置
for i in range(100):
    if w.grad is not None:
        w.grad.zero_()
    if b.grad is not None:
        b.grad.zero_()
    loss.backward()
    w.data=w.data-0.01*w.grad
    b.data=b.data-0.01*b.grad
    y_pre = x @ w + b
    loss = l(y, y_pre)
    print(f"第{i+1}次循环：w:{w},b:{b}，loss:{loss}")







