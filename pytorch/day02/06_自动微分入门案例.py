"""
给定一个初始权重和损失函数，通过自动微分，来更新权重
更新权重公式：
    W新=W旧-学习率*梯度
"""
import torch

#给定初始权重W旧=10、
w=torch.tensor(10,requires_grad=True,dtype=torch.float32)

#给定损失函数
loss=2*w**2
print(loss)
# print(type(loss))
#自动微分
loss.sum().backward()
print(w.grad)

#更新权重
w.data=w.data-0.01*w.grad
print(w)