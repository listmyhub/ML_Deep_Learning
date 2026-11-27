"""
演示自动微分，通过循环，更新权重，降低损失

"""
import torch

#定义初始权重
w=torch.tensor(10,requires_grad=True,dtype=torch.float)

#定义损失函数
loss=3*w**2+10
print(f"开始：初始权重:{w:.5f},0.01*梯度：无，loss:{loss:.5f}")

#循环更新权重
for i in range(100):
    loss=3*w**2+10
    #权重清零
    if w.grad is not None:
        w.grad.zero_()
    #自动微分
    loss.sum().backward()
    #更新权重
    w.data=w.data-0.01*w.grad
    # 打印权重以及损失变化
    print(f"第{i+1}次循环：权重w:{w.data:.5f}，0.01*梯度grad:{0.01*w.grad:.5f},loss:{3*w**2+10:.5f}")
#打印最终结果：
print(f"最终结果：权重w:{w.data:.5f},grad:{w.grad},loss:{3*w**2+10:.5f}")


