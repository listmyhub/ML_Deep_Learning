"""
梯度下降方法优化：
    由于直接使用梯度进行更新权重，可能会遇到鞍点导致不动，也是梯度很小的时候，更新太慢
因此有两种角度进行优化，从学习率的角度和梯度的角度进行优化
    优化方法有：
        mounment动量法，AdaGrad,RMSprop,Adam
        动量法：采用指数加权平均，在当前梯度的基础上，再对历史梯度进行加权，这样做可以避免当梯度为0时，权重不再更新了
        AdaGrad:自适应学习率，通过求历史和现在的梯度的平方和来修改学习率
            学习率=学习率/sqrt(平方和）+小常数
            缺点：过早的降低学习率，很难找到最优点。
        RMSprop:在自适应学习率的基础上，不再是仅仅依靠历史梯度和现在梯度的平方和，而是采用指数加权的平方和，优先考虑就近的历史梯度
        Adam:自适学习率和动量法结合，同时改变学习率和梯度
            st^=st/(1-B1^t)  vt^=vt/(1-B2^t)

"""
import torch
import torch.nn as nn

#创建权重模拟
w=torch.tensor([1.0],requires_grad=True,dtype=torch.float)
#创建优化器(momentum)
# optimizer=torch.optim.SGD([w],lr=0.01,momentum=0.9)
# optimizer=torch.optim.Adagrad([w],lr=0.01)
# optimizer=torch.optim.RMSprop([w],lr=0.01,alpha=0.9)
optimizer=torch.optim.Adam([w],lr=0.01,betas=(0.9,0.999))
for epoch in range(2):
    # 创建损失函数
    loss = w ** 2 / 2
    #梯度清零
    optimizer.zero_grad()
    #计算梯度
    loss.backward()
    optimizer.step()
    #打印更新后权重，以及梯度
    print(f"w:{w.data},wgrad:{w.grad.data}")