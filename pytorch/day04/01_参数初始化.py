"""
神经网络参数初始化：避免梯度消失、梯度爆炸；提升收敛速度；破除对称性
    一共有七种方式：
    全0初始化、全1初始化、固定值初始化：优点是操作简单，训练简单。缺点是不能够打破神经元对称
    随机初始化，正态初始化、kaiming初始化、xavier初始化：能够打破对称性

"""
import torch.nn as nn

#全零初始化,全1初始化，固定值初始化
# linear=nn.Linear(3,5)
# # nn.init.zeros_(linear.weight)
# # nn.init.zeros_(linear.bias)
# # nn.init.ones_(linear.weight)
# # nn.init.ones_(linear.bias)
# nn.init.constant_(linear.weight,8)
# nn.init.constant_(linear.bias,8)
# print(linear.weight.data)
# print(linear.bias.data)

#随机初始化，正态分布初始化、kaiming初始化、xavier初始化
linear=nn.Linear(3,5)
#随机初始化，生成[0,1]之间的数
# nn.init.uniform_(linear.weight)
# nn.init.uniform_(linear.bias)
#正态分布初始化，均值为零，标准差为1的数据
# nn.init.normal_(linear.weight)
# nn.init.normal_(linear.bias)
#kaiming初始化，用于ReLu激活函数，以及其变形
# nn.init.kaiming_normal_(linear.weight)
# nn.init.kaiming_uniform_(linear.weight)
#xazier初始化,用于sigmoid和tanh激活函数的时候，避免梯度消失的情况
nn.init.xavier_uniform_(linear.weight)
# nn.init.kaiming_normal_(linear.bias)
print(linear.weight)
# print(linear.bias)