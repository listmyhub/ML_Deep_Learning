"""
演示张量拼接操作
涉及到的函数有：
    cat():不会增加维度，除了指定的拼接维数外，其他保持一致
    stack():会增加维度，所有维数都得保持一致
"""
import torch
torch.manual_seed(1)
t1=torch.randint(1,10,(2,3))
print(f"t1:{t1},shape:{t1.shape}")
t2=torch.randint(1,10,(2,3))
print(f"t2:{t2},shape:{t2.shape}")

#cat()拼接
# t3=torch.cat([t1,t2],dim=0)
# print(f"t3:{t3},shape:{t3.shape}")
# t4=torch.cat([t1,t2],dim=1)
# print(f"t4:{t4},shape:{t4.shape}")
# t5=torch.cat([t1,t2],dim=2)
# print(f"t5:{t5},shape:{t5.shape}")

#stack()拼接
t6=torch.stack([t1,t2],dim=0)
print(f"t6:{t6},shape:{t6.shape}")
t7=torch.stack([t1,t2],dim=1)
print(f"t7:{t7},shape:{t7.shape}")
t8=torch.stack([t1,t2],dim=2)
print(f"t8:{t8},shape:{t8.shape}")