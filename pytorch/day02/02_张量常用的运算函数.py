"""
演示常见的运算函数：
    涉及到的函数有：
    max(),min(),sum(),mean(),这些都有dim参数，也就是维度的意思
    sqrt(),pow(),exp(),log(),log2(),log10()

"""
import torch
torch.manual_seed(1)
t1=torch.randint(1,10,(2,3,4))
t2=t1.type(torch.float)
print(t1)
print(f"t2:{t2.dtype}:{t2}")
#计算第一维度的求和
print(torch.sum(t1,dim=1))
print(torch.sum(t1,dim=2))
print(torch.sum(t1,dim=0))

#计算指定维度的max,min
print(torch.max(t1,dim=1))
print(torch.min(t1,dim=1))
print(torch.max(t1,dim=0))
print(torch.min(t1,dim=0))
print(torch.max(t1,dim=2))
print(torch.min(t1,dim=2))

#计算指定维度的平均值
print(torch.mean(t2,dim=1))
print(torch.mean(t2,dim=0))
print(torch.mean(t2,dim=2))

#开根号
t3=torch.sqrt(t2)
print(t3)
#n次方
t4=torch.pow(t2,3)
print(t4)
#指数
t5=torch.exp(t2)

print(t5)
#取对数
t6=torch.log(t5)
print(t6)
t7=torch.log2(t2)
print(t7)