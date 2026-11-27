"""
张量之间的运算，+，-，*，/
涉及到的函数：
    add(),sub(),mul(),div(),neg()
    add_(),sub_(),mul_(),div_(),neg_()
"""
import torch

t1=torch.tensor([1,2,3,4,5,6,7,8,9])
t1.type(torch.float32)
t2=t1.add(10)
print(t2)
t1.add_(10)
print(f"t1+10:{t1}")
t3=t1.sub(10)
t1.sub_(10)
print(f"t1-10:{t1}")
print(t3)
t4=t1.mul(10)
t1.mul_(10)
print(f"t1*10:{t1}")
print(t4)
t5=t1.div(10)
# t1.div_(10)
# print(f"t1/10:{t1}")
print(t5)
t6=t1.neg()
print(t6)
t1.neg_()
print(f"t1取反：{t1}")
