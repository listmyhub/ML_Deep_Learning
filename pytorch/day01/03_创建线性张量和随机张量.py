"""
创建线性张量和随机张量
涉及到的函数有：
    arrange(),linspace()
    random.initial_seed(),random.mamual_seed()
    rand(),randn()
    randint()
"""
import torch


#定义演示函数，创建线性张量
def dm01():
    t1=torch.arange(1,10,2)
    print(t1)
    t2=torch.linspace(1,10,3)
    print(t2)
#定义演示函数，创建随机张量
def dm02():
    torch.random.manual_seed(1)
    t3=torch.randint(1,10,(3,4))
    print(t3)
    t4=torch.randn((3,4))
    print(t4)
    t5=torch.rand((3,4))
    print(t5)

if __name__=="__main__":
    # dm01()
    dm02()