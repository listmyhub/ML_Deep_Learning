"""
创建全0，1的张量，以及创建指定值的张量
torch.zeros() torch.zeros_like()
torch.ones() torch.ones_like()
torch.full() torch.full_like()
"""
import torch


def dm01():
    #创建全0 张量
    t1=torch.zeros(2,3,4);
    t2=torch.zeros_like(t1);
    print(t1)
    print(t2)
    #创建全1 张量
    t3=torch.ones(2,3,4)
    print(t3)
    t4=torch.ones_like(t3)
    print(t4)
    #创建指定数的张量，例如全2 的张量
    t5=torch.full(size=(2,3,4),fill_value=2.)
    print(t5)
    t6=torch.full_like(t5,2.)
    print(t6)


if __name__ == '__main__':
    dm01()