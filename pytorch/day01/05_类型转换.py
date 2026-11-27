"""
需要掌握：
    numpy与张量之间的相互转换
    标量张量与数字之间的转换
涉及到的函数：
    Tensor.numpy(),这是共享内存，可以使用copy避免修改
    from_numpy(),可以将array转成张量，也可以直接用tensor函数转
    item（），将标量张量转成数字
"""
import torch


def dm01():
    torch.manual_seed(1)
    t1=torch.randint(0,10,(3,4))
    t2=t1.numpy().copy()
    print(f"t2:{t2},{t2.dtype},{type(t2)}")
    t3=torch.from_numpy(t2)
    print(f"t3:{t3},{t3.dtype},{type(t3)}")
    t4=torch.tensor(t2)
    print(f"t4:{t4},{t4.dtype},{type(t4)}")
    t5=torch.tensor(1)
    print(t5.item())

if __name__=="__main__":
    dm01()
