"""
演示张量的创建：
    tensor():根据指定的数据创建张量
    Tensor()：不仅可以根据指定的数据创建，同时也可以根据形状来创建
    Inttensor(),floattensor()：根据数据的类型创建，当数据不一致时，会自动进行转换。
"""
from torch import Tensor,tensor,IntTensor,FloatTensor
import numpy as np
def dm01():
    #场景1：创建常量张量
    # t1=tensor(1)
    t1=Tensor(2)
    print(f"t1:{t1},type:{type(t1)}")
    #场景2：list转成张量
    lst=[[1,2,3],[4,5,6],[7,8,9]]
    # t2=tensor(lst)
    t2=Tensor(lst)
    print(f"t2:{t2},type:{type(t2)}")
    #场景3：numpy类型转成张量
    a=np.random.randint(0,10,size=(3,4))
    # t3=tensor(a)
    t3=Tensor(a)
    print(f"t3:{t3},type:{type(t3)}")
    #场景4：根据形状来创建张量
    t4=Tensor(2,3,4)
    print(f"t4:{t4},type:{type(t4)}")
    #场景5：创建指定类型的张量
    t5=IntTensor([1.,2.,3.,4.,5.,6.])
    print(f"t5:{t5},type:{type(t5)}")




if __name__ == '__main__':
    dm01()