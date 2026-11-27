"""
修改指定张量的类型
涉及到的函数：
    dtype:查看的是张量元素的类型
    type:查看的是张量类型
    现在需要对张量元素类型进行修改，两种方式：
    type()
    half():float16
    float():float32 默认类型
    double():float64
    int():int32
    short():int16
    long():int64  默认
"""
import torch


def dm01():
    torch.manual_seed(1)
    t1=torch.randint(1,16,(3,4))
    print(f"t1:{t1},{t1.dtype},{type(t1)}")
    #将其修改为float类型
    t2=t1.type(torch.int32)
    print(f"t1:{t2},{t2.dtype},{type(t2)}")
    t3=t2.type(torch.float16)
    print(f"t3:{t3},{t3.dtype},{type(t3)}")
    t4=t3.type(torch.float32)
    print(f"t4:{t4},{t4.dtype},{type(t4)}")
    t5=t4.type(torch.float64)
    print(f"t5:{t5},{t5.dtype},{type(t5)}")

if __name__=="__main__":
    dm01()
