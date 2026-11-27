"""
演示改变张量形状的函数
涉及到的函数有：
    reshape(),只改变形状，并不改变张量的内容
    squeeze(),将维数为1的删掉，也就是降维
    unsqueeze(),升维，在指定的维数上升维
    transpose(),两两之间交换维数
    permute(),可以任意交换维度
    view（），也可以交换维度，但是只能针对连续存储的张量
    contiguous(),将不连续的张量转成连续的张量
    is_contiguous(),判断是否连续
"""
import torch

torch.manual_seed(1)

#定义函数，展示改变形状reshape
def dm01():
    t1=torch.randint(1,10,(3,2))
    print(f"t1:{t1},shape:{t1.shape},row:{t1.shape[0]},col:{t1.shape[1]}")
    t2=t1.reshape(2,3)
    print(f"t2:{t2},shape:{t2.shape},row:{t2.shape[0]},col:{t2.shape[1]}")

#定义函数，展示升维和降维
def dm02():
    t1=torch.randint(1,10,(3,2))
    t2=t1.unsqueeze(0)
    print(f"t2:{t2},shape:{t2.shape}")
    t3=t1.unsqueeze(1)
    print(f"t3:{t3},shape:{t3.shape}")
    t4=t1.unsqueeze(2)
    print(f"t4:{t4},shape:{t4.shape}")
    t5=torch.randint(1,10,(1,2,1,4,1,1,1))
    print(f"t5:{t5},shape:{t5.shape}")
    t6=t5.squeeze()
    print(f"t6:{t6},shape:{t6.shape}")
#定义函数，展示交换维数，transpose,permute,view,contiguous
def dm03():
    t1=torch.randint(1,10,(2,3,4))
    print(f"t1:{t1},shape:{t1.shape}")
    t2=t1.transpose(0,2)
    print(f"t2:{t2},shape:{t2.shape}")
    t3=t1.permute(2,1,0)
    print(f"t3:{t3},shape:{t3.shape}")
    print(t1.is_contiguous())
    t4=t1.view(3,2,4)
    print(f"t4:{t4},shape:{t4.shape}")
    print(t2.is_contiguous())
    t5=t2.contiguous()
    print(f"t5:{t5},shape:{t5.shape}")
    t6=t5.view(3,2,4)
    print(f"t6:{t6},shape:{t6.shape}")




if __name__=="__main__":
    # dm01()
    # dm02()
    dm03()