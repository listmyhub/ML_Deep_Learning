"""
池化层：
    用于降维，减小计算量
有两种方式：
    最大池化
    平均池化
"""
import torch


def dm01():
    img=torch.tensor([
        [
            [1,2,3],
            [4,5,6],
            [7,8,9]
        ]
    ])
    print(img,img.shape)
    #最大池化
    pool1=torch.nn.MaxPool2d(2,1)
    result=pool1(img)
    print(result,result.shape)
    #平均池化
    pool2=torch.nn.AvgPool2d(2,1)
    result1=pool2(img)
    print(result1,result1.shape)


if __name__=="__main__":
    dm01()
