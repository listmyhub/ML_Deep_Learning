"""
演示卷积计算特征图的API
卷积神经网络包含：输入层，卷积层，池化层，输出层
卷积层：通过卷积提取局部的特征
池化层：降维，减少特征
全连接层：用于预测，输出结果

"""
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
def dm01():
    img=plt.imread("./img/美女图.jpg")
    print(img,img.shape)
    #将这个图像转成（1，3，1080，1920）
    img=torch.tensor(img,dtype=torch.float)
    img=img.permute((2,0,1))
    print(img.shape)
    #升维
    img=img.unsqueeze(0)
    print(img.shape)
    img1=img[0]
    print(img1.shape)
    #卷积计算
    cov=nn.Conv2d(in_channels=3,out_channels=5,kernel_size=(3,3),stride=2)
    feature=cov(img1)
    print(feature.shape)
    feature1=feature.permute((1,2,0))
    print(feature1.shape,type(feature1))
    plt.imshow(feature1[:,:,4].detach().numpy())
    plt.show()
if __name__=="__main__":
    dm01()