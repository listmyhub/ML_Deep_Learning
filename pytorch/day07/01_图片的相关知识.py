"""
图像类别：
    二值图:像素为0或1
    灰度图：像素为0-255之间，单通道
    索引图：单通道，每个像素值范围：0-255，每个像素时颜色图的索引
    RBG图：三通道，红蓝绿
三个基础的API:
    imread：加载图像
    imshow:展示图像
    imsave:保存图像
"""
import matplotlib.pyplot as plt
import torch


def dm01():
    #加载图像：
    img1=plt.imread("./img/美女图.jpg")
    print(img1.shape)
    # print(img1)
    plt.imshow(img1)
    plt.show()
    plt.imsave("./img/美女图2.jpg",img1)

def dm02():
    # img2=torch.full((1080,1800,3),255)
    img2=torch.zeros((1080,1800,3),dtype=torch.uint8)
    print(img2)
    plt.imshow(img2)
    plt.show()




if __name__=="__main__":
    # dm01()
    dm02()