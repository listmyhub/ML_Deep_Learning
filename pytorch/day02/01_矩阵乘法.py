"""
演示矩阵之间的乘法
涉及到的方法有两种：
    @，或者用matmul()
"""
import torch

mat=torch.tensor([[1,2,3],[4,5,6],[7,8,9]])
mat1=torch.tensor([[1,2,3],[4,5,6],[7,8,9]])
mat2=mat@mat1
print(mat2)
mat3=mat.matmul(mat1)
print(mat3)
print(mat)

#对应位置相乘
mat4=mat*mat1
print(mat4)

#numpy点乘
mat5=mat.numpy()@mat1.numpy()
print(mat5)
mat6=mat.numpy().dot(mat1.numpy())
print(mat6)