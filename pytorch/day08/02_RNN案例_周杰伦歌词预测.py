"""
RNN案例：
RNN神经网络包括三层：嵌入层：将词转成向量
                RNN层：将词向量转换成当前的隐藏状态
                全连接层：通过线性求和得到一个词表的分布概率
    1.获取文本数据，分词得到词索引，词表
    2.数据预处理，构建数据集
    3.RNN模型建立，输入与隐藏的线性求和加激活函数得到当前的隐藏，根据当前隐藏来输出各词的概率，取最大的作为输出
    4.模型训练
    5.模型测试
"""
import time

#导包
import jieba
import torch
import torch.nn as nn
from torch.utils.data import DataLoader



#分词，转成词索引表
def split_words():
    #去重后的词unique_words,去重后的词数words_count，去重前所有的词
    all_words=[]
    unique_words=[]
    #按行读取文本数据，进行分词
    for line in open("./data/jaychou_lyrics.txt","r",encoding="utf-8"):
        split_words=jieba.lcut(line)
        all_words.extend(split_words)
        # print(split_words)
        for word in split_words:
            if word not in unique_words:
                unique_words.append(word)
    # print(unique_words)
    words_count=len(unique_words)
    # print(words_count)
    #构建索引词表
    word_to_index={word:i for i,word in enumerate(unique_words)}
    # print(word_to_index)
    #将所有句子转成用索引替换
    index_words=[]
    for word in all_words:
        index_words.append(word_to_index[word])
    # print(index_words)
    return unique_words,word_to_index,words_count,index_words

#定义一个数据集类，用于后续的训练
class Lyrics(torch.utils.data.Dataset):
    def __init__(self,index_words,num_words):
        #词索引表
        self.index_words=index_words
        #每个句子的词的数量
        self.num_words=num_words
        #词的总数
        self.words_count=len(self.index_words)
        #句子的数量
        self.number=self.words_count//self.num_words

    def __len__(self):
        return self.number
    def __getitem__(self, index):
        #避免index超出了范围
        start=min(max(index,0),self.words_count-self.num_words-1)
        end=start+self.num_words
        #输入值
        x=self.index_words[start:end]
        #输出值
        y=self.index_words[start+1:end+1]
        #返回张量形式
        return torch.tensor(x),torch.tensor(y)


#搭建RNN神经网络
class RNN(torch.nn.Module):
    def __init__(self,words_count):
        #初始化父类成员
        super().__init__()
        #搭建嵌入层
        self.emd=nn.Embedding(words_count,128)
        #搭建rnn层
        self.rnn=nn.RNN(128,384,2)
        #搭建全连接层
        self.fc=nn.Linear(384,words_count)
    def forward(self,inputs,hidden):
        #将词转换成向量
        emds=self.emd(inputs) #格式：（每批所包含的句子数，句子词数，词的维度）
        #由于rnn的输入格式是（句子词数，batch_size,词的维度)
        emds=emds.transpose(0, 1)
        output,hidden=self.rnn(emds,hidden)
        output=self.fc(output.reshape(-1,output.shape[-1]))
        return output,hidden
    #隐藏层初始化
    def init_hidden(self,batch_size):
        hidden=torch.zeros(2,batch_size,384)
        return hidden

#模型训练
def train(Datasets,words_count):
    #封装加载器
    train_datasets=DataLoader(Datasets,batch_size=8,shuffle=True)
    #初始化模型
    model=RNN(words_count)
    #创建损失函数
    criterion=nn.CrossEntropyLoss()
    #创建优化器
    optimizer=torch.optim.Adam(model.parameters(),lr=0.001)
    #定义参数，循环轮数，以及每轮的平均损失
    epochs=20
    for epoch in range(epochs):
        start=time.time()
        total_loss = 0
        batch_num = 0
        for x_train,y_train in train_datasets:
            hidden=model.init_hidden(x_train.shape[0])
            output,hidden=model(x_train,hidden)
            # print(output.shape)
            y_train=torch.transpose(y_train,0,1).reshape(shape=(-1,))
            loss=criterion(output,y_train)
            #梯度清零+反向传播+更新参数
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss+=loss.item()
            batch_num+=1
        print(f"第{epoch+1}轮：平均误差：{total_loss/batch_num},时间：{time.time()-start:.2f}s")
    # summary(model,input_size=(32,5,128))
    torch.save(model.state_dict(),"./model/lyrics.pth")
#模型测试
def evaluate(word,unique_words,word_to_index,words_count,sentence_length):
    model=RNN(words_count)
    model.load_state_dict(torch.load("./model/lyrics.pth"))
    idx=word_to_index[word]
    sentence=[idx]
    hidden=model.init_hidden(1)
    for i in range(sentence_length):
        output,hidden=model(torch.tensor([[idx]]),hidden)
        idx=torch.argmax(output)
        sentence.append(idx.item())
    print(sentence)
    for k in sentence:
        print(unique_words[k],end="")













if __name__=="__main__":
    unique_words,word_to_index,words_count,index_words=split_words()
    # print(unique_words)
    # print(word_to_index)
    # print(words_count)
    # print(index_words)
    # L=Lyrics(index_words,5)
    # print(len(L))
    # print(L[1])
    # rnn=RNN(words_count)
    # for name,param in rnn.named_parameters():
    #     print(name)
    #     print(param.size())
    # datasets=Lyrics(index_words,24)
    # train(datasets,words_count)
    evaluate("思念",unique_words,word_to_index,words_count,sentence_length=50)