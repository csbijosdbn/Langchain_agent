import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, r=8, alpha=16, bias=True):
        super().__init__()
        # 原始大矩阵 W，冻结不训练
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.weight.requires_grad = False
        # bias 也可以冻结
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
            self.bias.requires_grad = False
        else:
            self.bias = None
        # LoRA A 矩阵
        # A: [r, in_features]
        self.A = nn.Parameter(torch.randn(r, in_features) * 0.01)
        # LoRA B 矩阵
        # B: [out_features, r]
        self.B = nn.Parameter(torch.zeros(out_features, r))
        # 缩放系数
        self.scaling = alpha / r

    def forward(self, x):
        # 原始线性变换：xW^T + b
        original = F.linear(x, self.weight, self.bias)
        # LoRA 增量：x(BA)^T
        delta_w = self.B @ self.A
        lora_output = F.linear(x, delta_w) * self.scaling
        return original + lora_output

class MultiHeadAttentionWithLoRA(nn.Module):

    # 初始化函数：
    # d_model = 总特征维度（例如512）
    # num_heads = 头数（例如8）
    # dropout = dropout概率
    def __init__(self, d_model=512, num_heads=8, dropout=0.1):
        # 调用父类初始化
        super().__init__()
        # 保证 d_model 可以平均分给多个头
        # 数学上要求：
        # d_model % num_heads == 0
        # 否则每个头维度不一致
        assert d_model % num_heads == 0
        # 保存总维度 d_model
        # d_model = 512
        self.d_model = d_model
        # 每个头的维度：
        # d_k = d_model / num_heads
        # 若512维 + 8头：
        # d_k = 64
        # 数学公式：
        # d_k = d_model / h
        self.d_k = d_model // num_heads
        # 保存头数 h
        self.h = num_heads
  #      定义四个原始矩阵
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.o_linear = nn.Linear(d_model, d_model)

        # dropout层，用于防止过拟合
        self.dropout = nn.Dropout(dropout)

    # 前向传播函数
    #
    # q,k,v:
    # 输入张量
    # 自注意力中：
    # q=k=v=x@W_Q,K,V
    # 输入维度：
    # (batch_size, seq_len, d_model)
    # 如果4个token：
    # (1,4,512)
    def forward(self, q, k, v, mask=None):

        # batch_size = batch大小
        #
        # 如果一次输入1句话：
        # batch_size = 1
        batch_size = q.size(0)
# 第一步：线性映射生成Q # 数学公式：# Q = X W_Q+bias# 输入：# (1,4,512) # 输出： # (1,4,512)
        q = self.q_linear(q)
        k = self.k_linear(k)
        v = self.v_linear(v)
        # 第二步：拆分多头
        # view:# 把512拆成8×64 # 原始#(1,4,512)# 变成： # (1,4,8,64) # 含义：
        # 4个token，h是头数，每个token分8头，每头64维
        q = q.view(batch_size, -1, self.h, self.d_k)
        # transpose:
        # 调整维度顺序
        # 从：
        # (1,4,8,64)
        # 到： # (1,8,4,64)
        # 含义：
        # batch, head, token, feature
        # 因为attention，计算要求：每个头独立计算。 所以维度顺序必须是：
        # (batch, head, token, feature)：(1,8,4,64)
        # 现在q的含义：1个batch，8个头，每个头4个token，每个token 64维
        q = q.transpose(1, 2)
        # K同样拆头
        k = k.view(batch_size, -1, self.h, self.d_k)
        k = k.transpose(1, 2)
        # V同样拆头
        v = v.view(batch_size, -1, self.h, self.d_k)
        v = v.transpose(1, 2)
        # 第三步：计算注意力分数
        # scores = Q K^T / sqrt(d_k)
        # Q: (1,8,4,64)# K^T: # (1,8,64,4)# # 输出：# (1,8,4,4)#
        # 每个头都有一个4×4注意力矩阵
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        # mask机制（可选）
        # 用于屏蔽未来token或padding
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        # 第四步：softmax
        # Attention(Q,K,V)=softmax(scores)V
        # softmax沿最后一维：
        # 每行归一化
        attention = F.softmax(scores, dim=-1)
        # dropout
        attention = self.dropout(attention)

        # 第五步：加权求和
        # 数学公式：
        # output = attention × v
      # attention:
        # (1,8,4,4)
        # V:(1,8,4,64)  输出：(1,8,4,64)
        output = torch.matmul(attention, v)
        # 第六步：拼接多个头
        # transpose:
        # 从：(1,8,4,64)到：(1,4,8,64)
        output = output.transpose(1, 2)
        # contiguous: 保证内存连续
        output = output.contiguous()
        # reshape:
        # 拼回512维 # 从：# (1,4,8,64) # 到： # (1,4,512)
#view 里有几个参数，就说明你想把张量变成几维。
        output = output.view(batch_size, -1, self.d_model)
        # 第七步：输出线性层
        # Concat(head_1,...,head_h) W_O
#Output = Concat(head1​, …, headh​)WO​+bO​
        output = self.o_linear(output)

        return output, attention


