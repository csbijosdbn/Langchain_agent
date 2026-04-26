import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, r=8, alpha=16, bias=True):
        super().__init__()

        # 原始大矩阵 W，冻结不训练。先申请一块内存（里面值未定义），再初始化
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.weight.requires_grad = False
        # bias 也可以冻结
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
            self.bias.requires_grad = False
        else:
            self.bias = None

        #定义和初始化是在同一行完成，Parameter说明这些是参数，可以更改
        # LoRA A 矩阵[r, in_features],A均值为0，标准差为0.01
        self.A = nn.Parameter(torch.randn(r, in_features) * 0.01)
        # LoRA B 矩阵: [out_features, r]，B为全零矩阵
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
    def __init__(self, d_model=512, num_heads=8, dropout=0.1, r=8, alpha=16):
        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.h = num_heads
        self.d_k = d_model // num_heads

        # 把普通 Linear 换成 LoRA Linear
        # Q 用 LoRA
        self.q_linear = LoRALinear(d_model, d_model, r=r, alpha=alpha)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = LoRALinear(d_model, d_model, r=r, alpha=alpha)
        self.o_linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        for name, param in self.named_parameters():
            param.requires_grad = False

        for name, param in self.named_parameters():
            if "q_linear.A" in name or "q_linear.B" in name:
                param.requires_grad = True
            if "v_linear.A" in name or "v_linear.B" in name:
                param.requires_grad = True

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)

        # 生成 Q K V
        q = self.q_linear(q)
        k = self.k_linear(k)
        v = self.v_linear(v)

        # 拆成多头
        q = q.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        k = k.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        v = v.view(batch_size, -1, self.h, self.d_k).transpose(1, 2)

        # 计算注意力分数
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)

        # attention 加权 V
        output = torch.matmul(attention, v)

        # 拼接多头
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, -1, self.d_model)

        # 输出线性融合
        output = self.o_linear(output)

        return output, attention


# ==========================
# 简单测试
# ==========================
if __name__ == "__main__":
    x = torch.randn(1, 4, 512)

    mha = MultiHeadAttentionWithLoRA(
        d_model=512,
        num_heads=8,
        r=8,
        alpha=16
    )

    output, attention = mha(x, x, x)

    print("output shape:", output.shape)
    print("attention shape:", attention.shape)

    trainable_params = sum(p.numel() for p in mha.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in mha.parameters())

    print("可训练参数量:", trainable_params)
    print("总参数量:", total_params)
