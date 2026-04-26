import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# 新增：加载 Qwen 预训练模型
from transformers import AutoModelForCausalLM,AutoTokenizer

#不是构造参数，而是：LoRALinear 继承：PyTorch 的 nn.Module
class LoRALinear(nn.Module):
    # 原来写法：自己传入 in_features 和 out_features，然后新建 W
    # def __init__(self, in_features, out_features, r=8, alpha=16, bias=True):

    # 修改后：传入一个已经存在的 nn.Linear 层
    #old_linear: nn.Linear  的含义是说：old_linear是nn.Linear类型的对象,: nn.Linear是类型提示（type hint
    def __init__(self, old_linear: nn.Linear, r=8, alpha=16):
        super().__init__()

        # 原来的写法：自己创建空矩阵 W，然后初始化
        # self.weight = nn.Parameter(torch.empty(out_features, in_features))
        # nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        # self.weight.requires_grad = False
        #
        # if bias:
        #     self.bias = nn.Parameter(torch.zeros(out_features))
        #     self.bias.requires_grad = False
        # else:
        #     self.bias = None

        # 新写法：直接使用预训练 Linear 的 weight 和 bias
        self.weight = old_linear.weight
        self.weight.requires_grad = False

        if old_linear.bias is not None:
            self.bias = old_linear.bias
            self.bias.requires_grad = False
        else:
            self.bias = None

        # old_linear.weight.shape = [out_features, in_features]
        out_features, in_features = self.weight.shape

        # LoRA A 矩阵: [r, in_features]
        self.A = nn.Parameter(torch.randn(r, in_features) * 0.01)

        # LoRA B 矩阵: [out_features, r]
        self.B = nn.Parameter(torch.zeros(out_features, r))

        # 缩放系数
        self.scaling = alpha / r

    def forward(self, x):
        # 原始线性变换：xW^T + b
        original = F.linear(x, self.weight, self.bias)

        # LoRA 增量：ΔW = BA
        delta_w = self.B @ self.A

        # LoRA 输出：(alpha/r)* x(BA)^T
        lora_output = F.linear(x, delta_w) * self.scaling

        return original + lora_output

class MultiHeadAttentionWithLoRA(nn.Module):
    # 原来的写法：
    # def __init__(self, d_model=512, num_heads=8, dropout=0.1, r=8, alpha=16):

    # 修改后：传入真实预训练模型中的某一层 attention
    def __init__(self, pretrained_attn, d_model=512, num_heads=8, dropout=0.1, r=8, alpha=16):
        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.h = num_heads
        self.d_k = d_model // num_heads

        # 原来的写法：直接创建 LoRA 层
        # self.q_linear = LoRALinear(d_model, d_model, r=r, alpha=alpha)
        # self.k_linear = nn.Linear(d_model, d_model)
        # self.v_linear = LoRALinear(d_model, d_model, r=r, alpha=alpha)
        # self.o_linear = nn.Linear(d_model, d_model)

        # 原来的模拟写法：先创建普通 Linear，模拟“已有预训练权重”
        # 注意：这不是真实预训练模型，因为这里的权重还是随机初始化的
        # q_old = nn.Linear(d_model, d_model)
        # k_old = nn.Linear(d_model, d_model)
        # v_old = nn.Linear(d_model, d_model)
        # o_old = nn.Linear(d_model, d_model)

        # 新写法：从真实 Qwen attention 层中取已经预训练好的权重
        # Qwen/LLaMA 类模型的 attention 里一般就是这四个名字
        q_old = pretrained_attn.q_proj
        k_old = pretrained_attn.k_proj
        v_old = pretrained_attn.v_proj
        o_old = pretrained_attn.o_proj

        # 只给 Q 加 LoRA
        #不是直接创建 W 和 delta_w，而是：已有的 v_old.weight 当作原始 W 保存起来，同时在 LoRALinear 内部创建 A、B；
        # 等 forward 时再用 B @ A 算出 delta_w
        self.q_linear = LoRALinear(q_old, r=r, alpha=alpha)

        # K 不加 LoRA，直接保留预训练层
        self.k_linear = k_old

        # 只给 V 加 LoRA
        self.v_linear = LoRALinear(v_old, r=r, alpha=alpha)

        # O 不加 LoRA，直接保留预训练层
        self.o_linear = o_old

        self.dropout = nn.Dropout(dropout)

        # 冻结所有参数
        for name, param in self.named_parameters():
            param.requires_grad = False

        # 只打开 Q 和 V 的 LoRA 参数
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


if __name__ == "__main__":

    model_name = "Qwen/Qwen2.5-0.5B"
#trust_remote_code=True 本质是：允许 transformers 下载并执行模型仓库里的 Python 模型定义文件，
# 因为某些模型结构不是 transformers 内置的

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    # device = "cuda"
    # │
    # ▼
    # model.to(device)
    # │
    # ▼
    # 模型参数搬到GPU显存
#自动检测你的电脑有没有可用 GPU（CUDA），只是变量赋值，不代表模型已经上 GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
#真正的模型上gpu
    model = model.to(device)
    model.eval()

    text = "你好，请介绍一下LoRA"
#输入也必须上gpu
    #
    inputs = tokenizer(text, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    outputs = model.generate(
        **inputs,
        max_new_tokens=100
    )

    print(tokenizer.decode(outputs[0], skip_special_tokens=True))

