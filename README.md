# ParDepth（Parallel Depth）v0.1.0

**[简体中文](./README.md) | [English](./README_EN.md)**

## 1. 研究动机

从 RNN、LSTM、GRU 到 Transformer，序列方向的信息交互逐渐从递归状态传递转向并行注意力计算。这一变化既改变了训练的并行方式，也改变了信息交互的方式。

Transformer 的 Block 仍按深度串行执行。Attention Residuals 等工作将注意力机制引入深度方向，同时保留了串行 Block 的计算范式。

能否把一部分原本沿深度串行执行的计算预算，重新分配给同一 Token 上的深度并行计算？ParDepth（Parallel Depth）由此出发。

## 2. 架构设计

![标准 Transformer 与 ParDepth 的架构对照](./assets/architecture.svg)

收集全部串行 Block 的完整输出状态，按深度排列为输入 `S[B, T, L, D]`。其中 `B` 是批大小，`T` 是序列长度，`L` 是深度槽位数，`D` 是隐藏宽度。每个槽位独立使用 Pre-RMSNorm 和 Q、K、V、Gate、O 投影。Depth RoPE 按槽位位置作用于 Q 和 K。注意力仅在同一 Token 内沿深度双向计算，逐元素 Sigmoid Gate 作用于合头结果，并在 O 投影之前相乘。

对同一个 Token，下面省略批与 Token 下标。注意力权重在每个 head 内单独计算，单头维度为 $d_h$。

$$
\begin{aligned}
z_\ell &= \operatorname{RMSNorm}_\ell(S_\ell), \qquad
(q_\ell,k_\ell,v_\ell,g_\ell)
= (z_\ell W_\ell^Q,z_\ell W_\ell^K,z_\ell W_\ell^V,z_\ell W_\ell^G),\\
a_{\ell m} &= \operatorname{softmax}_{m}
 \left(\frac{\langle \operatorname{RoPE}_{\ell-1}(q_\ell),
                         \operatorname{RoPE}_{m-1}(k_m)\rangle}{\sqrt{d_h}}\right),\\
U_\ell &= S_\ell + \left(\operatorname{ConcatHeads}\!\left(\sum_m a_{\ell m}v_m\right)
                 \odot \sigma(g_\ell)\right) W_\ell^O,\\
F &= \operatorname{Concat}(U_1,\ldots,U_L)W_F,\\
n &= \operatorname{RMSNorm}(F), \qquad
Y = F + \big(\operatorname{SiLU}(nW_g)\odot(nW_u)\big)W_d .
\end{aligned}
$$

各槽位做完注意力残差后，将完整槽位状态拼接，通过无偏置 Linear Fusion 将 $LD$ 维投影为 $D$ 维。随后应用单个 Pre-RMSNorm SwiGLU，默认中间宽度为 $8D/3$，并加上融合状态形成 FFN 残差。模块输出 `Y[B, T, D]`，可交给外部模型的最终归一化和 LM Head。

## 3. 工程价值

- ParDepth 无需跨 Token 持久化 KV Cache。用它替代部分串行层时，在每层 KV 形状及其余配置相同的条件下，串行注意力的 KV Cache 随串行层数线性减少。
- Prefill 只需要末位 Logits 时，可在收集末位的所有 Block 状态后，仅对该位置运行 ParDepth。跳过其他位置的 ParDepth 计算不会改变末位的数学结果。
- 独立的槽位投影可以打包成 Batched GEMM，将一部分原本需要串行执行的计算预算转移至深度并行计算。

## 4. 使用方法

在项目根目录安装依赖并运行 CPU 示例及测试。

```bash
python -m pip install -r requirements.txt
python -m examples.basic_usage
python -m unittest discover -s tests -v
```

```python
import torch
from pardepth import ParallelDepthDecoder

decoder = ParallelDepthDecoder(width=96, depth=4, heads=2, head_dim=32, intermediate=256)
states = torch.randn(2, 16, 4, 96)  # [B, T, L, D]
output = decoder.reference(states)  # [2, 16, 96]
```

`reference()` 使用显式 PyTorch 投影与 Softmax，可用于 CPU。CUDA 路径需要支持 BF16 FlashAttention 的 CUDA 版 PyTorch，以及提供融合 Gate/Up SwiGLU 的 Liger Kernel。模型权重为 FP32 时，在 `with torch.autocast("cuda", dtype=torch.bfloat16):` 作用域内调用 `decoder(states)`。若直接使用 BF16 输入而不启用 autocast，先将模型权重也转为 BF16。CUDA 路径显式选择 FlashAttention。

已核验的 CUDA 环境使用 PyTorch `2.12.1+cu130`、CUDA `13.0` 和 Liger Kernel `0.8.5`。

```bash
python -m pip install "liger-kernel==0.8.5"
python -m examples.basic_usage --cuda
```

## 5. 最后

我个人算力有限，没办法做大规模实验，也不知道这个架构在更大的模型上到底好不好使。

有算力、有兴趣的朋友可以自己试试。好使或者不好使，都欢迎回来告诉我一声。如果愿意一起研究，那就更好了。

## 6. 参考文献

- Ashish Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Nelson Elhage et al. (2021). [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/)
- Muhammad ElNokrashy, Badr AlKhamissi, and Mona Diab (2024). [Depth-Wise Attention (DWAtt): A Layer Fusion Method for Data-Efficient Classification](https://aclanthology.org/2024.lrec-main.417/)
- Yutao Sun et al. (2024). [You Only Cache Once: Decoder-Decoder Architectures for Language Models](https://arxiv.org/abs/2405.05254)
- Kimi Team et al. (2026). [Attention Residuals](https://arxiv.org/abs/2603.15031)
