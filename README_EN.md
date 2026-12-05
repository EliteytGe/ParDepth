# ParDepth (Parallel Depth) v0.1.0

**[简体中文](./README.md) | [English](./README_EN.md)**

## 1. Research Motivation

From RNNs, LSTMs, and GRUs to Transformers, information exchange along the sequence shifted from recurrent state propagation toward parallel attention. This changed both how training can be parallelized and how information can move through the model.

Transformer blocks still execute sequentially along depth. Work such as Attention Residuals introduces attention over depth while retaining the sequential execution of blocks.

Can some of the compute budget spent on sequential depth instead be used for parallel computation across depth at the same token position? This question motivates ParDepth (Parallel Depth).

## 2. Architecture

![Comparison of the standard Transformer and ParDepth architectures](./assets/architecture.svg)

Collect the full outputs of all sequential blocks and stack them into `S[B, T, L, D]`, where `B` is the batch size, `T` the sequence length, `L` the number of depth slots, and `D` the hidden width. Each slot has its own Pre-RMSNorm and Q, K, V, gate, and output projections. Depth RoPE rotates Q and K using slot positions. Attention is bidirectional along depth at each token position. An elementwise sigmoid gate multiplies the concatenated head outputs before the output projection.

The equations below omit batch and token indices. Attention weights are computed separately for each head of width $d_h$.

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

After the attention residual in each slot, concatenate the full slot states and apply a bias-free linear fusion from $LD$ to $D$. A single Pre-RMSNorm SwiGLU follows, with a default intermediate width of $8D/3$ and a residual connection from the fused state. The module returns `Y[B, T, D]`, which can feed the surrounding model's final normalization and LM head.

## 3. Engineering Properties

- ParDepth needs no persistent KV cache across tokens. When it replaces some sequential layers, the KV cache of the remaining sequential attention layers decreases linearly with their number if the per-layer KV shape and other settings stay fixed.
- When prefill only needs the final-position logits, collect all block states at that position and run ParDepth on that position alone. Skipping ParDepth at the other positions preserves the mathematical result at the final position.
- The independent slot projections can be batched into GEMMs, moving part of the sequential compute budget to computation that runs in parallel across depth.

## 4. Usage

From the project root, install the dependencies and run the CPU example and tests.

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

`reference()` uses explicit PyTorch projections and softmax and runs on CPU. The CUDA path requires a CUDA build of PyTorch with BF16 FlashAttention support and a Liger Kernel build with fused gate/up SwiGLU. With FP32 model weights, call `decoder(states)` inside `with torch.autocast("cuda", dtype=torch.bfloat16):`. To use BF16 inputs without autocast, cast the model weights to BF16 as well. The CUDA path explicitly selects FlashAttention.

The verified CUDA environment used PyTorch `2.12.1+cu130`, CUDA `13.0`, and Liger Kernel `0.8.5`.

```bash
python -m pip install "liger-kernel==0.8.5"
python -m examples.basic_usage --cuda
```

## 5. A Final Note

I have limited compute resources, so I can't run large-scale experiments. I don't know how well this architecture will work at larger scales either.

If you have the compute and find this idea interesting, feel free to give it a try. Whether it works or not, I'd love to hear about your results. I'm also happy to collaborate.

## 6. References

- Ashish Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Nelson Elhage et al. (2021). [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/)
- Muhammad ElNokrashy, Badr AlKhamissi, and Mona Diab (2024). [Depth-Wise Attention (DWAtt): A Layer Fusion Method for Data-Efficient Classification](https://aclanthology.org/2024.lrec-main.417/)
- Yutao Sun et al. (2024). [You Only Cache Once: Decoder-Decoder Architectures for Language Models](https://arxiv.org/abs/2405.05254)
- Kimi Team et al. (2026). [Attention Residuals](https://arxiv.org/abs/2603.15031)
