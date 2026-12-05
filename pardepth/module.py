"""Fusion-first Parallel Depth Decoder. Only the attention has slot-specific weights."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def _rms_norm(x, weight, eps):
    work = x if x.dtype == torch.float64 else x.float()
    return (work * torch.rsqrt(work.square().mean(dim=-1, keepdim=True) + eps)
            * weight.to(work.dtype)).to(x.dtype)


def _rotary(x, cos, sin):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


class ParallelDepthDecoder(nn.Module):
    def __init__(self, width=768, depth=8, heads=8, head_dim=32, intermediate=None,
                 eps=1e-6, rope_theta=10000.0):
        super().__init__()
        if intermediate is None:
            intermediate = 8 * width // 3
        if min(width, depth, heads, head_dim, intermediate) < 1 or head_dim % 2:
            raise ValueError("Positive dimensions and even depth head_dim are required")
        self.width, self.depth, self.heads, self.head_dim = width, depth, heads, head_dim
        self.eps, self.rope_theta = eps, rope_theta
        inner = heads * head_dim
        self.attn_norm = nn.Parameter(torch.ones(depth, width))
        self.qkvg = nn.Parameter(torch.empty(depth, 4 * inner, width))
        self.attn_out = nn.Parameter(torch.empty(depth, width, inner))
        self.fusion = nn.Linear(depth * width, width, bias=False)
        self.ffn_norm = nn.Parameter(torch.ones(width))
        self.ffn_up = nn.Linear(width, 2 * intermediate, bias=False)
        self.ffn_down = nn.Linear(intermediate, width, bias=False)
        with torch.no_grad():
            for matrix in (self.qkvg, self.attn_out):
                bound = 1.0 / math.sqrt(matrix.shape[-1])
                matrix.uniform_(-bound, bound)

    def _slots(self, states):
        if states.ndim != 4 or states.shape[-2:] != (self.depth, self.width):
            raise ValueError(f"Expected [B,T,{self.depth},{self.width}], got {states.shape}")
        return states.permute(2, 0, 1, 3).reshape(self.depth, -1, self.width)

    def _rope(self, device, dtype):
        axis = torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32)
        base = self.rope_theta ** (-axis / self.head_dim)
        positions = torch.arange(self.depth, device=device, dtype=torch.float32)
        angle = torch.outer(positions, base)
        return angle.cos().to(dtype), angle.sin().to(dtype)

    def forward(self, states):
        """Batch independent slot projections, run full depth attention, then fuse and use one FFN."""
        from liger_kernel.ops.swiglu import LigerFusedGateUpSiLUMulFunction

        batch, length = states.shape[:2]
        slots = self._slots(states)
        normalized = _rms_norm(slots, self.attn_norm[:, None], self.eps)
        q, k, v, gate = torch.bmm(normalized, self.qkvg.transpose(1, 2)).chunk(4, dim=-1)
        q, k, v = (
            projection.reshape(self.depth, batch * length, self.heads, self.head_dim).permute(1, 2, 0, 3)
            for projection in (q, k, v)
        )
        cos, sin = self._rope(q.device, q.dtype)
        q, k = _rotary(q, cos, sin), _rotary(k, cos, sin)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            context = F.scaled_dot_product_attention(q, k, v, is_causal=False, dropout_p=0.0)
        context = context.permute(2, 0, 1, 3).reshape(self.depth, batch * length, -1)
        attended = slots + torch.bmm(context * gate.sigmoid(), self.attn_out.transpose(1, 2))
        fused = self.fusion(attended.transpose(0, 1).reshape(batch, length, -1))
        normalized = _rms_norm(fused, self.ffn_norm, self.eps)
        # The installed Liger packed backward returns a matrix gradient.
        # Flatten positions at the boundary so input and gradient ranks agree.
        packed_ffn = self.ffn_up(normalized.flatten(0, 1))
        activated = LigerFusedGateUpSiLUMulFunction.apply(packed_ffn, False)
        return fused + self.ffn_down(activated).reshape_as(fused)

    def reference(self, states):
        """Explicit slot linears and softmax, with an ordinary SwiGLU after fusion."""
        batch, length = states.shape[:2]
        slots = self._slots(states)
        projections = []
        for index in range(self.depth):
            normalized = _rms_norm(slots[index], self.attn_norm[index], self.eps)
            projections.append(F.linear(normalized, self.qkvg[index]))
        packed = torch.stack(projections, dim=1)
        q, k, v, gate = packed.chunk(4, dim=-1)
        shape = (batch * length, self.depth, self.heads, self.head_dim)
        q, k, v = (projection.reshape(shape) for projection in (q, k, v))
        cos, sin = self._rope(q.device, q.dtype)
        q, k = _rotary(q, cos[:, None], sin[:, None]), _rotary(k, cos[:, None], sin[:, None])
        compute = torch.float64 if q.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=q.device.type, enabled=False):
            scores = torch.einsum("ndhe,nkhe->nhdk", q.to(compute), k.to(compute))
            weights = (scores / math.sqrt(self.head_dim)).softmax(dim=-1)
            context = torch.einsum("nhdk,nkhe->ndhe", weights, v.to(compute)).to(v.dtype)
        context = context.reshape(batch * length, self.depth, -1)
        attended = [
            slots[index] + F.linear(context[:, index] * gate[:, index].sigmoid(), self.attn_out[index])
            for index in range(self.depth)
        ]
        fused = self.fusion(torch.cat(attended, dim=-1).reshape(batch, length, -1))
        ff_gate, ff_up = self.ffn_up(_rms_norm(fused, self.ffn_norm, self.eps)).chunk(2, dim=-1)
        return fused + self.ffn_down(F.silu(ff_gate) * ff_up)
