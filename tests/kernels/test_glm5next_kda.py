# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import pytest
import torch
import torch.nn.functional as F

from vllm_metax.models.glm5next.metax.ops.third_party.kda.kernels import (
    chunk_gla_fwd_o_gk,
    chunk_kda_scaled_dot_kkt_fwd,
    fused_kda_gate,
    fused_kda_gate_chunk_cumsum,
    fused_recurrent_kda,
    recompute_w_u_fwd,
)

pytestmark = pytest.mark.requires_maca


@pytest.mark.parametrize("safe_gate", [False, True])
@pytest.mark.parametrize(
    ("seq_len", "num_heads", "head_dim"),
    [(127, 16, 96), (2048, 32, 128), (512, 16, 256)],
)
@torch.inference_mode()
def test_glm5next_fused_kda_gate_matches_torch(
    device, safe_gate, seq_len, num_heads, head_dim
):
    """Regression guard for Wave64 num_warps<=16 and 4 KB/thread private-memory bounds."""
    torch.manual_seed(0)
    g_in = torch.randn(
        1, seq_len, num_heads * head_dim, device=device, dtype=torch.bfloat16
    )
    a_log = torch.randn(num_heads, device=device, dtype=torch.float32) * 0.5
    g_bias = torch.randn(num_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.1

    actual = fused_kda_gate(
        g_in, a_log, head_dim, g_bias=g_bias, safe_gate=safe_gate, lower_bound=-5.0
    )

    gf = (
        g_in.reshape(1, seq_len, num_heads, head_dim).float()
        + g_bias.reshape(1, 1, num_heads, head_dim).float()
    )
    af = a_log.reshape(1, 1, num_heads, 1).float()
    if safe_gate:
        expected = -5.0 * torch.sigmoid(af.exp() * gf)
    else:
        expected = -af.exp() * F.softplus(gf)

    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(("batch_size", "num_heads"), [(1, 16), (64, 32)])
@torch.inference_mode()
def test_glm5next_fused_recurrent_kda_matches_torch(device, batch_size, num_heads):
    """Verify BV=32, num_warps=2, num_stages=1 decode tiling against FP32 reference."""
    torch.manual_seed(1)
    head_dim = 128
    q = (
        torch.randn(
            batch_size, 1, num_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        * 0.5
    )
    k = (
        torch.randn(
            batch_size, 1, num_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        * 0.5
    )
    v = (
        torch.randn(
            batch_size, 1, num_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        * 0.5
    )
    raw_g = torch.randn(
        batch_size, 1, num_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    beta = torch.randn(batch_size, 1, num_heads, device=device, dtype=torch.bfloat16)
    a_log = torch.randn(num_heads, device=device, dtype=torch.float32) * 0.5
    g_bias = torch.randn(num_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.1
    init_state = (
        torch.randn(
            batch_size + 1,
            num_heads,
            head_dim,
            head_dim,
            device=device,
            dtype=torch.float32,
        )
        * 0.1
    )
    ssm_idx = torch.arange(1, batch_size + 1, device=device, dtype=torch.int32)

    state_actual = init_state.clone()
    out_actual, _ = fused_recurrent_kda(
        q=q,
        k=k,
        v=v,
        g=raw_g,
        beta=beta,
        initial_state=state_actual,
        inplace_final_state=True,
        ssm_state_indices=ssm_idx,
        use_qk_l2norm_in_kernel=True,
        sigmoid_beta=True,
        a_log=a_log,
        g_bias=g_bias,
        compute_gate=True,
        lower_bound=-5.0,
    )

    qf = q[:, 0].float()
    kf = k[:, 0].float()
    vf = v[:, 0].float()
    qf = qf / torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6) * (head_dim**-0.5)
    kf = kf / torch.sqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    gk = -5.0 * torch.sigmoid(
        a_log.reshape(1, num_heads, 1).exp()
        * (raw_g[:, 0].float() + g_bias.unsqueeze(0).float())
    )
    h = init_state[1:].clone() * gk.exp().unsqueeze(-2)
    bt = torch.sigmoid(beta[:, 0].float()).unsqueeze(-1)
    delta = (vf - (h * kf.unsqueeze(-2)).sum(dim=-1)) * bt
    h_new = h + delta.unsqueeze(-1) * kf.unsqueeze(-2)
    out_ref = (h_new * qf.unsqueeze(-2)).sum(dim=-1).unsqueeze(1)

    assert torch.equal(state_actual[0], init_state[0])
    torch.testing.assert_close(out_actual.float(), out_ref, atol=4e-3, rtol=1e-2)
    torch.testing.assert_close(state_actual[1:], h_new, atol=2e-3, rtol=2e-3)


@torch.inference_mode()
def test_glm5next_kda_chunk_kernels_match_torch(device):
    """Verify chunk KDA prefill kernels with MACA 64 KiB SRAM autotune & int64 offsets."""
    torch.manual_seed(2)
    batch_size, seq_len, num_heads, head_dim, chunk_size = 1, 256, 8, 128, 64
    num_chunks = seq_len // chunk_size
    scale = head_dim**-0.5

    q = (
        torch.randn(
            batch_size,
            seq_len,
            num_heads,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.5
    )
    k = (
        torch.randn(
            batch_size,
            seq_len,
            num_heads,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.5
    )
    v = (
        torch.randn(
            batch_size,
            seq_len,
            num_heads,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.5
    )
    raw_g = torch.randn(
        batch_size, seq_len, num_heads, head_dim, device=device, dtype=torch.bfloat16
    )
    a_log = torch.randn(num_heads, device=device, dtype=torch.float32) * 0.5
    g_bias = torch.randn(num_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.1
    beta = torch.sigmoid(
        torch.randn(batch_size, seq_len, num_heads, device=device, dtype=torch.float32)
    )

    gk = fused_kda_gate_chunk_cumsum(
        raw_g, a_log, g_bias=g_bias, chunk_size=chunk_size, safe_gate=True
    )
    assert torch.isfinite(gk).all()

    a_kkt, a_qk = chunk_kda_scaled_dot_kkt_fwd(
        q=q, k=k, gk=gk, beta=beta, scale=scale, chunk_size=chunk_size
    )
    assert torch.isfinite(a_kkt).all() and torch.isfinite(a_qk).all()

    a_bf16 = (a_kkt * 0.1).to(torch.bfloat16)
    w, u, _, kg = recompute_w_u_fwd(k=k, v=v, beta=beta, A=a_bf16, gk=gk)

    # FP32 reference for recompute_w_u_fwd
    a_c = (
        a_bf16.float()
        .reshape(batch_size, num_chunks, chunk_size, num_heads, chunk_size)
        .permute(0, 1, 3, 2, 4)
    )
    k_c = (
        k.float()
        .reshape(batch_size, num_chunks, chunk_size, num_heads, head_dim)
        .permute(0, 1, 3, 2, 4)
    )
    v_c = (
        v.float()
        .reshape(batch_size, num_chunks, chunk_size, num_heads, head_dim)
        .permute(0, 1, 3, 2, 4)
    )
    b_c = (
        beta.float()
        .reshape(batch_size, num_chunks, chunk_size, num_heads, 1)
        .permute(0, 1, 3, 2, 4)
    )
    g_c = (
        gk.float()
        .reshape(batch_size, num_chunks, chunk_size, num_heads, head_dim)
        .permute(0, 1, 3, 2, 4)
    )
    u_ref = (
        torch.matmul(a_c, v_c * b_c)
        .permute(0, 1, 3, 2, 4)
        .reshape(batch_size, seq_len, num_heads, head_dim)
    )
    w_ref = (
        torch.matmul(a_c, k_c * b_c * torch.exp2(g_c))
        .permute(0, 1, 3, 2, 4)
        .reshape(batch_size, seq_len, num_heads, head_dim)
    )
    kg_ref = (
        (k_c * torch.exp2(g_c[:, :, :, -1:, :] - g_c))
        .permute(0, 1, 3, 2, 4)
        .reshape(batch_size, seq_len, num_heads, head_dim)
    )
    torch.testing.assert_close(u.float(), u_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(w.float(), w_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(kg.float(), kg_ref, atol=2e-2, rtol=2e-2)

    h = (
        torch.randn(
            batch_size * num_chunks,
            num_heads,
            head_dim,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.2
    )
    out = torch.empty_like(v)
    chunk_gla_fwd_o_gk(
        q=q, v=v, g=gk, A=a_qk, h=h, o=out, scale=scale, chunk_size=chunk_size
    )
    q_c = (
        q.float()
        .reshape(batch_size, num_chunks, chunk_size, num_heads, head_dim)
        .permute(0, 1, 3, 2, 4)
        * scale
    )
    aqk_c = (
        a_qk.float()
        .reshape(batch_size, num_chunks, chunk_size, num_heads, chunk_size)
        .permute(0, 1, 3, 2, 4)
    )
    tril = torch.tril(
        torch.ones(chunk_size, chunk_size, device=device, dtype=torch.bool)
    )
    aqk_c = aqk_c.masked_fill(~tril, 0.0)
    h_c = h.float().reshape(batch_size, num_chunks, num_heads, head_dim, head_dim)
    o_ref = (
        (
            torch.matmul(q_c * torch.exp2(g_c), h_c.transpose(-1, -2))
            + torch.matmul(aqk_c, v_c)
        )
        .permute(0, 1, 3, 2, 4)
        .reshape(batch_size, seq_len, num_heads, head_dim)
    )
    torch.testing.assert_close(out.float(), o_ref, atol=2e-2, rtol=2e-2)
