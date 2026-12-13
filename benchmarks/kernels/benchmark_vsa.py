# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Matched-mask BF16 VSA benchmark. GPU times include the fused forward and LSE."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from vllm_metax.vsa import vsa_forward


def routes(heads, n):
    """256 dense prefix tokens, then four nonuniform video retention levels."""
    r = n // 128
    generator = torch.Generator().manual_seed(550)
    priorities = torch.rand(heads, r, r, generator=generator)
    priorities[:, :, :2] = -1
    ids = priorities.argsort(-1).int().contiguous()
    count = [r, r] + [r // (16, 8, 4, 2)[i % 4] for i in range(r - 2)]
    counts = torch.tensor(count, dtype=torch.int32).expand(heads, -1).contiguous()
    # Split each query block and every selected KV block in two. The 64-token
    # case uses twice as many indices per row and the exact same token pairs.
    ids64 = torch.stack((2 * ids, 2 * ids + 1), dim=-1).flatten(-2)
    fine = (ids64.repeat_interleave(2, dim=1), 2 * counts.repeat_interleave(2, dim=1))
    original = {64: fine, 128: (ids, counts)}
    table = {}
    pairs = {}
    for b, (i, c) in original.items():
        table[b] = (i.cuda().contiguous(), c.cuda().contiguous())
        pairs[b] = int(c.sum()) * b**2
    assert pairs[64] == pairs[128]
    active = torch.arange(r) < counts[..., None]
    mask = torch.zeros_like(ids, dtype=torch.bool).scatter_(-1, ids.long(), active)
    assert mask[:, :, :2].all() and mask[:, :2].all()
    return table, pairs[128], mask.cuda()


def full_check(q, k, v, mask, results):
    """Dense FP32 reference in chunks. Compare every output and LSE element."""
    q, k, v = q.float(), k.float(), v.float()
    n = q.shape[1]
    errors = torch.zeros(2, 2, device=q.device)
    for row in range(n // 128):
        section = slice(row * 128, (row + 1) * 128)
        scores = torch.bmm(q[:, section], k.transpose(1, 2)) * (128**-0.5)
        keep = mask[:, row].repeat_interleave(128, dim=-1)
        scores.masked_fill_(~keep[:, None, :], -torch.inf)
        lse = scores.logsumexp(-1)
        y = torch.bmm(scores.softmax(-1), v)
        for j, b in enumerate((64, 128)):
            a, z = results[b]
            d = (a[:, section].float() - y).abs().amax()
            e = (z[:, section] - lse).abs().amax()
            errors[j] = torch.maximum(errors[j], torch.stack((d, e)))
    errors = errors.cpu()
    if (
        not torch.isfinite(errors).all()
        or errors[:, 0].max() > 0.006
        or errors[:, 1].max() > 0.001
    ):
        raise AssertionError(errors)
    return errors.tolist()


def measure(heads, n, warmup, repeats):
    torch.manual_seed(2026)
    q, k, v = torch.randn(
        3, heads, n, 128, device="cuda", dtype=torch.bfloat16
    ).contiguous()
    tables, pairs, mask = routes(heads, n)
    outputs = {b: vsa_forward(q, k, v, *tables[b], b) for b in (64, 128)}

    def run(b):
        vsa_forward(q, k, v, *tables[b], b, out=outputs[b], check=False)

    for _ in range(warmup):
        run(64)
        run(128)
    # Alternate the first block size each round. Pre-create the event handles.
    order = [b for i in range(repeats) for b in ((128, 64) if i % 2 else (64, 128))]
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in order
    ]
    for start, stop in events:
        start.record()
        stop.record()
    torch.cuda.synchronize()
    wall_start = time.perf_counter()
    for b, (start, stop) in zip(order, events, strict=False):
        start.record()
        run(b)
        stop.record()
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - wall_start) * 1000
    times = {64: [], 128: []}
    for b, (start, stop) in zip(order, events, strict=False):
        times[b].append(float(start.elapsed_time(stop)))

    agreement = [
        torch.equal(a, b) for a, b in zip(outputs[64], outputs[128], strict=False)
    ]
    print(f"N={n} timed {repeats} per mode. Full FP32 reference running...", flush=True)
    errors = full_check(q, k, v, mask, outputs)
    flops = pairs * 4 * 128
    result = dict(
        heads=heads,
        length=n,
        selected_pairs=pairs,
        useful_flops=flops,
        density=pairs / (heads * n * n),
        warmup=warmup,
        repeats=repeats,
        total_wall_ms=wall_ms,
        output_equal=agreement[0],
        lse_equal=agreement[1],
    )
    for j, b in enumerate((64, 128)):
        ms = times[b]
        p = statistics.quantiles(ms, n=10, method="inclusive")
        med = statistics.median(ms)
        tf = flops / (med * 1e9)
        oerr, lerr = errors[j]
        result[str(b)] = dict(
            median_ms=med,
            mean_ms=statistics.mean(ms),
            p10_ms=p[0],
            p90_ms=p[8],
            effective_tflops=tf,
            max_abs_o=oerr,
            max_abs_lse=lerr,
            samples_ms=ms,
        )
        print(
            f"{n} blk{b} {med:.5f} ms {tf:.4f} TF {p[0]:.4f}-{p[8]:.4f} "
            f"err {oerr:.6g} {lerr:.6g}",
            flush=True,
        )
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", nargs="+", type=int, default=[8192, 16384, 32768])
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("vsa-results.json"))
    args = parser.parse_args()
    if args.heads <= 0 or args.warmup < 0 or args.repeats < 2:
        parser.error("need heads > 0, warmup >= 0, repeats >= 2")
    if any(n < 4096 or n % 2048 for n in args.lengths):
        parser.error("lengths must be multiples of 2048, at least 4096")
    torch.set_float32_matmul_precision("highest")
    props = torch.cuda.get_device_properties(0)
    data = dict(
        gpu=props.name,
        compute_units=props.multi_processor_count,
        torch=torch.__version__,
        backend="metax_vsa_forward",
        cases=[],
    )
    print(data, flush=True)
    for n in args.lengths:
        data["cases"].append(measure(args.heads, n, args.warmup, args.repeats))
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
