# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 dispatch from vLLM request metadata.

This plan describes only the current forward; it never mirrors sampler state.
Cross-step MTP state lives in the paged CSA state (``csa_paged``).
"""

from dataclasses import dataclass

import torch

from vllm.v1.attention.backend import CommonAttentionMetadata


@dataclass(frozen=True)
class Step5KernelPlan:
    """One backend-local plan shared by attention and summary updates."""

    num_decode_requests: int
    num_decode_tokens: int
    has_q1_decode: bool
    has_verifier: bool
    all_decode_q4_or_padding: bool
    use_flattened_decode: bool


_PADDING_REPORTED = False


def _pad_prefill_flag(flag, rows: int):
    """Make a per-request flag vector exactly ``rows`` long.

    Padding rows carry query length 0, so they are not prefills.
    """
    import torch

    have = int(flag.numel())
    if have == rows:
        return flag
    if have > rows:
        return flag[:rows]
    return torch.cat(
        (
            flag,
            torch.zeros(rows - have, dtype=flag.dtype, device=flag.device),
        )
    )


def build_step5_kernel_plan(
    metadata: CommonAttentionMetadata,
    *,
    decode_threshold: int,
    mtp_enabled: bool,
) -> Step5KernelPlan:
    """Use the upstream decode/prefill split, including all ordinary q1 rows.

    Prefill lifecycle takes priority over speculative-looking query lengths.
    Slot mapping and GPU seq_lens still determine which rows are valid; neither
    padding nor speculative acceptance can be inferred from host sequence lengths.
    """
    num_reqs = metadata.num_reqs
    starts = metadata.query_start_loc_cpu
    if (
        starts.device.type != "cpu"
        or starts.dtype != torch.int32
        or starts.ndim != 1
        or starts.numel() != num_reqs + 1
        or int(starts[0]) != 0
    ):
        raise ValueError("Step5 requires CPU int32 query boundaries for every request")
    query_lens = starts[1:] - starts[:-1]
    if bool((query_lens < 0).any()) or int(starts[-1]) > metadata.num_actual_tokens:
        raise ValueError("Step5 query boundaries exceed the flattened token range")
    if num_reqs == 0:
        return Step5KernelPlan(
            num_decode_requests=0,
            num_decode_tokens=0,
            has_q1_decode=False,
            has_verifier=False,
            all_decode_q4_or_padding=False,
            use_flattened_decode=False,
        )

    # ``split_decodes_and_prefills`` ORs ``is_prefilling`` with the query
    # lengths. Either can be padded (max_num_seqs against the real request
    # count), so that call fails on a batch mixing decode and prefill requests.
    # The query lengths are the authority here: they are validated above, so
    # trim the flag to them and apply the same rule locally.
    is_prefilling = metadata.is_prefilling
    n_rows = int(query_lens.numel())
    if is_prefilling is not None and int(is_prefilling.numel()) != n_rows:
        global _PADDING_REPORTED
        if not _PADDING_REPORTED:
            _PADDING_REPORTED = True
            print(
                "Step5 phase split padding: num_reqs="
                f"{num_reqs} query_lens={n_rows} "
                f"is_prefilling={int(is_prefilling.numel())} -> padding",
                flush=True,
            )
        is_prefilling = _pad_prefill_flag(is_prefilling, n_rows)
    is_prefill_req = query_lens > decode_threshold
    if is_prefilling is not None:
        is_prefill_req = is_prefill_req | is_prefilling
    if not bool(is_prefill_req.any()):
        num_decodes = num_reqs
    elif bool(is_prefill_req[0]):
        num_decodes = 0
    else:
        num_decodes = int(is_prefill_req.int().argmax(dim=-1).item())
    num_decode_tokens = int(query_lens[:num_decodes].sum().item())
    # The kernels consume contiguous request prefixes. Reject an interleaved
    # lifecycle instead of silently treating a later verifier as prefill.
    is_decode = (query_lens > 0) & (query_lens <= decode_threshold)
    if is_prefilling is not None:
        is_decode &= ~is_prefilling
    if bool(is_decode[num_decodes:].any()):
        raise ValueError("Step5 decode requests must precede prefill requests")
    decode_lens = query_lens[:num_decodes]
    has_verifier = mtp_enabled and bool((decode_lens > 1).any())
    if bool((decode_lens > 4).any()):
        raise ValueError("Step5 DSA decode kernels support at most four query rows")
    return Step5KernelPlan(
        num_decode_requests=num_decodes,
        num_decode_tokens=num_decode_tokens,
        has_q1_decode=bool((decode_lens == 1).any()),
        has_verifier=has_verifier,
        all_decode_q4_or_padding=bool(((decode_lens == 4) | (decode_lens == 0)).all()),
        use_flattened_decode=(
            num_decode_tokens > 0 and not bool((query_lens[num_decodes:] > 0).any())
        ),
    )
