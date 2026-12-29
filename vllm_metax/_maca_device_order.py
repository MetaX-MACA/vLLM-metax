# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Configure MACA visibility before the platform's first device query.

MP launches may span nodes when contiguous rank ranges form local rectangular
groups. mx-cmi owns local ordering, scheme-2 remapping and allocation checks.
Both permutations and changed numeric ID sets are accepted; returned IDs must
be directly usable by the CUDA/MACA runtime in the same device namespace.
Keep this module independent of vLLM/torch: importing them here can recurse
into platform discovery or fix the device view before it has been configured.
"""

import argparse
import logging
import multiprocessing
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import regex as re

_MACA = "MACA_VISIBLE_DEVICES"
_CUDA = "CUDA_VISIBLE_DEVICES"
_MACA_ORDER = "MACA_DEVICE_ORDER"
_CUDA_ORDER = "CUDA_DEVICE_ORDER"
_ENABLE = "VLLM_METAX_AUTO_DEVICE_ORDER"
_TIMEOUT = 30
_configured = None
_attempted_pid = None


class DeviceOrderError(ValueError):
    """Automatic ordering cannot safely satisfy this launch."""


@dataclass(frozen=True)
class _Request:
    tp: int
    cp: int
    pp: int
    dp: int
    dcp: int
    expert_parallel: bool
    nnodes: int
    node_rank: int
    local_dimensions: tuple

    @property
    def count(self):
        t, c, p, d, _ = self.local_dimensions
        return t * c * p * d

    @property
    def global_count(self):
        return self.tp * self.cp * self.pp * self.dp

    @property
    def rank_start(self):
        return self.node_rank * self.count

    @property
    def dimensions(self):
        # EP and decode CP overlap existing ranks, not additional devices.
        return self.local_dimensions


def _log(level, message):
    # Platform registration can precede CLI logging initialization.
    logger = logging.getLogger(__name__)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[device-order] %(levelname)s %(message)s"))
    old_level, old_propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        logger.log(level, message)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate


def _launch_args():
    original = getattr(sys, "orig_argv", [])
    if (
        "-c" in original
        or "--multiprocessing-fork" in original
        or multiprocessing.parent_process() is not None
        or multiprocessing.current_process().name != "MainProcess"
    ):
        return None
    executable = Path(sys.argv[0]).name if sys.argv else ""
    cli = executable in ("vllm", "vllm.exe")
    if "-m" in original:
        index = original.index("-m")
        cli = cli or original[index + 1 : index + 2] in (
            ["vllm.entrypoints.cli.main"],
            ["vllm"],
        )
    if cli and sys.argv[1:2] == ["serve"]:
        return sys.argv[2:]
    return None


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise DeviceOrderError(message)

    def _get_option_tuples(self, option_string):
        # Python 3.11 ignores allow_abbrev=False for single-dash prefix matches
        # (e.g. -dc matching -dcp). Retain only single-character short-option
        # attachments (e.g. -n2, -r0) while preserving the stdlib tuple shape.
        return [
            tup
            for tup in super()._get_option_tuples(option_string)
            if len(tup[1]) == 2
        ]


# Valid vLLM non-topology options whose prefixes overlap the unknown-option
# guard below; keeping them in an allowlist avoids guessing arg arity in
# argparse while letting both `--flag val` and `--flag=val` pass through.
_NON_TOPOLOGY_OPTIONS = frozenset(
    {
        "--data-parallel-address",
        "-dpa",
        "--data-parallel-rpc-port",
        "-dpp",
        "--data-parallel-coordinator-startup-timeout-seconds",
        "--dp-sync-interval",
        "--dcp-comm-backend",
        "--dcp-q-replicate",
        "--no-dcp-q-replicate",
        "--dcp-kv-cache-interleave-size",
        "--cp-kv-cache-interleave-size",
        "--config-format",
        "--pp-microbatch-min-tokens",
        "--cpu-offload-gb",
        "--cpu-offload-params",
        "--no-cpu-offload-params",
        "--cpu-distributed-timeout-seconds",
    }
)


def _find_tool():
    tool = shutil.which("mx-cmi")
    if tool is not None:
        return tool
    tool = "/opt/maca/tools/mccl/inspector/mx-cmi"
    return tool if Path(tool).is_file() and os.access(tool, os.X_OK) else None


def _parse_args(argv):
    parser = _Parser(add_help=False, allow_abbrev=False)
    for name, alias in (
        ("tensor_parallel_size", "-tp"),
        ("pipeline_parallel_size", "-pp"),
        ("prefill_context_parallel_size", "-pcp"),
        ("decode_context_parallel_size", "-dcp"),
        ("data_parallel_size", "-dp"),
        ("nnodes", "-n"),
    ):
        parser.add_argument("--" + name.replace("_", "-"), alias, type=int, default=1)
    parser.add_argument("--node-rank", "-r", type=int, default=0)
    parser.add_argument("--data-parallel-size-local", "-dpl", type=int)
    parser.add_argument("--distributed-executor-backend")
    parser.add_argument("--data-parallel-backend", "-dpb", default="mp")
    parser.add_argument("--enable-expert-parallel", "-ep", action="store_true")
    parser.add_argument(
        "--disable-expert-parallel",
        "--no-enable-expert-parallel",
        action="store_false",
        dest="enable_expert_parallel",
    )
    # These select resources/layouts this first adapter does not handle.
    for name, aliases in (
        ("config", []),
        ("device_ids", []),
        ("data_parallel_rank", ["-dpn"]),
        ("data_parallel_start_rank", ["-dpr"]),
    ):
        parser.add_argument("--" + name.replace("_", "-"), *aliases)
    for name, aliases in (
        ("headless", []),
        ("omni", []),
        ("enable_elastic_ep", []),
        ("data_parallel_external_lb", ["-dpe"]),
        ("data_parallel_hybrid_lb", ["-dph"]),
        ("data_parallel_multi_port_external_lb", ["-dpm"]),
    ):
        parser.add_argument(
            "--" + name.replace("_", "-"), *aliases, action="store_true"
        )
    # Match vLLM's underscore option normalization, leaving values untouched.
    normalized = []
    for token in argv:
        if token.startswith("--"):
            option, separator, value = token.partition("=")
            token = option.replace("_", "-") + separator + value
        normalized.append(token)
    args, unknown = parser.parse_known_args(normalized)
    for token in unknown:
        if token == "--":
            break
        option = token.split("=", 1)[0]
        if option in _NON_TOPOLOGY_OPTIONS:
            continue
        if option.startswith(
            (
                "--tensor-parallel",
                "--pipeline-parallel",
                "--prefill-context",
                "--decode-context-parallel",
                "--data-parallel",
                "--nnodes",
                "--node-r",
                "--device-id",
                "--config",
                "--enable-elastic",
                "--enable-expert",
                "--expert-parallel",
                "--distributed-executor",
                "--tp",
                "--pp",
                "--dp",
                "--cp",
                "--pcp",
                "--dcp",
                "--nn",
                "-tp",
                "-pp",
                "-pcp",
                "-dcp",
                "-dp",
            )
        ):
            raise DeviceOrderError(
                f"Unsupported or ambiguous topology option {option!r}; "
                "use its full supported name."
            )
    return args


def _local_dimensions(tp, cp, pp, dp, nnodes):
    """Factor a node's contiguous DP x PP x PCP x TP rank interval.

    TP is the fastest axis. A node can own complete inner groups, a divisor
    of the next axis, and one rank of each outer axis. Any other slice crosses
    group boundaries and cannot be represented by one device_order request.
    """
    global_count = tp * cp * pp * dp
    if global_count % nnodes:
        raise DeviceOrderError("nnodes must evenly divide the global device count.")
    remaining = global_count // nnodes
    local = []
    for size in (tp, cp, pp, dp):
        if remaining % size == 0:
            local.append(size)
            remaining //= size
        elif size % remaining == 0:
            local.append(remaining)
            remaining = 1
        else:
            raise DeviceOrderError(
                "This node's contiguous rank range crosses parallel-group "
                "boundaries; it is not a supported local TP/CP/PP/DP grid."
            )
    return (*local, 1)


def _build_request(args, resolved=False):
    tp = args.tensor_parallel_size
    cp = args.prefill_context_parallel_size
    pp = args.pipeline_parallel_size
    dp = args.data_parallel_size
    dcp = args.decode_context_parallel_size
    nnodes, node_rank = args.nnodes, args.node_rank
    if min(tp, cp, pp, dp, dcp, nnodes) < 1:
        raise DeviceOrderError("Parallel sizes and nnodes must be positive.")
    if not 0 <= node_rank < nnodes:
        raise DeviceOrderError("node_rank must be in the range [0, nnodes).")
    if args.distributed_executor_backend not in (None, "mp", "uni"):
        raise DeviceOrderError("Automatic ordering supports MP/uni executors only.")
    if args.data_parallel_backend != "mp":
        raise DeviceOrderError(
            "Automatic ordering requires the MP data-parallel backend."
        )
    if nnodes > 1 and args.distributed_executor_backend == "uni":
        raise DeviceOrderError(
            "Multi-node automatic ordering requires the MP executor."
        )
    if cp > 1 and dp > 1:
        raise DeviceOrderError(
            "Prefill CP with DP is unsupported by the MACA platform."
        )
    if tp % dcp:
        raise DeviceOrderError("Decode CP must divide tensor_parallel_size.")
    dimensions = _local_dimensions(tp, cp, pp, dp, nnodes)
    # When one DP replica spans nodes, each participating node runs one local
    # DP engine. Otherwise a node owns dimensions[3] complete DP replicas.
    local_dp = dimensions[3]
    if args.data_parallel_size_local not in (None, local_dp):
        raise DeviceOrderError(
            f"Expected data_parallel_size_local={local_dp} for this node's layout."
        )
    if getattr(args, "enable_elastic_ep", False):
        raise DeviceOrderError("Elastic EP is outside automatic device ordering.")
    for name in (
        "data_parallel_external_lb",
        "data_parallel_hybrid_lb",
        "data_parallel_multi_port_external_lb",
    ):
        if getattr(args, name, False):
            raise DeviceOrderError("External/hybrid DP is outside automatic ordering.")
    if not resolved:
        for name in (
            "config",
            "device_ids",
            "data_parallel_rank",
            "data_parallel_start_rank",
            "omni",
        ):
            value = getattr(args, name, None)
            if value is not None and value is not False:
                raise DeviceOrderError(
                    f"--{name.replace('_', '-')} is unsupported by automatic ordering."
                )
        if getattr(args, "headless", False) and nnodes == 1:
            raise DeviceOrderError("--headless requires a multi-node ordering layout.")
    return _Request(
        tp,
        cp,
        pp,
        dp,
        dcp,
        args.enable_expert_parallel,
        nnodes,
        node_rank,
        dimensions,
    )


def _parse_ids(value, count):
    if not re.fullmatch(r"\s*[0-9]+(?:\s*,\s*[0-9]+)*\s*", value):
        raise DeviceOrderError(
            "Device visibility must be a nonempty list of integer IDs."
        )
    ids = [int(item) for item in value.split(",")]
    if len(ids) != count or len(set(ids)) != count:
        raise DeviceOrderError(f"Expected exactly {count} distinct device IDs.")
    return ids


def _diagnostics(stdout, stderr):
    parts = []
    for name, value in (("stdout", stdout), ("stderr", stderr)):
        if isinstance(value, bytes):
            value = value.decode(errors="replace")
        if value and value.strip():
            parts.append(f"\n{name}:\n{value.strip()}")
    return "".join(parts)


def _run_command(command):
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise DeviceOrderError(
            f"{command[0]} timed out after {_TIMEOUT}s."
            + _diagnostics(exc.stdout, exc.stderr)
        ) from exc
    except OSError as exc:
        raise DeviceOrderError(f"Cannot run {command[0]}: {exc}") from exc
    if result.returncode:
        raise DeviceOrderError(
            f"{command[0]} exited {result.returncode}."
            + _diagnostics(result.stdout, result.stderr)
        )
    return result


def _get_device_count():
    result = _run_command(["mx-smi", "-L"])
    ids, count = [], 0
    for line in result.stdout.splitlines():
        if not line.lstrip().startswith("GPU#"):
            continue
        if re.fullmatch(r"\s*GPU#[0-9]+\s+\S+\s+\S+\s+Not Available\b.*", line):
            continue
        match = re.fullmatch(r"\s*GPU#([0-9]+)\s+(\S+)\s+\S+\s+Available\b.*", line)
        if not match:
            raise DeviceOrderError(
                "Unrecognized mx-smi device listing."
                + _diagnostics(result.stdout, result.stderr)
            )
        ids.append(int(match[1]))
        count += 2 if match[2] in ("MXC588", "C588") else 1
    if not ids or sorted(ids) != list(range(len(ids))):
        raise DeviceOrderError(
            "mx-smi must list contiguous available card IDs starting at 0."
        )
    if result.stderr.strip():
        _log(logging.INFO, "mx-smi diagnostic: " + result.stderr.strip())
    return count


def _run_tool(request, visible, tool_path):
    command = [tool_path, "device_order"]
    for name, size in zip(
        ("tp", "cp", "pp", "dp", "ep"), request.dimensions, strict=False
    ):
        command.extend(("--" + name, str(size)))
    command.extend(("--visible-devices", ",".join(map(str, visible))))
    result = _run_command(command)
    assignments: list[str] = []
    device_orders: list[str] = []
    for line in result.stdout.splitlines():
        match = re.fullmatch(
            r"(?:export\s+)?(MACA_VISIBLE_DEVICES|MACA_DEVICE_ORDER)\s*=(.*)",
            line.strip(),
        )
        if match:
            value = match[2].strip()
            if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
                value = value[1:-1]
            target = assignments if match[1] == _MACA else device_orders
            target.append(value)
    try:
        if len(device_orders) > 1 or (
            device_orders and device_orders[0] not in ("PCI_BUS_ID", "FASTEST_FIRST")
        ):
            raise DeviceOrderError("Invalid or duplicate MACA_DEVICE_ORDER assignment.")
        if len(assignments) != 1:
            raise DeviceOrderError(
                "mx-cmi must return exactly one MACA_VISIBLE_DEVICES assignment."
            )
        order = _parse_ids(assignments[0], request.count)
        # Scheme 1 may permute IDs; scheme 2 may return a different ID set.
        # mx-cmi owns mapping consistency and allocation validation. Treat its
        # output as runtime-visible IDs, not host IDs or indices into the input.
    except DeviceOrderError as exc:
        raise DeviceOrderError(
            str(exc) + _diagnostics(result.stdout, result.stderr)
        ) from exc
    if result.stderr.strip():
        _log(logging.INFO, "mx-cmi diagnostic: " + result.stderr.strip())
    return ",".join(map(str, order)), device_orders[0] if device_orders else None


def maybe_configure_maca_devices():
    """Called by platform registration, before importing the platform class."""
    global _configured, _attempted_pid
    # Forked children inherit state; neither they nor spawned workers reorder.
    if _configured is not None or _attempted_pid == os.getpid():
        return
    argv = _launch_args()
    if argv is None or any(
        token.split("=", 1)[0] in ("-h", "--help", "-v", "--version") for token in argv
    ):
        return
    _attempted_pid = os.getpid()
    if os.environ.get(_ENABLE, "0") != "1":
        return
    tool_path = _find_tool()
    if tool_path is None:
        _log(
            logging.WARNING,
            "mx-cmi not found; preserving visibility and continuing "
            "without automatic ordering.",
        )
        return
    try:
        cuda = sys.modules.get("torch.cuda")
        if cuda is not None and getattr(cuda, "_initialized", False):
            raise DeviceOrderError(
                "GPU runtime is already initialized; refusing to change visibility."
            )
        args = _parse_args(argv)
        request = _build_request(args)
        values = [
            _parse_ids(os.environ[name], request.count)
            for name in (_MACA, _CUDA)
            if name in os.environ
        ]
        if len(values) == 2 and values[0] != values[1]:
            raise DeviceOrderError(
                "MACA_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES disagree."
            )
        if values:
            visible = values[0]
        else:
            available = _get_device_count()
            if available < request.count:
                raise DeviceOrderError(
                    f"Insufficient devices: required={request.count}, "
                    f"available={available}."
                )
            visible = list(range(request.count))
        order, device_order = _run_tool(request, visible, tool_path)
        # Both consumers must use the same integer-ID namespace and order.
        if device_order is not None:
            os.environ[_MACA_ORDER] = device_order
            os.environ[_CUDA_ORDER] = device_order
        os.environ[_MACA] = order
        os.environ[_CUDA] = order
        _configured = (os.getpid(), request, order, device_order)
        _log(
            logging.INFO,
            f"source={'manual' if values else 'auto'} ordering_basis=attention "
            f"node_rank={request.node_rank} nnodes={request.nnodes} "
            f"global_dims={(request.tp, request.cp, request.pp, request.dp)} "
            f"required_local={request.count} "
            f"rank_range=[{request.rank_start},{request.rank_start + request.count}) "
            f"tool_dims={request.dimensions} dcp={request.dcp} "
            f"expert_parallel={request.expert_parallel} input_devices={visible} "
            f"{_MACA}={order} {_CUDA}={order} device_order={device_order}",
        )
    except DeviceOrderError as exc:
        _log(
            logging.ERROR,
            f"{exc} Set {_ENABLE}=0 to retain the original startup behavior.",
        )
        # Platform detection catches Exception; do not let it swallow a failed
        # request and fall back to a different platform.
        raise SystemExit(1) from None


def validate_maca_device_order(parallel_config):
    """Check final layout in the configuring process before workers are created."""
    if _configured is None or _configured[0] != os.getpid():
        return
    _, expected, order, device_order = _configured
    actual = _build_request(parallel_config, resolved=True)
    if actual != expected or any(
        os.environ.get(name) != order for name in (_MACA, _CUDA)
    ):
        raise DeviceOrderError(
            "Resolved parallel layout or device visibility differs "
            "from automatic ordering."
        )
    if getattr(parallel_config, "assigned_physical_gpu_ids", None) is not None:
        raise DeviceOrderError(
            "Explicit assigned device IDs are unsupported with automatic ordering."
        )
    if device_order is not None and any(
        os.environ.get(name) != device_order for name in (_MACA_ORDER, _CUDA_ORDER)
    ):
        raise DeviceOrderError("Device enumeration order changed after configuration.")
