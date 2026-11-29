#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Create the Sage-S2.1-Flash dummy checkpoint from verified source assets."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

TEXT_LAYERS = (0, 3, 44)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trim(source, output, provenance):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)

    assets = read_json(provenance)
    for asset in assets:
        path = source / asset["path"]
        if sha256(path) != asset["sha256"]:
            raise ValueError(f"Source asset SHA-256 mismatch: {path}")

    config = read_json(source / "config.json")
    text, vision = config["text_config"], config["vision_config"]
    original_depth = text["num_hidden_layers"]
    original_vision_depth = vision["depth"]
    selected_types = [
        (text["layer_types"][old], text["mlp_layer_types"][old]) for old in TEXT_LAYERS
    ]
    if original_depth != 45 or text["num_nextn_predict_layers"] != 1:
        raise ValueError("Unexpected Sage text or MTP depth")
    if set(selected_types) != set(zip(text["layer_types"], text["mlp_layer_types"])):
        raise ValueError("Reduced layers omit a source attention/MLP combination")
    if any(
        key in config or key in text
        for key in ("quantization_config", "compression_config")
    ):
        raise ValueError("Expected the official unquantized BF16 source")

    text["num_hidden_layers"] = len(TEXT_LAYERS)
    for key in ("layer_types", "mlp_layer_types", "indexer_types"):
        text[key] = [text[key][old] for old in TEXT_LAYERS]
    text["first_k_dense_replace"] = text["mlp_layer_types"].count("dense")
    linear = text["linear_attn_config"]
    for key in ("kda_layers", "full_attn_layers"):
        linear[key] = [new for new, old in enumerate(TEXT_LAYERS) if old in linear[key]]
    vision["depth"] = 1

    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=f".{output.name}-"
    ) as work:
        model = Path(work) / "model"
        model.mkdir()
        for asset in assets:
            name = asset["path"]
            if name not in ("config.json", "deployment_guide.md"):
                shutil.copyfile(source / name, model / name)
        shutil.copyfile(provenance, model / "source_assets_manifest.json")
        shutil.copyfile(__file__, model / "trim_model.py")
        write_json(model / "config.json", config)
        write_json(
            model / "trim_manifest.json",
            {
                "mode": "dummy",
                "requested_source": "/external/ai/models/LLM/Shanghai_AI_Laboratory/Sage-S2.1-Flash",
                "official_source": "https://modelscope.cn/models/Shanghai_AI_Laboratory/Sage-S2.1-Flash",
                "source_config_sha256": sha256(source / "config.json"),
                "output_config_sha256": sha256(model / "config.json"),
                "text_backbone_depth": [original_depth, text["num_hidden_layers"]],
                "text_original_to_new": {
                    old: new for new, old in enumerate(TEXT_LAYERS)
                },
                "mtp_original_to_new": {original_depth: text["num_hidden_layers"]},
                "vision_depth": [original_vision_depth, vision["depth"]],
                "vision_original_to_new": {0: 0},
                "first_k_dense_replace": [3, text["first_k_dense_replace"]],
                "dtype": text["dtype"],
                "quantization": None,
            },
        )
        model.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = Path(__file__).with_name("source_assets_manifest.json")
    trim(args.source, args.output, manifest)
