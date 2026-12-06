#!/usr/bin/env python3
"""Dry-run validate an exported DSpine HF directory with ninfer-all/tools/convert/dspine.py."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ninfer-tools", required=True, help="Path to ninfer-all repo root (containing tools/)")
    ap.add_argument("--dspine-dir", required=True, help="Exported HF directory (config.json + model.safetensors)")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.ninfer_tools).resolve()))
    from tools.convert.dspine import RECIPES, _check_markers, build_model, dspine_config
    from tools.convert.recipe import Recipe
    from tools.convert.sources.safetensors import SafetensorsSource

    with SafetensorsSource(args.dspine_dir) as store:
        cfg = dspine_config(store.config)
        _check_markers(store)
        out_w = store.read_flat("selected_prefix_bridge.out.weight")
        if bool(torch.any(out_w != 0)):
            raise AssertionError("selected_prefix_bridge.out.weight is nonzero!")
        model = build_model(store)
        recipe = Recipe(model)
        RECIPES["dspine_q8"](model, recipe, {"base": store})

    print("PASS: exported DSpine checkpoint satisfies all ninfer-all dspine.py checks!")
    print("  architectures:", cfg["architectures"])
    print("  dspine_config:", cfg["dspine_config"])
    print("  parameters:", len(model.parameters))


if __name__ == "__main__":
    main()
