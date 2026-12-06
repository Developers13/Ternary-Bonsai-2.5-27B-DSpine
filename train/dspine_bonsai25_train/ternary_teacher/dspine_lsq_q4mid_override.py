"""NInfer converter override for the LSQ-QAT 5L drafts: store the learned scales verbatim.

For the MLP projections this writes ``codes = clamp(round(w / alpha), -8, 7)`` with
the binary16 per-(row, 64-group) scales learned by ``ternary_teacher/lsq_qat.py``
instead of letting ``grouped_search`` re-derive them.  The scales come from the
``lsq_scales.safetensors`` sidecar written by ``bake_lsq_export`` (env
``LSQ_SCALES``); keys use the converter's logical names (``dspine/layers/N/mlp/gate``).

Every other projection keeps the q4mid-gs recipe: Q4 MLP / Q8 elsewhere, both
error-minimising ``grouped_search`` with ``negative_scales=True``.
"""

import os

import torch
from safetensors.torch import load_file

from tools.artifact.formats import QuantFormat, get_format
from tools.convert.methods import grouped_search
from tools.convert.official_recipes import Q4, Q8

Q4_SUFFIXES = (
    "/mlp/gate",
    "/mlp/up",
    "/mlp/down",
)

_SCALES = None


def _scales():
    global _SCALES
    if _SCALES is None:
        path = os.environ.get("LSQ_SCALES", "")
        if not path or not os.path.exists(path):
            raise RuntimeError(
                f"LSQ_SCALES must point at the {os.path.basename(path) or 'lsq_scales.safetensors'} "
                "sidecar written by lsq_qat.bake_lsq_export"
            )
        _SCALES = load_file(path)
    return _SCALES


def lsq_grouped(request):
    """q4_g64 codes computed against the trained per-group binary16 scales."""

    spec = get_format(request.target.format)
    if not isinstance(spec, QuantFormat) or len(request.target.shape) != 2:
        raise ValueError(f"{request.target.id}: lsq_grouped needs a grouped-integer matrix")
    if spec.name != "q4_g64_fp16":
        raise ValueError(f"{request.target.id}: lsq_grouped targets q4_g64_fp16, got {spec.name}")
    n, k = request.target.shape
    if k % spec.group_size:
        raise ValueError(f"{request.target.id}: K={k} is not divisible by {spec.group_size}")
    name = request.inputs[0].parameter
    scales = _scales()
    if name not in scales:
        raise KeyError(f"{request.target.id}: no learned scale for {name} in LSQ_SCALES")
    a16 = scales[name]
    if tuple(a16.shape) != (n, k // spec.group_size):
        raise ValueError(
            f"{request.target.id}: learned scale shape {tuple(a16.shape)} != "
            f"{(n, k // spec.group_size)}"
        )

    a32 = a16.float()
    group = spec.group_size

    def produce(output):
        for begin in range(0, n, request.rows_per_chunk):
            end = min(n, begin + request.rows_per_chunk)
            rows = end - begin
            values = request.values(begin * k, end * k).reshape(rows, k)
            if not values.dtype.is_floating_point:
                raise TypeError("lsq_grouped source must provide floating-point values")
            a = a32[begin:end].view(rows, k // group, 1)
            codes = torch.clamp(
                torch.round(values.float().view(rows, k // group, group) / a),
                spec.qmin,
                spec.qmax,
            ).to(torch.int8)
            output.write_codes(begin, codes, a16[begin:end])

    return request.job(produce=produce)


def configure(model, recipe, sources) -> None:
    for name, parameter in model.parameters.items():
        if not parameter.projection or name.startswith("dspine/bridge/") or "/context_" in name:
            continue
        if name.endswith(Q4_SUFFIXES):
            recipe.assign(name, format=Q4, method=lsq_grouped)
        else:
            recipe.assign(
                name,
                format=Q8,
                method=grouped_search,
                parameters={"negative_scales": True},
            )