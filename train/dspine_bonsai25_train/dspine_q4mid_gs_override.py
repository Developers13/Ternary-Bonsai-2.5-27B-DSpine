"""NInfer converter override: Q4 MLP + grouped_search(negative_scales=True) across all DSpine projections.

Keeps feature_projection, fused attention QKV (+ context sharing), and attention/output at Q8
(q8_g32_fp16), quantizes /mlp/{gate,up,down} to Q4 (q4_g64_fp16), and upgrades every quantized
projection from grouped_absmax to error-minimizing grouped_search with negative_scales=True.
Bridge + norms remain BF16.
"""

from tools.convert.methods import grouped_search
from tools.convert.official_recipes import Q4, Q8

Q4_SUFFIXES = (
    "/mlp/gate",
    "/mlp/up",
    "/mlp/down",
)


def configure(model, recipe, sources) -> None:
    for name, parameter in model.parameters.items():
        if not parameter.projection or name.startswith("dspine/bridge/") or "/context_" in name:
            continue
        fmt = Q4 if name.endswith(Q4_SUFFIXES) else Q8
        recipe.assign(
            name,
            format=fmt,
            method=grouped_search,
            parameters={"negative_scales": True},
        )
