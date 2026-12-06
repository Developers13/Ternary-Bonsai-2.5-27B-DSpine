"""NInfer converter override: Q5 MLP + grouped_search(negative_scales=True) across all DSpine projections.

Keeps feature_projection, fused attention QKV (+ context sharing), and attention/output at Q8
(q8_g32_fp16), quantizes /mlp/{gate,up,down} to Q5 (q5_g64_fp16), and uses error-minimizing
grouped_search with negative_scales=True. Bridge + norms remain BF16.
"""

from tools.convert.methods import grouped_search
from tools.convert.official_recipes import Q5, Q8

Q5_SUFFIXES = (
    "/mlp/gate",
    "/mlp/up",
    "/mlp/down",
)


def configure(model, recipe, sources) -> None:
    for name, parameter in model.parameters.items():
        if not parameter.projection or name.startswith("dspine/bridge/") or "/context_" in name:
            continue
        fmt = Q5 if name.endswith(Q5_SUFFIXES) else Q8
        recipe.assign(
            name,
            format=fmt,
            method=grouped_search,
            parameters={"negative_scales": True},
        )
