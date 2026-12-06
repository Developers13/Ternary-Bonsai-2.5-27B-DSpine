"""NInfer converter override: quantize only MLP projections to Q4 (q4_g64_fp16).

Keeps feature_projection, attention/query (+2), and attention/output at Q8 (q8_g32_fp16),
and bridge + norms at BF16 for maximum acceptance while keeping VRAM low enough for --adaptive-mtp.
"""

from tools.convert.methods import grouped_absmax
from tools.convert.official_recipes import Q4

Q4_SUFFIXES = (
    "/mlp/gate",
    "/mlp/up",
    "/mlp/down",
)


def configure(model, recipe, sources) -> None:
    for name in model.parameters:
        if name.endswith(Q4_SUFFIXES):
            recipe.assign(name, format=Q4, method=grouped_absmax)
