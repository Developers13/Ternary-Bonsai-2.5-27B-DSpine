"""NInfer converter override: quantize non-QKV DSpine projections to Q4 (q4_g64_fp16).

Keeps fused QKV projections at Q8 (required for context_key/value sharing) and
the DSpine bridge + norms in BF16 (required for serial refinement precision).
"""

from tools.convert.methods import grouped_absmax
from tools.convert.official_recipes import Q4

Q4_SUFFIXES = (
    "/feature_projection",
    "/attention/output",
    "/mlp/gate",
    "/mlp/up",
    "/mlp/down",
)


def configure(model, recipe, sources) -> None:
    for name in model.parameters:
        if name.endswith(Q4_SUFFIXES):
            recipe.assign(name, format=Q4, method=grouped_absmax)
