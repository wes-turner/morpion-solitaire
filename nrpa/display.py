"""Human-readable formatting of NRPA level specs."""

_ADAPT_SHORT = {"best": "b", "advantage": "a", "softmax": "s"}


def levels_list_to_display(levels: list[dict]) -> str:
    """Convert a structured levels list to a human-readable display string.

    Format: NxPa NxPb ... | [alpha,gamma] [alpha,gamma] ...

    Each level is shown as N×P followed by a single-char adapt indicator
    (a=advantage, b=best). Alpha and gamma are shown as [α,γ] pairs
    truncated to 2 decimal places.

    Args:
        levels: List of level dicts, each with keys:
            n (int), p (int), adapt (str),
            alpha (float), gamma (float).

    Returns:
        Display string like "30×10a 300×1b | [1.00,1.00] [1.00,1.00]"
    """
    shape_parts = []
    param_parts = []
    for level in levels:
        n = level["n"]
        p = level["p"]
        adapt = level.get("adapt", "best")
        alpha = level.get("alpha", 1.0)
        gamma = level.get("gamma", 1.0)

        a = _ADAPT_SHORT.get(adapt, adapt[0])
        shape_parts.append(f"{n}×{p}{a}")
        param_parts.append(f"[{alpha:.2f},{gamma:.2f}]")

    return " ".join(shape_parts) + " | " + " ".join(param_parts)
