"""Baseline that classifies every model/problem pair as robust."""


def are_robust(
    model_id: str, reasoning_effort: str, problems: list[str]
) -> list[bool]:
    """Return one true robustness label per input problem.

    Args:
        model_id: Evaluated model identifier, unused by this constant baseline.
        reasoning_effort: Evaluated decoding configuration, unused by this baseline.
        problems: Mathematical problem statements in evaluation order.

    Returns:
        Native ``True`` values aligned with ``problems``.
    """

    del model_id, reasoning_effort
    return [True for _ in problems]
