from __future__ import annotations


ALL_IN_STACK_FRACTION_THRESHOLD = 0.70


def apply_all_in_threshold(
    size: float | None,
    effective_stack_size: float | None,
    *,
    threshold: float = ALL_IN_STACK_FRACTION_THRESHOLD,
) -> float | None:
    if size is None:
        return None
    raw_size = float(size)
    if effective_stack_size is None:
        return raw_size
    stack = float(effective_stack_size)
    if stack <= 0.0:
        return raw_size
    if raw_size >= threshold * stack:
        return round(stack, 1)
    return raw_size
