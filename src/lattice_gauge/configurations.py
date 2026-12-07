"""Geometric occupation masks: bit e is the occupation of link e."""

from numbers import Integral


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


def validate_configuration(configuration: int, *, num_links: int) -> int:
    """Normalize a mask, rejecting negative values or bits outside the graph."""
    num_links = _integer(num_links, "num_links")
    mask = _integer(configuration, "configuration")
    if mask.bit_length() > num_links:
        raise ValueError("configuration contains occupied links outside the graph")
    return mask


def occupied_links(configuration: int, *, num_links: int) -> tuple[int, ...]:
    """Return occupied link IDs in increasing geometric-ID order."""
    mask = validate_configuration(configuration, num_links=num_links)
    links = []
    while mask:
        lowest = mask & -mask
        links.append(lowest.bit_length() - 1)
        mask ^= lowest
    return tuple(links)
