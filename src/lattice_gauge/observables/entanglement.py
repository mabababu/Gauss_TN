"""Verified axial link partitions, Schmidt distributions and fixed-link correlations."""

import numpy as np


def geometry_selection(ordering):
    graph = ordering.graph
    lx = max(v.coordinate[0] for v in graph.vertices) + 1
    ly = max(v.coordinate[1] for v in graph.vertices) + 1
    boundary = lx // 2
    anchors = [min(graph.vertices[v].coordinate[0] for v in graph.links[e].vertices)
               for e in ordering.mps_to_link]
    cut = sum(x < boundary for x in anchors)
    if not (0 < cut < len(anchors)) or any(x >= boundary for x in anchors[:cut]) or any(
            x < boundary for x in anchors[cut:]):
        raise ValueError("The chosen axial link partition is not a prefix of this MPS ordering")
    def center(link):
        return tuple(sum(graph.vertices[v].coordinate[k] for v in link.vertices) / 2 for k in (0, 1))
    targets = [link for link in graph.links if link.direction == "a1"]
    reference = min(targets, key=lambda link: (
        (center(link)[0] - (lx - 1) / 2) ** 2 + (center(link)[1] - ly // 2) ** 2, link.id))
    ref_center = center(reference)
    return {"lx": lx, "ly": ly, "cut": cut, "axial_boundary": boundary - .5,
            "left_link_ids": list(ordering.mps_to_link[:cut]),
            "right_link_ids": list(ordering.mps_to_link[cut:]),
            "reference_link": reference.id, "reference_center": list(ref_center),
            "orientation": "a1", "target_link_ids": [link.id for link in targets],
            "centers": {str(link.id): list(center(link)) for link in targets},
            "partition_convention": "Links with minimum endpoint x < Lx//2 belong to A; crossing links belong to A. The MPS prefix is checked explicitly."}


def measure_state(psi, link_sites, selection, *, correlations=True):
    from lattice_gauge.observables.mps import link_densities, norm_squared, validate_state
    validate_state(psi, link_sites)
    entropy = np.asarray(psi.entanglement_entropy(), dtype=float)
    schmidt = np.asarray(psi.get_SL(selection["cut"]))
    probabilities = np.sort(np.abs(schmidt.ravel()) ** 2)[::-1]
    probabilities /= probabilities.sum()
    positive = probabilities[probabilities > 0]
    direct_entropy = float(-np.sum(positive * np.log(positive)))
    if abs(direct_entropy - entropy[selection["cut"] - 1]) > 1.e-9:
        raise ValueError("Schmidt weights and entropy disagree at the selected bond")
    result = {"entropy": entropy.tolist(), "schmidt_probabilities": probabilities.tolist(),
              "central_entropy": direct_entropy, "entropy_units": "nats (natural logarithm)",
              "central_bond": selection["cut"], "correlations": []}
    if not correlations:
        return result
    ordering = link_sites.ordering
    density = link_densities(psi, link_sites)
    tensor_norm = norm_squared(psi) / abs(psi.norm) ** 2
    reference = selection["reference_link"]
    targets = selection["target_link_ids"]
    joint = np.asarray(psi.correlation_function("n", "n",
        sites1=[ordering.position_of(reference)],
        sites2=[ordering.position_of(e) for e in targets], autoJW=False))[0] / tensor_norm
    if np.max(np.abs(joint.imag)) > 1.e-9:
        raise ValueError("Non-real occupation correlation")
    x0, y0 = selection["reference_center"]
    for edge, value in zip(targets, joint.real):
        x, y = selection["centers"][str(edge)]
        connected = float(value - density[reference] * density[edge])
        bound = np.sqrt(max(0., density[reference] * (1. - density[reference])
                                * density[edge] * (1. - density[edge])))
        if abs(connected) > bound + 1.e-9:
            raise ValueError("Covariance violates the Cauchy-Schwarz bound")
        if edge == reference and abs(connected - density[reference] * (1 - density[reference])) > 1.e-9:
            raise ValueError("Self-correlation does not equal occupation variance")
        result["correlations"].append({"link_id": edge, "x": x, "y": y,
            "dx": x - x0, "dy": y - y0, "same_axial_row": y == y0,
            "reference_density": float(density[reference]), "density": float(density[edge]),
            "joint": float(value), "connected": connected})
    return result
