"""TeNPy link sites with a common U(1)^Nv charge definition.

The counter automaton supplies the virtual charge-selection rules and target b.
"""

from dataclasses import dataclass

import numpy as np

try:
    from tenpy.linalg import np_conserved as npc
    from tenpy.networks.site import Site
except ModuleNotFoundError as error:
    if error.name == "tenpy":
        raise ModuleNotFoundError(
            "TeNPy is required for tn.sites; install this project "
            "in the Python environment used to run this module.", name="tenpy",
        ) from error
    raise

from ..constraints import VertexConstraints
from ..operators import link_operator
from ..ordering import LinkOrdering
from ..gauge import seam_links
from .charges import link_state_charges, target_charge_vector, vertex_charge_names

_DEFINITE_OPERATORS = ("I", "d", "d_dag", "n", "vacancy", "Z")


def _charge_info(ordering: LinkOrdering, conserve_seam=False, loop_parities=()) -> npc.ChargeInfo:
    names = vertex_charge_names(ordering.graph)
    return npc.ChargeInfo([1] * len(names) + [2] * (int(conserve_seam) + len(loop_parities)),
                          list(names) + (["N_seam_mod2"] if conserve_seam else [])
                          + [f"N_loop_{i}_mod2" for i in range(len(loop_parities))])


class DimerLinkSite(Site):
    """Hard-core link with basis labels '0','1' and full endpoint-count charges.

    Operators retain the core names I,d,d_dag,n,vacancy,Z; TeNPy also supplies Id
    and a trivial JW. All physical link operators are bosonic: no fermionic
    Jordan-Wigner string is required.
    """

    def __init__(self, ordering: LinkOrdering, link_id: int, *, chinfo=None, seam_sign=None, loop_parities=()):
        charges = link_state_charges(ordering.graph, link_id)
        names = vertex_charge_names(ordering.graph)
        if chinfo is None:
            chinfo = _charge_info(ordering, seam_sign is not None, loop_parities)
        conserve_seam = seam_sign is not None
        expected = _charge_info(ordering, conserve_seam, loop_parities)
        if chinfo != expected or tuple(chinfo.names) != tuple(expected.names):
            raise ValueError("chinfo must describe vertex U(1) charges and optionally the cylinder Z2 parity")
        loops = ([tuple(seam_links(ordering.graph))] if conserve_seam else []) + [links for links, _ in loop_parities]
        if loops:
            extra = np.array([[0] * len(loops), [int(link_id in links) for links in loops]], dtype=np.int64)
            charges = np.concatenate((charges, extra), axis=1)
        self.link_id = int(link_id)
        self.vertices = ordering.graph.links[self.link_id].vertices
        self.num_vertices = len(names)
        self.charge_vector = charges[1].copy()
        self.charge_vector.setflags(write=False)
        leg = npc.LegCharge.from_qflat(chinfo, charges)
        super().__init__(leg, state_labels=["0", "1"], sort_charge=True)
        if self.state_index("0") != 0 or self.state_index("1") != 1:
            raise RuntimeError("unexpected physical basis permutation for non-negative link charges")
        for name in _DEFINITE_OPERATORS:
            delta = (self.charge_vector if name == "d_dag" else
                     -self.charge_vector if name == "d" else np.zeros(len(self.charge_vector), dtype=np.int64))
            operator = npc.Array.from_ndarray(
                link_operator(name), [self.leg, self.leg.conj()],
                qtotal=chinfo.make_valid(delta), labels=["p", "p*"],
            )
            self.add_op(name, operator, need_JW=False, hc=False)
        self.hc_ops.update({"I": "I", "d": "d_dag", "d_dag": "d",
                            "n": "n", "vacancy": "vacancy", "Z": "Z"})
        self.test_sanity()


@dataclass(frozen=True)
class LinkSiteSet:
    """Sites in explicit MPS order with one shared charge-info object.

    The ordering owns the geometry; the individual TeNPy sites store only scalar,
    tuple and array metadata, so a full graph object is not attached to each site.
    """

    ordering: LinkOrdering
    chinfo: npc.ChargeInfo
    sites: tuple[DimerLinkSite, ...]
    seam_sign: int | None = None
    loop_parities: tuple = ()

    def __len__(self) -> int:
        return len(self.sites)


    def site_indices(self, configuration: int) -> tuple[int, ...]:
        """Physical site indices in MPS order for a geometric occupation mask."""
        occupations = self.ordering.to_mps_occupations(configuration)
        return tuple(site.state_index(str(n)) for site, n in zip(self.sites, occupations))


    def target_charge(self, constraints: VertexConstraints) -> np.ndarray:
        target = target_charge_vector(self.ordering.graph, constraints)
        if self.seam_sign is not None:
            target = np.append(target, (1 - self.seam_sign) // 2)
        if self.loop_parities:
            target = np.append(target, [(1 - sign) // 2 for _, sign in self.loop_parities])
        return target


def make_link_sites(ordering: LinkOrdering, *, seam_sign=None, loop_parities=()) -> LinkSiteSet:
    """Build all link sites in chain order, preserving geometric vertex-charge IDs.

    Monomers affect the separately supplied target vector, never the physical
    site dimensions. This function does not run ED or require an enumerated basis.
    """
    if seam_sign is not None:
        if type(seam_sign) is not int or seam_sign not in (-1, 1):
            raise ValueError("seam_sign must be+1,-1 orNone")
        if ordering.graph.periods[0] is not None or ordering.graph.periods[1] is None:
            raise ValueError("seam conservation requires a cylinder")
    chinfo = _charge_info(ordering, seam_sign is not None, loop_parities)
    sites = tuple(DimerLinkSite(ordering, link_id, chinfo=chinfo, seam_sign=seam_sign, loop_parities=loop_parities)
                  for link_id in ordering.mps_to_link)
    return LinkSiteSet(ordering, chinfo, sites, seam_sign, tuple(loop_parities))
