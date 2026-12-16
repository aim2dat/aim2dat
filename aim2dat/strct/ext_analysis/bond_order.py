"""Calculate bond orders."""

# Internal library imports
from aim2dat.strct import Structure
from aim2dat.strct.ext_analysis.decorator import external_analysis_method
from aim2dat.elements import get_val_electrons, get_element_groups


def _recursive_detect_rings(site_idx, coord, current_ring, rings):
    current_ring.append(site_idx)
    for neigh in coord["sites"][site_idx]["neighbours"]:
        if neigh["site_index"] in current_ring:
            if len(current_ring) > 2 and neigh["site_index"] == current_ring[0]:
                rings.append(set(current_ring))
            continue
        _recursive_detect_rings(neigh["site_index"], coord, current_ring.copy(), rings)


@external_analysis_method(attr_mapping=None)
def calc_bond_orders(structure: Structure, **cn_kwargs):
    """
    Determine bond orders of the structure. To do so, the coordination is calculated for each atom
    and based on heuristics the bond order is derived.

    Parameters
    ----------
    structure : aim2dat.strct.Structure
        Structure object.
    cn_kwargs :
        Optional keyword arguments passed on to the ``calculate_coordination`` function.

    Returns
    -------
    dict :
        Dictionary of tuples of site indices as keys and the bond order (``1``, ``2``, ``3`` or
        ``'aromatic'``) as values.
    """
    coord = structure.calc_coordination(**cn_kwargs)

    # Detect all bonds:
    bond_orders = {}
    val_e = [get_val_electrons(el) for el in structure.elements]
    blocked_bos = []
    for i, el in enumerate(structure.elements):
        if "pnictogen" in get_element_groups(el):  # TODO do this also for chalcogens?
            val_e[i] = 3
            if coord["sites"][i]["total_cn"] == 4:
                val_e[i] = -1
                for neigh in coord["sites"][i]["neighbours"]:
                    val_e[neigh["site_index"]] -= 1
                    bond_orders[tuple(sorted([i, neigh["site_index"]]))] = 1
                    blocked_bos.append(tuple(sorted([i, neigh["site_index"]])))
        elif "chalcogen" in get_element_groups(el):
            val_e[i] = 2
            if coord["sites"][i]["total_cn"] == 2:
                val_e[i] = 0
                for neigh in coord["sites"][i]["neighbours"]:
                    val_e[neigh["site_index"]] -= 1
                    bond_orders[tuple(sorted([i, neigh["site_index"]]))] = 1
                    blocked_bos.append(tuple(sorted([i, neigh["site_index"]])))
        elif "halogen" in get_element_groups(el) and coord["sites"][i]["total_cn"] == 1:
            val_e[i] = 0
            neigh = coord["sites"][i]["neighbours"][0]
            val_e[neigh["site_index"]] -= 1
            bond_orders[tuple(sorted([i, neigh["site_index"]]))] = 1
            blocked_bos.append(tuple(sorted([i, neigh["site_index"]])))
        for neigh in coord["sites"][i]["neighbours"]:
            bond_orders.setdefault(tuple(sorted([i, neigh["site_index"]])), 0)

    # Detect rings:
    rings = []
    for site_idx in range(len(structure)):
        _recursive_detect_rings(site_idx, coord, [], rings)

    zipped = list(zip([len(r) for r in rings], rings))
    zipped.sort(key=lambda point: point[0])
    all_ring_indices = set()
    rings = []
    for _, ring in zipped:
        if not ring.issubset(all_ring_indices):
            rings.append(ring)
            all_ring_indices.update(ring)

    for ring in rings:
        if any(coord["sites"][i]["total_cn"] > 3 for i in ring):
            continue

        for i, j in bond_orders:
            if i in ring and j in ring:
                bond_orders[(i, j)] = "aromatic"
                val_e[i] -= 1
                val_e[j] -= 1
                blocked_bos.append((i, j))
            elif (i in ring or j in ring) and bond_orders[(i, j)] != "aromatic":
                bond_orders[(i, j)] = 1
                val_e[i] -= 1
                val_e[j] -= 1
                blocked_bos.append((i, j))

    # Adjust bond orders:
    bos_changed = [0]
    while len(bos_changed) > 0:
        bos_changed = []
        for i, j in bond_orders:
            if (i, j) not in blocked_bos and val_e[i] > 0 and val_e[j] > 0:
                val_e[i] -= 1
                val_e[j] -= 1
                bond_orders[(i, j)] += 1
                bos_changed.append((i, j))

    return {key: val for key, val in bond_orders.items() if val == "aromatic" or val > 0}
