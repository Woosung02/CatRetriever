"""Local periodic adsorption graphs, adapted from SurfGraph.

Authors of SurfGraph: Tristan Maxson and Siddharth Deshpande.
Source: https://gitlab.com/jgreeley-group/graph-theory-surfaces
SPDX-License-Identifier: LGPL-2.1-or-later

Modified for CatRetriever: local two-hop graph construction, ASE tag-based
adsorbate identification, and a single representative-selection interface.
See THIRD_PARTY_NOTICES.md and licenses/LGPL-2.1.txt.
"""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import networkx as nx
import numpy as np
from ase.neighborlist import NeighborList, natural_cutoffs
from networkx.algorithms.isomorphism import categorical_edge_match, categorical_node_match

NODE_MATCH = categorical_node_match(["index", "ads"], [-1, False])
EDGE_MATCH = categorical_edge_match("bond", "")


def adsorbate_indices(atoms):
    indices = np.flatnonzero(atoms.get_tags() == 2).tolist()
    if not indices:
        raise ValueError("Expected adsorbate atoms with ASE tag 2")
    return indices


def site_graph(atoms):
    adsorbates = set(adsorbate_indices(atoms))
    neighbors = NeighborList(natural_cutoffs(atoms, mult=1.1),
                             self_interaction=False, bothways=True, skin=0.25)
    neighbors.update(atoms)
    local = set(adsorbates)
    queue = deque((index, 0) for index in sorted(adsorbates))
    while queue:
        index, depth = queue.popleft()
        if depth == 2:
            continue
        for neighbor in neighbors.get_neighbors(index)[0]:
            if neighbor not in local:
                local.add(neighbor)
                queue.append((neighbor, depth + 1))

    graph = nx.Graph()
    grid = (2, 2, 0)
    for index in sorted(local):
        adjacent, offsets = neighbors.get_neighbors(index)
        for shift in product(range(-2, 3), range(-2, 3), [0]):
            node = (int(index), *shift)
            graph.add_node(node, index=int(index))
            for neighbor, offset in zip(adjacent, offsets):
                if neighbor not in local:
                    continue
                target_shift = tuple(np.asarray(shift) + offset)
                if any(abs(value) > bound for value, bound in zip(target_shift, grid)):
                    continue
                if (atoms.get_distance(index, neighbor, mic=True) > 10
                        and ((index in adsorbates) != (neighbor in adsorbates))):
                    continue
                target = (int(neighbor), *target_shift)
                graph.add_node(target, index=int(neighbor))
                graph.add_edge(
                    node, target, bond="".join(sorted([atoms[index].symbol, atoms[neighbor].symbol])),
                    dist=2 - int(index in adsorbates) - int(neighbor in adsorbates),
                    ads_only=0 if index in adsorbates and neighbor in adsorbates else 2,
                )
    anchor = (min(adsorbates), 0, 0, 0)
    # Radius 1 in the original weighted graph: adsorbate bond + one surface bond.
    environment = nx.ego_graph(graph, anchor, radius=3, distance="dist").copy()
    full_adsorbate = nx.ego_graph(graph, anchor, radius=0, distance="ads_only")
    for node in full_adsorbate:
        environment.add_node(node, ads=True)
    return environment


def unique_sites(adslabs, workers=1):
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            graphs = list(pool.map(site_graph, adslabs))
    else:
        graphs = [site_graph(atoms) for atoms in adslabs]
    representatives = []
    for index, graph in enumerate(graphs):
        if not any(nx.is_isomorphic(graph, graphs[other], node_match=NODE_MATCH,
                                    edge_match=EDGE_MATCH) for other in representatives):
            representatives.append(index)
    return representatives
