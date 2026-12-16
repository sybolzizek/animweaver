"""Partition source mesh faces across explicit edge barriers.

Combinatorial topology only: no geometry, anatomy, region semantics, material,
inside/outside or closed-loop separation is inferred.
"""

import hashlib
import json

import numpy as np


def _index(value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < 0
    ):
        raise ValueError("Mesh indices must be nonnegative integers")
    return int(value)


def partition_faces(faces, *, barrier_edges=(), vertex_count=None):
    """Return deterministic face components, retaining source polygon IDs.

    A barrier stops adjacency only through that exact source edge. Alternate
    routes, holes, nonmanifold joins and disconnected parts retain their actual
    topology. Repeating/reversing a barrier is idempotent. Input is not mutated.
    """
    if vertex_count is not None:
        vertex_count = _index(vertex_count)
    source = []
    incidence = {}
    for face in faces:
        ids = [_index(value) for value in face]
        if len(ids) < 3 or len(set(ids)) != len(ids):
            raise ValueError("Faces require at least three distinct vertex indices")
        if vertex_count is not None and any(i >= vertex_count for i in ids):
            raise ValueError("Face index exceeds the supplied vertex count")
        index = len(source)
        source.append(ids)
        for first, second in zip(ids, ids[1:] + ids[:1]):
            edge = tuple(sorted((first, second)))
            incidence.setdefault(edge, []).append(index)
    barriers = set()
    requested = 0
    for edge in barrier_edges:
        ids = [_index(value) for value in edge]
        if len(ids) != 2 or ids[0] == ids[1]:
            raise ValueError("Barrier edges require two distinct source vertex IDs")
        key = tuple(sorted(ids))
        if key not in incidence:
            raise ValueError("Barrier is not an edge of the supplied source faces")
        barriers.add(key)
        requested += 1
    parent = list(range(len(source)))
    rank = [0] * len(source)

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first, second):
        first, second = find(first), find(second)
        if first == second:
            return
        if rank[first] < rank[second]:
            first, second = second, first
        parent[second] = first
        if rank[first] == rank[second]:
            rank[first] += 1

    for edge, adjacent in incidence.items():
        if edge not in barriers:
            for index in adjacent[1:]:
                union(adjacent[0], index)
    root_regions, labels, regions = {}, [], []
    for index in range(len(source)):
        root = find(index)
        if root not in root_regions:
            root_regions[root] = len(regions)
            regions.append([])
        label = root_regions[root]
        labels.append(label)
        regions[label].append(index)
    separating = sum(
        len({labels[index] for index in incidence[edge]}) > 1 for edge in barriers
    )
    return {
        "face_regions": labels,
        "regions": regions,
        "barrier_edges": [list(edge) for edge in sorted(barriers)],
        "face_topology_sha256": hashlib.sha256(
            json.dumps(source, separators=(",", ":")).encode("ascii")
        ).hexdigest(),
        "vertex_count": vertex_count,
        "face_count": len(source),
        "report": {
            "region_count": len(regions),
            "source_edge_count": len(incidence),
            "source_boundary_edges": sum(len(rows) == 1 for rows in incidence.values()),
            "source_nonmanifold_edges": sum(
                len(rows) > 2 for rows in incidence.values()
            ),
            "requested_barriers": requested,
            "distinct_barriers": len(barriers),
            "separating_barriers": separating,
            "nonseparating_barriers": len(barriers) - separating,
            "scope": "Source face connectivity after removing explicit edge adjacency. Region IDs follow first source-face occurrence; no anatomy, material, geometric validity or inside/outside is inferred. A closed path need not separate a surface. Fingerprint covers ordered face loops, not positions or semantic vertex identity.",
        },
    }
