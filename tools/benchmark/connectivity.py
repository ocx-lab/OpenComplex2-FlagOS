# From open-complex-hw b711ca7, opencomplex/inference/connectivity.py (see oc2_ascend/LICENSE).
"""Connectivity prior for predicted multi-copy assemblies.

Rigidly move disconnected contact components toward their nearest neighbors.
At each step the globally nearest inter-component pair closes to gap. Each
existing component stays rigid, and the displacement bound guarantees no new
inter-component distance smaller than gap (triangle inequality).
This is an explicit additional prior, not an equivalent source solver.
"""

import numpy as np
from scipy.spatial import cKDTree


def component_labels(count, edges):
    parent = list(range(count))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in edges:
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)
    roots = [find(i) for i in range(count)]
    return roots, len(set(roots))


def contacts(points, cutoff):
    edges, distances, nearest = [], {}, {}
    trees = [cKDTree(p) for p in points]
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            values, target = trees[j].query(points[i], k=1)
            k = int(np.argmin(values))
            d = float(values[k])
            distances[i, j] = d
            nearest[i, j] = (points[i][k].copy(), points[j][int(target[k])].copy())
            if d <= cutoff:
                edges.append((i, j))
    labels, number = component_labels(len(points), edges)
    return labels, number, distances, nearest, edges


def repair(points, cutoff=5.0, gap=4.5):
    assert 0 < gap < cutoff
    assert len(points) >= 2 and all(p.ndim == 2 and p.shape[1] == 3 and len(p) for p in points)
    assert all(np.isfinite(p).all() for p in points)
    work = [np.array(p, dtype=np.float64, copy=True) for p in points]
    shifts = np.zeros((len(points), 3), dtype=np.float64)
    labels, number, distances, nearest, edges = contacts(work, cutoff)
    initial_number = number
    initial_labels = labels.copy()
    history = []
    before_center = np.concatenate(work).mean(0)
    while number > 1:
        d, i, j = min((d, i, j) for (i, j), d in distances.items() if labels[i] != labels[j])
        a = [k for k in range(len(work)) if labels[k] == labels[i]]
        b = [k for k in range(len(work)) if labels[k] == labels[j]]
        left, right = nearest[i, j]
        direction = (right - left) / d
        total = direction * (d - gap)
        size_a = sum(len(work[k]) for k in a)
        size_b = sum(len(work[k]) for k in b)
        delta_a = total * (size_b / (size_a + size_b))
        delta_b = -total * (size_a / (size_a + size_b))
        for group, delta in [(a, delta_a), (b, delta_b)]:
            for k in group:
                work[k] += delta
                shifts[k] += delta
        previous_number = number
        labels, number, distances, nearest, edges = contacts(work, cutoff)
        # Check all newly interacting original fragments, not just the chosen
        # atom pair. Previously existing clashes inside a component stay put.
        cross = [
            value for (x, y), value in distances.items() if initial_labels[x] != initial_labels[y]
        ]
        assert not cross or min(cross) >= gap - 1e-8
        assert number < previous_number
        history.append(
            {
                "original_contact_groups": [a, b],
                "nearest_chain_pair": [i, j],
                "initial_nearest_distance_A": d,
                "target_gap_A": gap,
                "delta_left_A": delta_a.tolist(),
                "delta_right_A": delta_b.tolist(),
                "remaining_components": number,
            }
        )
        assert len(history) <= len(points) - 1
    after_center = np.concatenate(work).mean(0)
    assert np.allclose(before_center, after_center, atol=1e-9, rtol=1e-12)
    return shifts, {
        "prior": "Connected predicted polymer assembly",
        "GT_used": False,
        "source_loss_unchanged_claim": False,
        "contact_cutoff_A": cutoff,
        "new_contact_gap_A": gap,
        "components_before": initial_number,
        "components_after": number,
        "changed": initial_number > 1,
        "steps": history,
        "per_chain_translation_A": shifts.tolist(),
        "existing_contact_component_internal_geometry_preserved": True,
        "new_interfragment_min_distance_ge_gap": True,
    }
