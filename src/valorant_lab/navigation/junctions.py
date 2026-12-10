"""Offline junction preparation inside already surveyed, flat corridors.

Splitting a verified segment preserves its provenance. A nonzero connector is
only a candidate until keyboard traversal is approved separately. No live pose,
enemy state or per-destination route is supplied by this module.
"""
import copy
import heapq
import numpy as np
from .planning import project_segment


VERSION = 'lotus-a-junctions-v6'


def prepare_junctions(graph):
    if graph.static is None or not all(e['bidirectional'] and e['verified'] for e in graph.data['edges']):
        raise ValueError('Junction preparation requires surveyed bidirectional same-floor corridors')
    result = copy.deepcopy(graph.data)
    result.update(version=VERSION, runtime_qualified=False, status='junction_candidates_not_traversed')
    nodes = {k: p.copy() for k, p in graph.nodes.items()}
    cuts = [[(0., e['a']), (1., e['b'])] for e in graph.data['edges']]
    added = []

    def point_name(p):
        for name, q in nodes.items():
            if np.linalg.norm(p-q) < 1e-7:
                return name
        name = f'junction_{len(nodes):03d}'
        nodes[name] = p.copy()
        result['nodes'][name] = dict(name='通路中途接入口', point=[float(p[0]), 0., float(p[1])], target=False)
        return name

    def cross(a, b):
        return float(a[0]*b[1]-a[1]*b[0])

    # A geometric crossing on this audited flat map must be a graph junction.
    # Other floors and one-way drops are deliberately not inferred here.
    for i, e in enumerate(graph.data['edges']):
        a, b = graph.nodes[e['a']], graph.nodes[e['b']]
        for j in range(i):
            f = graph.data['edges'][j]
            c, d = graph.nodes[f['a']], graph.nodes[f['b']]
            v, w = b-a, d-c
            divisor = cross(v, w)
            if abs(divisor) < 1e-9:
                continue
            t, u = cross(c-a, w)/divisor, cross(c-a, v)/divisor
            if not (0 <= t <= 1 and 0 <= u <= 1):
                continue
            p = a+t*v
            if not graph.static.contains(p):
                raise ValueError('Surveyed intersection left supported floor')
            name = point_name(p)
            cuts[i].append((t, name)); cuts[j].append((u, name))

    # Just as a player can join a nearby corridor, an encountered junction can
    # join it too. v5 only allowed this for the initial @start.
    for name, p in list(nodes.items()):
        for i, e in enumerate(graph.data['edges']):
            if name in (e['a'], e['b']):
                continue
            q, distance, t = project_segment(p, graph.nodes[e['a']], graph.nodes[e['b']])
            if not (1e-7 < t < 1-1e-7 and distance <= e['attach_radius']):
                continue
            if not graph.static.segment_clear(p, q):
                continue
            other = point_name(q)
            cuts[i].append((t, other))
            if name != other:
                added.append((distance, name, other, i))

    edges = []; seen = set(); adjacent = {k: [] for k in nodes}

    def add(edge):
        a, b = edge['a'], edge['b']; key = tuple(sorted((a, b)))
        if a == b or key in seen:
            return
        if not graph.static.segment_clear(nodes[a], nodes[b]):
            raise ValueError('Junction edge left reserved clearance')
        seen.add(key); edges.append(edge)
        distance = float(np.linalg.norm(nodes[a]-nodes[b]))
        adjacent[a].append((b, distance)); adjacent[b].append((a, distance))

    for i, entries in enumerate(cuts):
        original = graph.data['edges'][i]
        ordered = sorted(set(entries))
        for (_, left), (_, right) in zip(ordered, ordered[1:]):
            edge = copy.deepcopy(original)
            edge.update(a=left, b=right, inherited_segment=[original['a'], original['b']])
            add(edge)

    def distance(start, goal):
        queue = [(0., start)]; costs = {start: 0.}
        while queue:
            cost, name = heapq.heappop(queue)
            if cost != costs[name]:
                continue
            if name == goal:
                return cost
            for nxt, w in adjacent[name]:
                total = cost+w
                if total < costs.get(nxt, float('inf')):
                    costs[nxt] = total; heapq.heappush(queue, (total, nxt))
        return float('inf')

    connectors = []
    for direct, left, right, parent in sorted(added):
        # Do not proliferate tiny near-collinear alternatives with no benefit.
        previous = distance(left, right)
        if previous <= direct+.05:
            continue
        edge = dict(a=left, b=right, bidirectional=True, verified=False,
                    attach_radius=1.4, kind='same_floor_corridor_connector',
                    projected_on=[graph.data['edges'][parent]['a'], graph.data['edges'][parent]['b']])
        add(edge)
        connectors.append(dict(a=left, b=right, metres=direct, prior_metres=previous))
    result['edges'] = edges
    return result, dict(parent_version=graph.data['version'], nodes=len(nodes),
                        edges=len(edges), connectors=connectors, learning_updates=0)
