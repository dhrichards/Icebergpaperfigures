"""Extract surface crossings and detached areas from final Kraken checkpoints.

Run on a single MPI rank with FEniCSx, adios4dolfinx, NumPy and pandas.
Example: python extract_calving.py /path/to/checkpoints -o calving_plot_data.csv
Pass one or more directories or individual iceshelf*_end.bp paths.
Check termination flags first. The solver can save an end checkpoint on failure.
A detached fragment need not contain the front. The surface measurement is
independent of this area diagnostic.
"""
import argparse
from pathlib import Path
from collections import defaultdict, deque
import re
import numpy as np
import pandas as pd

TOP_FRONT_POINTS = {}

# Must match the function space used when saving w_damage.
FIELD = 'w_damage'
SPACE = 'mixed'                     # 'mixed': CG1 x CG1; 'scalar': CG1
DAMAGE_COMPONENT = 0

#%% Geometry and checkpoint functions


def parse_name(path):
    number = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
    keys = 'L H l dtstar sigmac n level Kic cellfactor T'.split()
    result = {}
    for key in keys:
        match = re.search(r'(?:^|_)' + key + '(' + number + r')(?=_|$)', path.stem)
        result[key] = float(match.group(1)) if match else np.nan
    if not np.isfinite(result['H']) or result['H'] <= 0:
        raise ValueError(f'Cannot obtain positive H from {path.name}')
    return result


def polygon_area(p):
    if len(p) < 3:
        return 0.0
    p = np.asarray(p)
    # Translate before taking cross products to avoid large-coordinate cancellation.
    p = p - p[0]
    return abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) -
               np.dot(p[:, 1], np.roll(p[:, 0], -1))) / 2


def clip_triangle(p, values, threshold):
    """Exact sublevel polygon for a linear scalar field on one triangle."""
    polygon = []
    for i in range(3):
        j = (i + 1) % 3
        inside_i, inside_j = values[i] < threshold, values[j] < threshold
        if inside_i:
            polygon.append(p[i])
        if inside_i != inside_j:
            fraction = (threshold - values[i]) / (values[j] - values[i])
            polygon.append(p[i] + fraction * (p[j] - p[i]))
    return np.asarray(polygon).reshape(-1, 2)


def find_calved_region(points, triangles, damage, threshold=0.5, anchor_x=None):
    """Connect sublevel polygons across shared edges with positive open length.

    Anchor on boundary EDGES at x=anchor_x (default min(x)), never on an
    arbitrary fraction of cells. For a nonvertical upstream boundary, replace
    the anchor predicate with the appropriate tagged boundary edges.
    """
    points, triangles = np.asarray(points), np.asarray(triangles, dtype=int)
    damage = np.asarray(damage)
    if points.ndim != 2 or points.shape[1] != 2 or triangles.shape[1] != 3:
        raise ValueError('Expected 2D coordinates and triangular cells')
    if damage.shape != (len(points),) or not np.all(np.isfinite(damage)):
        raise ValueError('Expected one finite damage value per point')
    if not np.all(np.isfinite(points)) or not 0 < threshold < 1:
        raise ValueError('Invalid coordinates or damage threshold')
    if np.min(damage) < -1e-6 or np.max(damage) > 1 + 1e-6:
        raise ValueError('Damage outside [0,1]; check field/component or solver')
    polygons = [clip_triangle(points[t], damage[t], threshold) for t in triangles]
    intact_area = np.array([polygon_area(p) for p in polygons])
    cell_area = np.array([polygon_area(points[t]) for t in triangles])
    if np.any(cell_area <= 0):
        raise ValueError('Degenerate triangle')
    active = intact_area > 0
    edge_cells = defaultdict(list)
    for i, t in enumerate(triangles):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edge_cells[tuple(sorted((a, b)))].append(i)
    adjacency = [[] for _ in triangles]
    anchor_x = points[:, 0].min() if anchor_x is None else anchor_x
    tol = 1e-9 * max(np.ptp(points[:, 0]), 1.0)
    seeds = set()
    anchor_edges = 0
    for edge, cells in edge_cells.items():
        if len(cells) > 2:
            raise ValueError('Non-manifold mesh edge')
        open_edge = min(damage[list(edge)]) < threshold
        if len(cells) == 1:
            if np.all(np.abs(points[list(edge), 0] - anchor_x) <= tol):
                anchor_edges += 1
                if open_edge and active[cells[0]]:
                    seeds.add(cells[0])
        elif open_edge:
            a, b = cells
            if active[a] and active[b]:
                adjacency[a].append(b)
                adjacency[b].append(a)
    if not anchor_edges or not seeds:
        raise ValueError('No intact upstream anchor edges; inspect boundary/damage')
    attached = np.zeros(len(triangles), dtype=bool)
    attached[list(seeds)] = True
    queue = deque(seeds)
    while queue:
        i = queue.popleft()
        for j in adjacency[i]:
            if not attached[j]:
                attached[j] = True
                queue.append(j)
    detached = active & ~attached
    # Report all disconnected fragments; do not silently remove small ones.
    visited = attached.copy()
    components = []
    for seed in np.flatnonzero(detached):
        if visited[seed]:
            continue
        visited[seed] = True
        queue = deque([seed])
        members = []
        while queue:
            i = queue.popleft()
            members.append(i)
            for j in adjacency[i]:
                if not visited[j]:
                    visited[j] = True
                    queue.append(j)
        components.append(float(intact_area[members].sum()))
    return dict(polygons=polygons, detached=detached, edge_cells=edge_cells,
                area=float(intact_area[detached].sum()),
                component_areas=sorted(components, reverse=True),
                domain_area=float(cell_area.sum()),
                damage_band_area=float((cell_area - intact_area).sum()))


def surface_calving_distance(points, damage, result, threshold, front_point=None):
    """Horizontal distance from the rightmost damaged surface point to the front.

    The crack point is the frontward d=threshold crossing of the rightmost
    damaged band on the top boundary, interpolated within its P1 edge. This
    selection is independent of detached components and can succeed even when
    the final through-crack connectivity is not resolved at this threshold.

    Follow the boundary from the upper left corner to the top-front corner.
    Automatic corner selection maximises x+z: appropriate for a mildly deformed
    rectangle with a roughly horizontal top and roughly vertical front. Supply
    front_point=(x,z) in metres to override this geometric assumption. Boundary
    tracing failures produce NaN, not a guess.
    """
    names = ['surface_distance_m', 'surface_crack_x_m', 'surface_crack_z_m',
             'surface_front_x_m', 'surface_front_z_m', 'surface_crack_width_m']
    out = dict.fromkeys(names, np.nan)
    out['surface_status'] = 'unavailable'
    out['surface_method'] = 'rightmost_top_threshold_crossing'
    try:
        edges = {edge: cells[0] for edge, cells in result['edge_cells'].items()
                 if len(cells) == 1}
        neighbours = defaultdict(list)
        for a, b in edges:
            neighbours[a].append(b)
            neighbours[b].append(a)
        vertices = np.array(list(neighbours), dtype=int)
        if any(len(v) != 2 for v in neighbours.values()):
            raise ValueError('boundary is not a simple loop')
        tol = 1e-9 * max(np.ptp(points[:, 0]), 1.)
        left = vertices[np.abs(points[vertices, 0] - points[:, 0].min()) <= tol]
        if len(left) < 2:
            raise ValueError('cannot identify left boundary')
        start = left[np.argmax(points[left, 1])]
        if front_point is None:
            front = vertices[np.argmax(points[vertices, 0] + points[vertices, 1])]
        else:
            front = vertices[np.argmin(np.linalg.norm(points[vertices] - front_point, axis=1))]
        next_nodes = [v for v in neighbours[start] if v not in set(left)]
        if len(next_nodes) != 1 or front == start:
            raise ValueError('cannot identify upper boundary direction')
        path = [start, next_nodes[0]]
        visited = set(path)
        while path[-1] != front:
            nxt = [v for v in neighbours[path[-1]] if v != path[-2]][0]
            if nxt in visited:
                raise ValueError('top-front corner not reached')
            path.append(nxt)
            visited.add(nxt)
        # Split the top boundary at d=threshold. Only damage is used here;
        # a neighbouring cell's attached/detached label must not select the crack.
        segments = []
        for a, b in zip(path[:-1], path[1:]):
            cuts = [0., 1.]
            if (damage[a] < threshold) != (damage[b] < threshold):
                cuts.insert(1, float((threshold-damage[a])/(damage[b]-damage[a])))
            for lo, hi in zip(cuts[:-1], cuts[1:]):
                if hi <= lo:
                    continue
                dmid = damage[a] + .5*(lo+hi)*(damage[b]-damage[a])
                state = 'damage' if dmid >= threshold else 'intact'
                p = points[a] + lo*(points[b]-points[a])
                q = points[a] + hi*(points[b]-points[a])
                if segments and segments[-1][0] == state:
                    segments[-1][2] = q
                    segments[-1][3] = max(segments[-1][3], p, q, key=lambda pt: pt[0])
                else:
                    segments.append([state, p, q, max(p, q, key=lambda pt: pt[0])])
        bands = [seg for seg in segments if seg[0] == 'damage']
        if not bands:
            raise ValueError('no damaged band on the top surface')
        band = max(bands, key=lambda seg: seg[3][0])
        crack = band[3]
        distance = points[front, 0] - crack[0]
        if distance <= tol:
            raise ValueError('surface damage reaches or extends beyond the top-front corner')
        out.update(surface_distance_m=float(distance),
                   surface_crack_x_m=float(crack[0]), surface_crack_z_m=float(crack[1]),
                   surface_front_x_m=float(points[front, 0]), surface_front_z_m=float(points[front, 1]),
                   surface_crack_width_m=float(abs(band[2][0]-band[1][0])),
                   surface_status='ok')
    except ValueError as exc:
        out['surface_status'] = str(exc)
    return out


def read_final(path, field=FIELD, space=SPACE, component=DAMAGE_COMPONENT):
    """Read only mesh + damage; no constitutive parameters or momentum needed."""
    from mpi4py import MPI
    import adios4dolfinx
    from dolfinx import fem
    import basix.ufl
    times = np.asarray(adios4dolfinx.read_timestamps(
        path, MPI.COMM_WORLD, function_name=field), dtype=float)
    if not len(times) or not np.all(np.isfinite(times)):
        raise ValueError('No valid damage timestamps')
    time = float(times.max())
    mesh = adios4dolfinx.read_mesh(path, MPI.COMM_WORLD, time=time)
    if mesh.topology.dim != 2 or mesh.geometry.dim != 2:
        raise ValueError('This script supports planar 2D meshes only')
    if mesh.geometry.cmap.degree != 1:
        raise ValueError('Curved geometry requires a different integration scheme')
    element = basix.ufl.element('Lagrange', mesh.basix_cell(), 1)
    saved_element = (basix.ufl.mixed_element([element, element])
                     if space == 'mixed' else element)
    W = fem.functionspace(mesh, saved_element)
    w = fem.Function(W)
    adios4dolfinx.read_function(path, w, name=field, time=time)
    w.x.scatter_forward()
    d = w.sub(component).collapse() if space == 'mixed' else w
    V = d.function_space
    points = V.tabulate_dof_coordinates()[:, :2].copy()
    ncells = mesh.topology.index_map(2).size_local
    triangles = np.array([V.dofmap.cell_dofs(i) for i in range(ncells)])
    if triangles.shape[1] != 3:
        raise ValueError('Requires triangular CG1 damage')
    values = np.real_if_close(d.x.array)
    if np.iscomplexobj(values):
        raise ValueError('Complex damage values')
    return points, triangles, np.asarray(values).copy(), time


def analyse(path):
    """Return a complete set of threshold rows for a final checkpoint."""
    from mpi4py import MPI
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("Use one MPI rank to read the full mesh.")
    thresholds = (0.3, 0.5, 0.7)
    results = []
    meta = parse_name(path)
    points, triangles, damage, time = read_final(path)
    points *= meta['H']
    # The timestamp is dimensional (seconds), even though the mesh is not.
    t_fail_days = time / 86400
    if t_fail_days <= 0:
        raise ValueError('Time to failure must be positive')
    for threshold in thresholds:
        result = find_calved_region(points, triangles, damage, threshold)
        surface = surface_calving_distance(
            points, damage, result, threshold, TOP_FRONT_POINTS.get(path.name))
        surface['surface_distance_star'] = surface['surface_distance_m']/meta['H']
        surface['surface_rate_m_per_day'] = surface['surface_distance_m']/t_fail_days
        result['surface'] = surface
        detected = len(result['component_areas']) > 0
        area = result['area']
        row = dict(folder=path.name, **meta, **surface, status='ok', error='',
                   threshold=threshold, t_fail_seconds=time,
                   t_fail_days=t_fail_days,
                   separation_detected=detected,
                   calved_area_m2=area, equivalent_length_m=area/meta['H'],
                   event_mean_area_rate_m2_per_day=area/t_fail_days if detected else np.nan,
                   event_mean_rate_m_per_day=area/meta['H']/t_fail_days if detected else np.nan,
                   domain_area_m2=result['domain_area'],
                   damage_band_area_m2=result['damage_band_area'],
                   fragment_count=len(result['component_areas']),
                   largest_fragment_m2=max(result['component_areas'], default=0.))
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("-o", "--output", type=Path, default=Path("calving_plot_data.csv"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new path with -o.")
    paths = {}
    pattern = "iceshelf*_end.bp"
    for source in args.sources:
        if not source.exists():
            parser.error(f"Missing input: {source}")
        matches = [source] if source.match(pattern) else sorted(source.glob(pattern))
        if not matches:
            parser.error(f"No final checkpoints in {source}")
        for path in matches:
            if path.name in paths and paths[path.name].resolve() != path.resolve():
                parser.error(f"Conflicting copies of {path.name}")
            paths[path.name] = path
    results = []
    for path in paths.values():
        print(f"Reading {path}", flush=True)
        results.extend(analyse(path))
    pd.DataFrame(results).to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
