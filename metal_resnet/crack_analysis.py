import cv2
import numpy as np
from skimage.morphology import medial_axis, skeletonize
from scipy import ndimage as ndi
from scipy.spatial import KDTree


def clean_binary_mask(binary_mask, kernel_size=3, iterations=1):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    cleaned = cv2.morphologyEx(binary_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.dilate(cleaned, kernel, iterations=iterations)
    cleaned = cv2.erode(cleaned, kernel, iterations=iterations)
    return (cleaned > 0).astype(np.uint8)


def extract_skeleton(binary_mask):
    skeleton, dist_map = medial_axis(binary_mask, return_distance=True)
    if np.sum(skeleton) == 0:
        skeleton = skeletonize(binary_mask).astype(bool)
        dist_map = ndi.distance_transform_edt(binary_mask)
    return skeleton.astype(np.uint8), dist_map


def calculate_scale_px_to_mm(width_px, known_image_length_mm):
    if width_px <= 0:
        raise ValueError("Image width must be positive for calibration.")
    return known_image_length_mm / float(width_px)


def build_graph(points, k=6):
    if len(points) == 0:
        return {}
    k = min(k, len(points))
    kdtree = KDTree(points)
    graph = {i: [] for i in range(len(points))}
    _, indices = kdtree.query(points, k=k)

    if indices.ndim == 1:
        indices = indices[:, np.newaxis]

    for i, neighbors in enumerate(indices):
        for j in np.atleast_1d(neighbors):
            if i != j:
                dist = np.linalg.norm(points[i] - points[j])
                graph[i].append((j, dist))

    return graph


def kruskal_mst_length(points, graph):
    edges = []
    for i, neighbors in graph.items():
        for j, dist in neighbors:
            if i < j:
                edges.append((dist, i, j))

    edges.sort()
    parent = list(range(len(points)))

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py
            return True
        return False

    mst_length = 0.0
    for dist, i, j in edges:
        if union(i, j):
            mst_length += dist

    return mst_length


def longest_path_coords(points, graph):
    if len(points) < 2:
        return points

    center = points.mean(axis=0)
    distances_from_center = np.linalg.norm(points - center, axis=1)
    start_idx = np.argmax(distances_from_center)

    visited = {start_idx}
    queue = [(start_idx, [start_idx])]
    longest_path = [start_idx]

    while queue:
        node, path = queue.pop(0)
        if len(path) > len(longest_path):
            longest_path = path
        for neighbor, _ in graph.get(node, []):
            if neighbor not in visited and len(path) < len(points):
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))

    return points[longest_path]


def get_width(y, x, skel, dist_map, win=5):
    H, W = skel.shape
    x0, x1 = max(x - win, 0), min(x + win, W)
    y0, y1 = max(y - win, 0), min(y + win, H)
    local = skel[y0:y1, x0:x1]
    coords = np.column_stack(np.where(local > 0))
    if len(coords) < 2:
        return 0.0, None, None
    coords[:, 1] += x0
    coords[:, 0] += y0
    _, eigvecs = np.linalg.eigh(np.cov(coords.T))
    direction = eigvecs[:, -1]
    if direction[0] < 0:
        direction = -direction
    normal = np.array([-direction[1], direction[0]])
    normal_len = np.linalg.norm(normal)
    if normal_len > 0:
        normal = normal / normal_len
    r = dist_map[y, x]
    p1 = (int(round(x - normal[0] * r)), int(round(y - normal[1] * r)))
    p2 = (int(round(x + normal[0] * r)), int(round(y + normal[1] * r)))
    return 2.0 * r, p1, p2


def analyze_crack_mask(pred_mask, known_image_length_mm=75.0, min_component_size=10):
    pred_mask = np.asarray(pred_mask)
    if pred_mask.ndim == 3:
        pred_mask = cv2.cvtColor(pred_mask, cv2.COLOR_BGR2GRAY)

    binary_mask = (pred_mask > 0).astype(np.uint8)
    if np.sum(binary_mask) == 0:
        raise ValueError("Predicted mask contains no crack pixels.")

    binary_mask = clean_binary_mask(binary_mask, kernel_size=3, iterations=1)
    skeleton, dist_map = extract_skeleton(binary_mask)

    h, w = binary_mask.shape
    alpha_c = calculate_scale_px_to_mm(w, known_image_length_mm)

    num_labels, labels = cv2.connectedComponents(skeleton, connectivity=8)
    if num_labels <= 1:
        raise ValueError("No skeleton components found in the mask.")

    comp_sizes = sorted(
        [(np.sum(labels == lbl), lbl) for lbl in range(1, num_labels)],
        reverse=True
    )

    components = []
    for size, lbl in comp_sizes:
        if size >= min_component_size:
            components.append((lbl, (labels == lbl).astype(np.uint8)))

    if len(components) == 0:
        raise ValueError("No crack components passed the minimum size filter.")

    total_length_px = 0.0
    all_mst_lengths = []
    all_ordered_coords = []
    all_skeleton_masks = []
    all_path_lengths = []
    component_summaries = []
    agg_widths = []

    for comp_id, (lbl, comp_mask) in enumerate(components):
        raw_pts = np.column_stack(np.where(comp_mask > 0))
        if len(raw_pts) < 2:
            continue

        sort_order = np.lexsort((raw_pts[:, 1], raw_pts[:, 0]))
        points = raw_pts[sort_order]

        graph = build_graph(points, k=6)
        mst_len = kruskal_mst_length(points, graph)
        ordered_coords = longest_path_coords(points, graph)

        # Compute Euclidean path length along the ordered skeleton coordinates
        path_len = 0.0
        if len(ordered_coords) > 1:
            deltas = np.diff(ordered_coords.astype(np.float32), axis=0)
            dists = np.linalg.norm(deltas, axis=1)
            path_len = float(dists.sum())

        widths = []
        for y, x in ordered_coords:
            w_px, _, _ = get_width(int(y), int(x), comp_mask, dist_map, win=5)
            widths.append(w_px)

        # Use path length (centerline) for reported crack length rather than MST sum
        total_length_px += path_len
        all_mst_lengths.append(mst_len)
        all_path_lengths.append(path_len)
        all_ordered_coords.append(ordered_coords)
        all_skeleton_masks.append(comp_mask)
        agg_widths.extend(widths)

        component_summaries.append({
            "component_id": comp_id + 1,
            "points": len(points),
            "mst_length_px": float(mst_len),
            "mst_length_mm": float(mst_len * alpha_c),
            "path_length_px": float(path_len),
            "path_length_mm": float(path_len * alpha_c),
            "max_width_mm": float(np.max(widths) * alpha_c) if len(widths) else 0.0,
            "mean_width_mm": float(np.mean([w for w in widths if w > 0]) * alpha_c) if len([w for w in widths if w > 0]) else 0.0,
        })

    total_length_mm = total_length_px * alpha_c
    width_values = np.array([w for w in agg_widths if w > 0], dtype=np.float32)

    return {
        "binary_mask": binary_mask,
        "skeleton": skeleton,
        "dist_map": dist_map,
        "alpha_c": alpha_c,
        "total_length_px": float(total_length_px),
        "total_length_mm": float(total_length_mm),
        "component_summaries": component_summaries,
        "widths_mm": (width_values * alpha_c).tolist(),
        "max_width_mm": float(np.max(width_values) * alpha_c) if width_values.size else 0.0,
        "mean_width_mm": float(np.mean(width_values) * alpha_c) if width_values.size else 0.0,
        "component_count": len(component_summaries),
    }
