import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scanner.reconstruct import ScanData


def prune_bounding_box(data, box_limits):
    """
    Remove points outside a 3D bounding box.

    Parameters
    ----------
    data       : ScanData
    box_limits : dict with keys 'x', 'y', 'z', each a (min, max) tuple

    Returns
    -------
    ScanData with only points inside the box
    """
    p = data.pts3
    mask = (
        (p[0] >= box_limits['x'][0]) & (p[0] <= box_limits['x'][1]) &
        (p[1] >= box_limits['y'][0]) & (p[1] <= box_limits['y'][1]) &
        (p[2] >= box_limits['z'][0]) & (p[2] <= box_limits['z'][1])
    )
    print(f"  Bounding box: {mask.sum():,} / {data.N:,} points kept")
    return data.filter(mask)


def prune_outliers_knn(data, k=6, max_dist=5.0):
    """
    Remove isolated outlier points using k-nearest-neighbor distance.
    Points whose mean distance to their k neighbors exceeds max_dist are removed.

    Parameters
    ----------
    data     : ScanData
    k        : int   - number of neighbors to check
    max_dist : float - maximum allowed mean neighbor distance in mm

    Returns
    -------
    ScanData with outliers removed
    """
    tree = cKDTree(data.pts3.T)
    dists, _ = tree.query(data.pts3.T, k=k+1)  # k+1 because first result is self
    mean_nn = dists[:, 1:].mean(axis=1)
    mask = mean_nn < max_dist
    print(f"  KNN outlier removal (k={k}, max_dist={max_dist}mm): {mask.sum():,} / {data.N:,} points kept")
    return data.filter(mask)


def build_mesh(data, trithresh=10.0):
    """
    Build a triangulated mesh from a ScanData using 2D Delaunay triangulation
    on the left image coordinates (pts2L), then prune long edges in 3D.

    Parameters
    ----------
    data      : ScanData - points to mesh
    trithresh : float    - max allowed 3D edge length in mm

    Returns
    -------
    pts3     : (3, N) - vertex positions
    colors   : (3, N) - vertex colors
    tri      : (M, 3) - triangle indices into pts3
    """
    # Delaunay triangulation in 2D image space
    tri = Delaunay(data.pts2L.T).simplices

    # compute max 3D edge length for each triangle
    v0 = data.pts3[:, tri[:, 0]]
    v1 = data.pts3[:, tri[:, 1]]
    v2 = data.pts3[:, tri[:, 2]]
    e01 = np.linalg.norm(v1 - v0, axis=0)
    e12 = np.linalg.norm(v2 - v1, axis=0)
    e20 = np.linalg.norm(v0 - v2, axis=0)
    max_edge = np.maximum(e01, np.maximum(e12, e20))

    # remove triangles with edges longer than threshold
    tri_pruned = tri[max_edge <= trithresh]
    print(f"  Triangle pruning (thresh={trithresh}mm): {tri_pruned.shape[0]:,} / {tri.shape[0]:,} triangles kept")

    # remove vertices no longer referenced by any triangle
    used = np.unique(tri_pruned)
    remap = np.full(data.N, -1, dtype=int)
    remap[used] = np.arange(len(used))
    pts3_final   = data.pts3[:, used]
    colors_final = data.colors[:, used]
    tri_final    = remap[tri_pruned]

    print(f"  Final mesh: {pts3_final.shape[1]:,} vertices, {tri_final.shape[0]:,} triangles")
    return pts3_final, colors_final, tri_final


def smooth_mesh(pts3, tri, iterations=3):
    """
    Laplacian mesh smoothing — replace each vertex with the average
    position of its neighbors, repeated for the given number of iterations.

    Parameters
    ----------
    pts3       : (3, N) - vertex positions
    tri        : (M, 3) - triangle indices
    iterations : int    - number of smoothing passes

    Returns
    -------
    pts3_smooth : (3, N) - smoothed vertex positions
    """
    N = pts3.shape[1]
    pts = pts3.copy()

    for it in range(iterations):
        new_pts = np.zeros_like(pts)
        counts  = np.zeros(N, dtype=float)

        # accumulate neighbor positions for each vertex
        for i in range(3):
            j = (i + 1) % 3
            src = tri[:, i]
            dst = tri[:, j]
            np.add.at(new_pts, (slice(None), dst), pts[:, src])
            np.add.at(counts, dst, 1)
            np.add.at(new_pts, (slice(None), src), pts[:, dst])
            np.add.at(counts, src, 1)

        # replace position with neighbor average where we have neighbors
        has_neighbors = counts > 0
        pts[:, has_neighbors] = new_pts[:, has_neighbors] / counts[has_neighbors]

    print(f"  Smoothing: {iterations} iterations applied")
    return pts