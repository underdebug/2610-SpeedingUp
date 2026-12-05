# /home/roots/develop/3rdParty/VTK-9.7.2/Filters/Core

def topo():
    import os
    import subprocess
    from contextlib import ExitStack
    from pathlib import Path

    with ExitStack() as restore_frame:
        num_points = mem("numPoints")
        if num_points is None:
            import gdb

            selected = gdb.selected_frame()
            frame = selected.older()
            while frame is not None and frame.name() != "vtkDelaunay2D::RequestData":
                frame = frame.older()
            if frame is not None:
                restore_frame.callback(selected.select)
                frame.select()
                num_points = mem("numPoints")
        if num_points is None:
            raise RuntimeError("mem could not read numPoints in vtkDelaunay2D::RequestData.")

        num_points = int(num_points)
        num_mesh_points = num_points + 8
        triangles = mem("topo")
        points = mem("this->Points", "double", [num_mesh_points, 3])

    if triangles is None:
        raise RuntimeError("mem could not read topo in vtkDelaunay2D::RequestData.")
    if len(triangles) == 0:
        raise RuntimeError("topo is empty. Continue until triangles have been inserted.")

    if points is None:
        raise RuntimeError("mem could not read the point coordinates.")

    count = len(triangles)
    visible = []
    bounding = []
    for index, triangle in enumerate(triangles):
        point_ids = [int(point_id) for point_id in triangle["PointIds"]]
        if not all(0 <= point_id < num_mesh_points for point_id in point_ids):
            continue
        target = visible if max(point_ids) < num_points else bounding
        target.append((index, point_ids, triangle["Neighbors"]))
    if not visible:
        if not bounding:
            raise RuntimeError(f"No valid point IDs in the {count} topo triangles.")
        visible = bounding

    from matplotlib import pyplot as plt
    from matplotlib.collections import PolyCollection

    plt.switch_backend("Agg")

    figure, axes = plt.subplots(figsize=(14, 12), layout="constrained")
    polygons = [points[point_ids, :2] for _, point_ids, _ in visible]
    axes.add_collection(PolyCollection(
        polygons, facecolors="none", edgecolors="#94a3b8", linewidths=0.7
    ))

    for (index, _, neighbors), vertices in zip(visible, polygons):
        center = vertices.mean(axis=0)
        axes.text(*center, f"T{index}", color="#1e3a8a", ha="center", va="center",
                fontsize=7, fontweight="bold")
        for slot, neighbor in enumerate(neighbors):
            # Each neighbor slot belongs to the edge opposite that vertex.
            midpoint = (vertices[(slot + 1) % 3] + vertices[(slot + 2) % 3]) / 2
            label = 0.82 * midpoint + 0.18 * center
            axes.text(*label, str(neighbor), color="#9a3412", ha="center",
                    va="center", fontsize=6)

    point_ids = sorted({point_id for _, ids, _ in visible for point_id in ids})
    axes.scatter(*points[point_ids, :2].T, s=10, color="#166534", zorder=3)
    for point_id in point_ids:
        axes.annotate(f"P{point_id}", points[point_id, :2], xytext=(3, 3),
                    textcoords="offset points", color="#166534", fontsize=7)

    axes.autoscale_view()
    axes.set(aspect="equal", xlabel="X", ylabel="Y",
            title="Delaunay topology\nP = point ID · T = triangle ID · edge label = neighbor ID (−1 = boundary)")
    if globals().get("__file__") and Path(__file__).name == "vtkDelaunay2D.cxx_.py":
        mem_dir = Path(__file__).resolve().parent
    else:
        mem_dir = Path(os.environ.get("PROJECT_PATH", Path.cwd())).resolve() / "mem"
    pointSize = len(point_ids)
    output = mem_dir / "figure" / f"vtkDelaunay2D({pointSize}).svg"
    output.parent.mkdir(exist_ok=True)
    try:
        figure.savefig(output)
    finally:
        plt.close(figure)
    print(f"Saved {len(visible)} of {count} topo triangles to {output}")
    try:
        subprocess.Popen(["xdg-open", str(output)], stdin=subprocess.DEVNULL)
    except OSError as exc:
        print(f"Could not open the figure with xdg-open: {exc}")
