def parse(name):
    if name == 'points':
        return points(Agg='Agg')
    
    if name == 'controls':
        return controls(Agg='QtAgg')

    if name == 'spline.parameters_u':
        return parameters_u(Agg='QtAgg')

    if name == 'spline.parameters_v':
        return parameters_v(Agg='QtAgg')


def parameters_u(Agg='Agg'):
    """Plot the active spline U parameters by sample index."""
    from pathlib import Path

    name = 'spline.parameters_u'
    size = mem('spline.u_samples')
    values = mem(name)
    if size is None or values is None or not 0 < size <= len(values):
        raise ValueError(f'Stop after {name} has been populated.')

    import matplotlib

    matplotlib.use(Agg)
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(num='NURBS U parameters', clear=True)
    ax.plot(range(size), values[:size], marker='.', markersize=4)
    ax.set_xlabel('Sample index')
    ax.set_ylabel('U parameter')
    ax.grid(True)

    figure_dir = Path(__file__).resolve().parent / 'mem' / 'figure'
    figure_dir.mkdir(parents=True, exist_ok=True)
    image_path = figure_dir / 'parameters_u.png'
    fig.savefig(image_path, dpi=150, bbox_inches='tight')
    print(f'Saved {image_path}')

    if Agg.lower() != 'agg':
        plt.show()
    return fig


def parameters_v(Agg='Agg'):
    """Plot the active spline V parameters by sample index."""
    from pathlib import Path

    name = 'spline.parameters_v'
    size = mem('spline.v_samples')
    values = mem(name)
    if size is None or values is None or not 0 < size <= len(values):
        raise ValueError(f'Stop after {name} has been populated.')

    import matplotlib

    matplotlib.use(Agg)
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(num='NURBS V parameters', clear=True)
    ax.plot(range(size), values[:size], marker='.', markersize=4)
    ax.set_xlabel('Sample index')
    ax.set_ylabel('V parameter')
    ax.grid(True)

    figure_dir = Path(__file__).resolve().parent / 'mem' / 'figure'
    figure_dir.mkdir(parents=True, exist_ok=True)
    image_path = figure_dir / 'parameters_v.png'
    fig.savefig(image_path, dpi=150, bbox_inches='tight')
    print(f'Saved {image_path}')

    if Agg.lower() != 'agg':
        plt.show()
    return fig


def points(Agg='QtAgg'):
    """Plot the sampled curve from the paused InterpolateCurve frame."""
    from pathlib import Path

    samples = mem('points')
    if samples is None or len(samples) == 0:
        raise ValueError(
            'Could not read points. Stop in InterpolateCurve after EvaluateSpline returns.'
        )

    import matplotlib

    matplotlib.use(Agg)
    from matplotlib import pyplot as plt

    x = [sample['x'] for sample in samples]
    y = [sample['y'] for sample in samples]
    fig, ax = plt.subplots(num='NURBS sampled curve', clear=True)
    ax.plot(x, y, marker='.', markersize=4)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(True)

    figure_dir = Path(f'{PATH}/figure')
    figure_dir.mkdir(parents=True, exist_ok=True)
    image_path = figure_dir / 'points.png'
    fig.savefig(image_path, dpi=150, bbox_inches='tight')
    print(f'Saved {image_path}')

    if Agg.lower() != 'agg':
        plt.show()
    return fig

def controls(Agg='Agg'):
    """Plot controls from InterpolateCurve or SampleSurface."""
    from pathlib import Path

    control_points = mem('controls')
    if control_points is None or len(control_points) == 0:
        raise ValueError(
            'Stop in InterpolateCurve after SolveControlPoints, or in SampleSurface.'
        )

    import matplotlib

    matplotlib.use(Agg)
    from matplotlib import pyplot as plt

    if isinstance(control_points[0], dict):
        fig, ax = plt.subplots(num='NURBS curve controls', clear=True)
        polygon = list(control_points)
        if mem('periodic'):
            polygon.append(polygon[0])
        ax.plot([point['x'] for point in polygon],
                [point['y'] for point in polygon], 'o--')
        for index, point in enumerate(control_points):
            ax.annotate(str(index), (point['x'], point['y']),
                        xytext=(4, 4), textcoords='offset points')
        ax.set_aspect('equal', adjustable='datalim')
        filename = 'curve_controls.png'
    else:
        fig = plt.figure(num='NURBS surface controls', clear=True)
        ax = fig.add_subplot(projection='3d')
        rows = list(control_points)
        if mem('periodic_u'):
            rows.append(rows[0])
        for points_on_line in [*rows, *zip(*rows)]:
            ax.plot(*([point[axis] for point in points_on_line] for axis in 'xyz'),
                    'o--')
        ax.set_zlabel('Z')
        filename = 'surface_controls.png'

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(fig.get_label())
    ax.grid(True)

    figure_dir = Path(__file__).resolve().parent / 'mem' / 'figure'
    figure_dir.mkdir(parents=True, exist_ok=True)
    image_path = figure_dir / filename
    fig.savefig(image_path, dpi=150, bbox_inches='tight')
    print(f'Saved {image_path}')
    if Agg.lower() != 'agg':
        plt.show()
    return fig
