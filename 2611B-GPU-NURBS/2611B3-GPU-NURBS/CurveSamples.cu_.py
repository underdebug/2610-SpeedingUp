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

