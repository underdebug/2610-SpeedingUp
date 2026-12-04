
def Nrc():
    knot = mem('knot', '', 20)
    print('knot', knot)

    print(', '.join(f'{name}({mem(name)})' for name in ('m', 'r', 'c', 'j', 'i', 'd')))

def NvT():
    knot = mem('NvT', '', 20)
    print('knot', knot)

    print(', '.join(f'{name}({mem(name)})' for name in ('m', 'r', 'c', 'j', 'i', 'd')))

def data():
    data = mem('data', '', 'kKnotCount')
    print('data', data)

def parse(name):
    if(name == 'Nrc'):
        Nrc()
        return 0
        
    elif name == 'MiddleX':
        degree_u = mem('degree_u')
        degree_v = mem('degree_v')
        MiddleX = mem('MiddleX', '', [degree_u + 1, degree_v + 1])
        print(MiddleX, 'MiddleX')
    
    elif name == 'MiddleY':
        degree_u = mem('degree_u')
        degree_v = mem('degree_v')
        MiddleY = mem('MiddleY', '', [degree_u + 1, degree_v + 1])
        print(MiddleY, 'MiddleY')

    elif name == '__global__GetMatrixN':
        degree_u = mem('degree_u')
        degree_v = mem('degree_v')
        cp_u = mem('cp_u')
        cp_v = mem('cp_v')
        knots_u = mem('knots_u', '', cp_u + degree_u + 1)
        knots_v = mem('knots_v', '', cp_v + degree_v + 1)
        control_points = mem('control_points', '', [cp_u * cp_v, 3])
        weights = mem('weights', '', cp_u * cp_v)
        MatrixN = mem('MatrixN', '', [degree_u + 1, degree_v + 1])
        print('degree_u =', degree_u)
        print('degree_v =', degree_v)
        print('cp_u =', cp_u)
        print('cp_v =', cp_v)
        print('knots_u =', knots_u)
        print('knots_v =', knots_v)
        if control_points is not None:
            formatted_points = [
                f"{{'x': {point['x']:.3f}, 'y': {point['y']:.3f}, 'z': {point['z']:.3f}}}"
                for point in control_points
            ]
            control_points = '[' + ', '.join(formatted_points) + ']'
        print('control_points =', control_points)
        print('weights =', weights)
        print(MatrixN, 'MatrixN')

    elif name == 'XYZW':
        from pathlib import Path

        import numpy as np
        import matplotlib

        shape = (int(mem('degree_u')) + 1, int(mem('degree_v')) + 1)

        MiddleX = mem('MiddleX', '', shape)
        MiddleY = mem('MiddleY', '', shape)
        MiddleZ = mem('MiddleZ', '', shape)
        MiddleW = mem('MiddleW', '', shape)

        coordinates = []
        for array_name, values in (
            ('MiddleX', MiddleX), ('MiddleY', MiddleY),
            ('MiddleZ', MiddleZ), ('MiddleW', MiddleW),
        ):
            print(array_name, '=', shape)
            if values is None:
                raise ValueError(f'Could not read {array_name}. Stop after the arrays are populated and before they are freed.')
            matrix = np.asarray(values).reshape(shape)
            print(matrix)
            if array_name != 'MiddleW':
                coordinates.append(matrix)

        matplotlib.use('QtAgg')
        from matplotlib import pyplot as plt

        x, y, z = coordinates
        fig = plt.figure('Weighted NURBS control points', clear=True)
        ax = fig.add_subplot(projection='3d')
        ax.plot_wireframe(x, y, z, rstride=1, cstride=1)
        ax.scatter(x, y, z)
        ax.set(xlabel='MiddleX', ylabel='MiddleY', zlabel='MiddleZ')

        figure_dir = Path(PATH) / 'figure'
        figure_dir.mkdir(parents=True, exist_ok=True)
        image_path = figure_dir / 'middle_xyz.png'
        fig.savefig(image_path, dpi=150, bbox_inches='tight')
        print(f'Saved {image_path}')
        plt.show()
        return fig
