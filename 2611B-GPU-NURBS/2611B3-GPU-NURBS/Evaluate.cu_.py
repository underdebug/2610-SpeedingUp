
# TODO 2
# -exec source Evaluate.cu_.py Nrc

# -exec break Evaluate.cu:

# def regist(name)
# if name = knots:

def parse(Name):
    if(Name == 'Nrc'):
        Nrc()
        return 0
        
    elif Name == 'MiddleX':
        degree_u = mem('degree_u')
        degree_v = mem('degree_v')
        MiddleX = mem('MiddleX', '', [degree_u + 1, degree_v + 1])
        print(MiddleX, 'MiddleX')
    
    elif Name == 'MiddleY':
        degree_u = mem('degree_u')
        degree_v = mem('degree_v')
        MiddleY = mem('MiddleY', '', [degree_u + 1, degree_v + 1])
        print(MiddleY, 'MiddleY')

    elif Name == '__global__GetMatrixN':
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
