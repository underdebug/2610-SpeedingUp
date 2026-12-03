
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
