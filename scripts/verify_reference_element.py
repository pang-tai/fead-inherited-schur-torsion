"""Independently verify Appendix A.5 using exact rational arithmetic."""
from itertools import combinations
import json
import sympy as s
x,y=s.symbols('x y')
l=[1-x-y,x,y]
coarse=[a*(2*a-1) for a in l]+[4*l[i]*l[j] for i,j in [(0,1),(1,2),(2,0)]]
hi=[27*l[i]*l[j]*(l[i]-l[j]) for i,j in [(0,1),(1,2),(2,0)]]+[27*s.prod(l)]
basis=coarse[1:]+hi
def tri(p):
    return sum(c*s.factorial(i)*s.factorial(j)/s.factorial(i+j+2) for (i,j),c in s.Poly(p,x,y).terms())
K=s.Matrix([[tri(sum(s.diff(a,z)*s.diff(b,z) for z in (x,y))) for b in basis] for a in basis])
def schur(I):
    J=[i for i in range(9) if i not in I]
    D=K.extract(I,I);C=K.extract(J,I)
    return D,D-C.T*K.extract(J,J).inv()*C
def psd(A):
    minors=[A.extract(I,I).det() for k in range(1,A.rows+1) for I in combinations(range(A.rows),k)]
    assert all(q>=0 for q in minors)
    return len(minors)
I=(5,6,7,8);D,S=schur(I);P=s.Rational(5,2)*S-D
assert P==s.Rational(243,20)*s.Matrix([[4,1,1,0],[1,1,1,0],[1,1,4,0],[0,0,0,0]])
assert P*s.Matrix([0,0,0,1])==s.zeros(4,1)
cnt=psd(P);total=0
for k in range(1,5):
    for I0 in combinations(I,k):
        d,b=schur(I0);total+=psd(3*b-d)
d,b=schur((8,));assert d[0,0]/b[0,0]==s.Rational(95,36)
print(json.dumps(dict(interior_bound='5/2',interior_minors=cnt,retained_subsets=15,boundary_bound='3',boundary_minors=total,bubble_ratio='95/36')))
