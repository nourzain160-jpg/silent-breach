import numpy as np
from scipy.linalg import expm

# Physical parameters (initial values)
m = 1.0       # mass (kg)
c = 0.5       # damping coefficient (N.s/m)
k = 2.0       # spring stiffness (N/m)

# Sampling time
Ts = 0.01  # seconds

# Continuous-time state-space matrices
A = np.array([
    [0, 1],
    [-k/m, -c/m]
], dtype=float)

B = np.array([
    [0],
    [1/m]
], dtype=float)

E = B.copy()

C = np.array([[1, 0]], dtype=float)

# Exact discretization using Zero-Order Hold
M = np.block([
    [A, B, E],
    [np.zeros((2, 4))]
])

Md = expm(M * Ts)

Ad = Md[:2, :2]
Bd = Md[:2, 2:3]
Ed = Md[:2, 3:4]

# Observability matrix
O = np.vstack((C, C @ A))

print("A_d:\n", Ad)
print("B_d:\n", Bd)
print("E_d:\n", Ed)
print("Observability matrix:\n", O)
print("Observability rank:", np.linalg.matrix_rank(O))