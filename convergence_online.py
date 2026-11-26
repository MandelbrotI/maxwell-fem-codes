from dolfin import *
import math

set_log_level(30)

T = 1.75
hspace = 35 # hspace = 10, 15, 20, 25, 30, 35
N = 28 * hspace
tau = T / N
quadrature_degree = 6

mesh = BoxMesh(Point(-1.0, -1.0, -1.0), Point(1.0, 1.0, 1.0), hspace, hspace, hspace)
V = FunctionSpace(mesh, "N1curl", 1)
W = VectorFunctionSpace(mesh, "DG", 0)
dxm = Measure("dx", domain=mesh, metadata={"quadrature_degree": quadrature_degree})
dsm = Measure("ds", domain=mesh, metadata={"quadrature_degree": quadrature_degree})
h = mesh.hmax()

x = SpatialCoordinate(mesh)
lambda_ = (23.0 - 5.0 * math.sqrt(2.0)) / 20.0
g = (1.0 + x[0])**2 * (1.0 + (lambda_ - 1.0) * (x[0] - 1.0))
phi = (1.0 - x[1]**2)**2 * (1.0 - x[2]**2)**2
psi = g * phi * as_vector((0.0, 1.0, math.sqrt(2.0) - 1.0))

t = Constant(0.0)
a_exact = 1.0 / (1.0 + t)**2
a_exact_derivative = -2.0 / (1.0 + t)**3
epsilon_exact = 1.0 - 0.25 * sin(t)
epsilon_exact_derivative = -0.25 * cos(t)
E_exact = a_exact * psi
H_exact = a_exact * curl(psi)
f_exact = ((epsilon_exact_derivative * a_exact
            + epsilon_exact * a_exact_derivative + a_exact) * psi
           - a_exact * curl(curl(psi))
           + H_exact / (1.0 + inner(H_exact, H_exact)))

epsilon = Constant(1.0)
epsilon_derivative = Constant(-0.25)
mu = Constant(1.0)
mu_derivative = Constant(1.0)

nu = FacetNormal(mesh)
A = as_matrix(((2.0, 0.3, 0.2),
               (0.3, 1.4, 0.25),
               (0.2, 0.25, 0.9)))


def boundary_term(E, w):
    return tau * inner(dot(A, cross(nu, E)), cross(nu, w)) * dsm


w_V = TestFunction(V)
u_V = TrialFunction(V)
A_V = assemble((inner(u_V, w_V) + inner(curl(u_V), curl(w_V))) * dxm + inner(cross(nu, u_V), cross(nu, w_V)) * dsm)

proj_E = KrylovSolver("cg", "hypre_amg")
proj_E.parameters["relative_tolerance"] = 1e-10
proj_E.parameters["absolute_tolerance"] = 1e-12
proj_E.parameters["maximum_iterations"] = 2000
proj_E.set_operator(A_V)

v = TestFunction(W)
u = TrialFunction(W)
mass_W = assemble(inner(u, v) * dxm)

solver_W = KrylovSolver("cg", "hypre_amg")
solver_W.parameters["relative_tolerance"] = 1e-10
solver_W.parameters["absolute_tolerance"] = 1e-12
solver_W.parameters["maximum_iterations"] = 2000
solver_W.set_operator(mass_W)

E_n = Function(V)
H_n = Function(W)
f_h = Function(W)
E_b = assemble((inner(E_exact, w_V) + inner(curl(E_exact), curl(w_V))) * dxm + inner(cross(nu, E_exact), cross(nu, w_V)) * dsm)
proj_E.solve(E_n.vector(), E_b)
H_b = assemble(inner(H_exact, v) * dxm)
solver_W.solve(H_n.vector(), H_b)

E = Function(V)
w = TestFunction(V)
E_trial = TrialFunction(V)
H_next = (mu * H_n - tau * curl(E)) / (mu + tau * mu_derivative)
F = (
    (epsilon + tau * epsilon_derivative) * inner(E, w) * dxm
    + boundary_term(E, w)
    - epsilon * inner(E_n, w) * dxm
    - tau * inner(f_h, w) * dxm
    - tau * inner(H_next, curl(w)) * dxm
    + tau * inner(E + H_next / (1.0 + inner(H_next, H_next)), w) * dxm
)
J = derivative(F, E, E_trial)
problem = NonlinearVariationalProblem(F, E, J=J)
solver = NonlinearVariationalSolver(problem)
solver.parameters["nonlinear_solver"] = "newton"
newton = solver.parameters["newton_solver"]
newton["relative_tolerance"] = 1e-8
newton["absolute_tolerance"] = 1e-10
newton["maximum_iterations"] = 25
newton["linear_solver"] = "gmres"
newton["preconditioner"] = "hypre_amg"
newton["error_on_nonconvergence"] = True
newton["report"] = False

curl_matrix = assemble(inner(curl(E_trial), v) * dxm)
H_b = H_n.vector().copy()
curl_b = H_n.vector().copy()


def error(E, H):
    error_E = assemble(inner(E - E_exact, E - E_exact) * dxm)
    error_H = assemble(inner(H - H_exact, H - H_exact) * dxm)
    return math.sqrt(max(float(error_E + error_H), 0.0))


e_max = error(E_n, H_n)
e_time = 0.0

print("n t error", flush=True)
print(0, 0.0, e_max, flush=True)

for n in range(1, N + 1):
    t_n = n * tau
    t.assign(t_n)
    epsilon.assign(1.0 - 0.25 * math.sin(t_n))
    epsilon_derivative.assign(-0.25 * math.cos(t_n))
    mu.assign(1.0 + t_n)

    f_b = assemble(inner(f_exact, v) * dxm)
    solver_W.solve(f_h.vector(), f_b)

    E.assign(E_n)
    solver.solve()

    mass_W.mult(H_n.vector(), H_b)
    H_b *= float(mu)
    curl_matrix.mult(E.vector(), curl_b)
    H_b.axpy(-tau, curl_b)
    H_b *= 1.0 / (float(mu) + tau * float(mu_derivative))
    solver_W.solve(H_n.vector(), H_b)
    E_n.assign(E)

    e = error(E_n, H_n)
    e_max = max(e_max, e)
    e_time += tau * e**2
    print(n, t_n, e, flush=True)

e_time = math.sqrt(e_time)
print("N =", N)
print("tau =", tau)
print("h =", h)
print("DoFs =", V.dim() + W.dim())
print("e_max =", e_max)
print("e_time =", e_time)
