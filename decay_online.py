from dolfin import *
import math

set_log_level(30)

T = 12.0
hspace = 35
N = 6000
tau = T / N
quadrature_degree = 4

mesh = BoxMesh(Point(-1.0, -1.0, -1.0), Point(1.0, 1.0, 1.0), hspace, hspace, hspace)
V = FunctionSpace(mesh, "N1curl", 1)
W = VectorFunctionSpace(mesh, "DG", 0)
dxm = Measure("dx", domain=mesh, metadata={"quadrature_degree": quadrature_degree})
dsm = Measure("ds", domain=mesh, metadata={"quadrature_degree": quadrature_degree})


class Source(UserExpression):
    def eval(self, value, x):
        r = math.sqrt(x[1]**2 + x[2]**2)
        if 0.0 <= x[0] <= 0.5 and 0.3 <= r <= 0.5:
            value[0] = 0.0
            value[1] = -100.0 * x[2] / r
            value[2] = 100.0 * x[1] / r
        else:
            value[0] = 0.0
            value[1] = 0.0
            value[2] = 0.0

    def value_shape(self):
        return (3,)


v = TestFunction(W)
u = TrialFunction(W)
mass_W = assemble(inner(u, v) * dxm)

solver_W = KrylovSolver("cg", "hypre_amg")
solver_W.parameters["relative_tolerance"] = 1e-10
solver_W.parameters["absolute_tolerance"] = 1e-12
solver_W.parameters["maximum_iterations"] = 2000
solver_W.set_operator(mass_W)

f_h = Function(W)
f_b = assemble(inner(Source(degree=quadrature_degree), v) * dxm)
solver_W.solve(f_h.vector(), f_b)

mass_V = assemble(inner(TrialFunction(V), TestFunction(V)) * dxm)

epsilon = Constant(1.0)
epsilon_derivative = Constant(-0.25)
alpha = Constant(1.0)
chi = Constant(1.0)


def q(x):
    a = sqrt(x[0]**4 + x[1]**4 + x[2]**4)
    return as_vector((
        conditional(a > 0, x[0]**3 / a, 0.0),
        conditional(a > 0, x[1]**3 / a, 0.0),
        conditional(a > 0, x[2]**3 / a, 0.0)
    ))


E_n = Function(V)
H_n = Function(W)
nu = FacetNormal(mesh)
A = as_matrix(((2.0, 0.3, 0.2),
               (0.3, 1.4, 0.25),
               (0.2, 0.25, 0.9)))


def boundary_term(E, w):
    return tau * inner(dot(A, cross(nu, E)) + q(cross(nu, E)), cross(nu, w)) * dsm


E = Function(V)
w = TestFunction(V)
E_trial = TrialFunction(V)
H_next = H_n - tau * curl(E)

F = (
    (epsilon + tau * epsilon_derivative) * inner(E, w) * dxm
    + boundary_term(E, w)
    - epsilon * inner(E_n, w) * dxm
    - tau * alpha * inner(f_h, w) * dxm
    - tau * inner(H_next, curl(w)) * dxm
    + tau * inner(q(E) + chi * H_next / (1.0 + inner(H_next, H_next)), w) * dxm
)

J = derivative(F, E, E_trial)
problem = NonlinearVariationalProblem(F, E, J=J)
solver = NonlinearVariationalSolver(problem)
solver.parameters["nonlinear_solver"] = "newton"
newton = solver.parameters["newton_solver"]
newton["relative_tolerance"] = 1e-8
newton["absolute_tolerance"] = 1e-10
newton["maximum_iterations"] = 40
newton["linear_solver"] = "gmres"
newton["preconditioner"] = "hypre_amg"
newton["error_on_nonconvergence"] = True
newton["report"] = False

curl_matrix = assemble(inner(curl(E_trial), v) * dxm)
H_b = H_n.vector().copy()
curl_b = H_n.vector().copy()


def energy(E, H):
    E_mass = E.vector().copy()
    H_mass = H.vector().copy()
    mass_V.mult(E.vector(), E_mass)
    mass_W.mult(H.vector(), H_mass)
    return 0.5 * (float(epsilon) * E.vector().inner(E_mass) + H.vector().inner(H_mass))


print("h =", mesh.hmax())
print("N =", N)
print("tau =", tau)
print("DoFs =", V.dim() + W.dim())
print("n t energy")

for n in range(1, N + 1):
    t = n * tau
    epsilon.assign(1.0 - 0.25 * math.sin(t))
    epsilon_derivative.assign(-0.25 * math.cos(t))
    alpha.assign(max(1.0 - t / 0.1, 0.0))
    chi.assign(max(1.0 - 5.0 * t, 0.0))

    E.assign(E_n)
    solver.solve()

    mass_W.mult(H_n.vector(), H_b)
    curl_matrix.mult(E.vector(), curl_b)
    H_b.axpy(-tau, curl_b)
    solver_W.solve(H_n.vector(), H_b)
    E_n.assign(E)

    print(n, t, energy(E_n, H_n), flush=True)
