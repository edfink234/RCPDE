import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt

# Standalone comparison of four initial guesses for the 2D NLS vortex solve.
# Based on Plot3() and Plot4() from NLS_newton2D_complex.py.

sech = lambda x: 1.0 / np.cosh(x)

# ---------------------------------------------------------------------
# NLS residual with modulus-squared Dirichlet boundary conditions
# ---------------------------------------------------------------------
def nls2d_msd(psi, params):
    npts_x, npts_y = params["nls"]["npts"]
    dx, dy = params["nls"]["dx"], params["nls"]["dy"]
    V = np.array(params["nls"]["V"]).reshape(npts_x, npts_y)
    mu = params["nls"]["mu"]
    npts = npts_x * npts_y

    resid = np.zeros(2 * npts)

    X = psi[:npts].reshape(npts_x, npts_y)
    Y = psi[npts:].reshape(npts_x, npts_y)

    dens = X**2 + Y**2
    comm = dens + V - mu

    d2Xdx2 = np.diff(X, 2, axis=0) / dx**2
    d2Xdy2 = np.diff(X, 2, axis=1) / dy**2
    d2Ydx2 = np.diff(Y, 2, axis=0) / dx**2
    d2Ydy2 = np.diff(Y, 2, axis=1) / dy**2

    d2X = d2Xdx2[:, 1:-1] + d2Xdy2[1:-1, :]
    d2Y = d2Ydx2[:, 1:-1] + d2Ydy2[1:-1, :]

    term_l = (d2X[:, 0] * X[1:-1, 1] + d2Y[:, 0] * Y[1:-1, 1]) / dens[1:-1, 1]
    term_r = (d2X[:, -1] * X[1:-1, -2] + d2Y[:, -1] * Y[1:-1, -2]) / dens[1:-1, -2]
    term_t = (d2X[0] * X[1, 1:-1] + d2Y[0] * Y[1, 1:-1]) / dens[1, 1:-1]
    term_b = (d2X[-1] * X[-2, 1:-1] + d2Y[-1] * Y[-2, 1:-1]) / dens[-2, 1:-1]

    Omega_l = term_l - 2 * (dens[1:-1, 1] - dens[1:-1, 0] + V[1:-1, 1] - V[1:-1, 0])
    Omega_r = term_r - 2 * (dens[1:-1, -2] - dens[1:-1, -1] + V[1:-1, -2] - V[1:-1, -1])
    Omega_t = term_t - 2 * (dens[1, 1:-1] - dens[0, 1:-1] + V[1, 1:-1] - V[0, 1:-1])
    Omega_b = term_b - 2 * (dens[-2, 1:-1] - dens[-1, 1:-1] + V[-2, 1:-1] - V[-1, 1:-1])

    Xdd_l = Omega_l * X[1:-1, 0]
    Xdd_r = Omega_r * X[1:-1, -1]
    Xdd_t = Omega_t * X[0, 1:-1]
    Xdd_b = Omega_b * X[-1, 1:-1]

    Ydd_l = Omega_l * Y[1:-1, 0]
    Ydd_r = Omega_r * Y[1:-1, -1]
    Ydd_t = Omega_t * Y[0, 1:-1]
    Ydd_b = Omega_b * Y[-1, 1:-1]

    d2X = np.pad(d2X, pad_width=1, mode="constant", constant_values=0)
    d2Y = np.pad(d2Y, pad_width=1, mode="constant", constant_values=0)

    d2X[0, 1:-1] = Xdd_t
    d2X[-1, 1:-1] = Xdd_b
    d2X[1:-1, 0] = Xdd_l
    d2X[1:-1, -1] = Xdd_r

    d2Y[0, 1:-1] = Ydd_t
    d2Y[-1, 1:-1] = Ydd_b
    d2Y[1:-1, 0] = Ydd_l
    d2Y[1:-1, -1] = Ydd_r

    # Corners: same convention as the original script.
    term_tl = (d2X[1, 1] * X[1, 1] + d2Y[1, 1] * Y[1, 1]) / dens[1, 1]
    term_tr = (d2X[1, -2] * X[1, -2] + d2Y[1, -2] * Y[1, -2]) / dens[1, -2]
    term_bl = (d2X[-2, 1] * X[-2, 1] + d2Y[-2, 1] * Y[-2, 1]) / dens[-2, 1]
    term_br = (d2X[-2, -2] * X[-2, -2] + d2Y[-2, -2] * Y[-2, -2]) / dens[-2, -2]

    Omega_tl = term_tl - 2 * (dens[1, 1] - dens[0, 0] + V[1, 1] - V[0, 0])
    Omega_tr = term_tr - 2 * (dens[1, -2] - dens[0, -1] + V[1, -2] - V[0, -1])
    Omega_bl = term_bl - 2 * (dens[-2, 1] - dens[-1, 0] + V[-2, 1] - V[-1, 0])
    Omega_br = term_br - 2 * (dens[-2, -2] - dens[-1, -1] + V[-2, -2] - V[-1, -1])

    d2X[0, 0] = Omega_tl * X[0, 0]
    d2X[-1, 0] = Omega_tr * X[-1, 0]
    d2X[0, -1] = Omega_bl * X[0, -1]
    d2X[-1, -1] = Omega_br * X[-1, -1]

    d2Y[0, 0] = Omega_tl * Y[0, 0]
    d2Y[-1, 0] = Omega_tr * Y[-1, 0]
    d2Y[0, -1] = Omega_bl * Y[0, -1]
    d2Y[-1, -1] = Omega_br * Y[-1, -1]

    resid[:npts] = (-0.5 * d2X + comm * X).ravel()
    resid[npts:] = (-0.5 * d2Y + comm * Y).ravel()
    return resid


# ---------------------------------------------------------------------
# Problem setup -- same defaults as the original script
# ---------------------------------------------------------------------
NPTS = 101
XMIN, XMAX = -10.0, 10.0
YMIN, YMAX = -10.0, 10.0
MU = 1.0
TOL = 1e-9
X0 = Y0 = 0.0

x = np.linspace(XMIN, XMAX, NPTS)
y = np.linspace(YMIN, YMAX, NPTS)
x_grid, y_grid = np.meshgrid(x, y, indexing="ij")

params = {
    "nls": {
        "npts": (NPTS, NPTS),
        "dx": (XMAX - XMIN) / (NPTS - 1),
        "dy": (YMAX - YMIN) / (NPTS - 1),
        "V": np.zeros((NPTS, NPTS)),
        "mu": MU,
    }
}

A = np.sqrt(MU)
dist = np.sqrt((x_grid - X0)**2 + (y_grid - Y0)**2)
phase = np.exp(1j * np.arctan2(y_grid - Y0, x_grid - X0))

Ix = sp.eye(NPTS)
Iy = sp.eye(NPTS)
Dx = sp.diags(
    [np.ones(NPTS - 1), -2 * np.ones(NPTS), np.ones(NPTS - 1)],
    [-1, 0, 1],
    shape=(NPTS, NPTS),
) / params["nls"]["dx"]**2
Dy = sp.diags(
    [np.ones(NPTS - 1), -2 * np.ones(NPTS), np.ones(NPTS - 1)],
    [-1, 0, 1],
    shape=(NPTS, NPTS),
) / params["nls"]["dy"]**2
Laplacian = -0.5 * (sp.kron(Iy, Dx) + sp.kron(Dy, Ix))
V_flat = params["nls"]["V"].ravel()


# ---------------------------------------------------------------------
# Four requested seeds
# ---------------------------------------------------------------------
def seed_ones():
    # "np.ones" amplitude, retaining the S=1 vortex phase so the MSD residual
    # does not encounter a zero-density singularity at the origin.
    return A * np.ones_like(dist) * phase


def seed_physics():
    return A * np.tanh(A * dist) * phase


def seed_random_sr():
    return A * (np.tanh(dist) * np.sqrt(sech(np.sqrt(sech(dist))))) * phase


def seed_annealing_dag_sr():
    radial = (
        np.tanh(dist + 0.5873816864594291 * (-dist))
        * (
            sech(0.4379193892677552 * (dist + dist))
            + 0.997920372752508
        )
    )
    return A * radial * phase


SEEDS = [
    ("Ones", seed_ones),
    ("Physics guess", seed_physics),
    ("Random-search SR", seed_random_sr),
    ("Annealing + DAG SR", seed_annealing_dag_sr),
]


# ---------------------------------------------------------------------
# Newton solve. Stores initial, iteration 1, final, plus error history.
# Error convention matches Plot4(): ||F(U_k)||_2 before each Newton update.
# ---------------------------------------------------------------------
def run_newton(name, seed_fn):
    u0 = seed_fn()
    U = np.hstack([u0.real.ravel(), u0.imag.ravel()])

    errors = []
    densities = [
        (np.abs(U[:NPTS*NPTS] + 1j * U[NPTS*NPTS:])**2).reshape(NPTS, NPTS)
    ]

    it = 0
    while True:
        F = nls2d_msd(U, params)
        err = np.linalg.norm(F)
        errors.append(err)
        print(f"{name}: iteration {it}, error = {err:.3e}")

        if err <= TOL:
            break

        Ur = U[:NPTS*NPTS].reshape(NPTS, NPTS)
        Ui = U[NPTS*NPTS:].reshape(NPTS, NPTS)

        J11 = Laplacian + sp.diags(
            3 * Ur.ravel()**2 + Ui.ravel()**2 + V_flat - MU
        )
        J22 = Laplacian + sp.diags(
            3 * Ui.ravel()**2 + Ur.ravel()**2 + V_flat - MU
        )
        J12 = sp.diags(2 * Ur.ravel() * Ui.ravel())
        J21 = sp.diags(2 * Ur.ravel() * Ui.ravel())
        J = sp.bmat([[J11, J12], [J21, J22]], format="csc")

        # Use the same Newton linear solve as the original script.
        # Compatibility with both old/new SciPy CG keyword names.
        try:
            DU, info = spla.cg(J, -F, rtol=1e-10, atol=0.0)
        except TypeError:
            DU, info = spla.cg(J, -F, tol=1e-10)

        if info != 0:
            raise RuntimeError(f"CG failed for {name} at iteration {it}: info={info}")

        U = U + DU
        it += 1

        densities.append(
            (np.abs(U[:NPTS*NPTS] + 1j * U[NPTS*NPTS:])**2).reshape(NPTS, NPTS)
        )

    return {
        "name": name,
        "errors": np.asarray(errors),
        "densities": densities,
        "iterations": it,   # number of Newton updates needed to satisfy tol
    }


# ---------------------------------------------------------------------
# Plot one Plot3-style 1x3 evolution figure per seed
# ---------------------------------------------------------------------
def plot_evolution(result):
    densities = result["densities"]
    final_idx = len(densities) - 1

    # If convergence happened in one step, avoid duplicating an invalid index.
    indices = [0, min(1, final_idx), final_idx]

    fig = plt.figure(figsize=(15.5, 5))
    default_colors = plt.cm.tab10.colors

    for j, idx in enumerate(indices):
        ax = fig.add_subplot(1, 3, j + 1, projection="3d")

        face_color = np.empty(
            (x_grid.shape[0], x_grid.shape[1], 3), dtype=float
        )
        face_color[:] = default_colors[j]

        ax.plot_surface(
            x_grid,
            y_grid,
            densities[idx],
            facecolors=face_color,
            linewidth=0,
            edgecolor="none",
        )
        ax.set_title(f"Iteration {idx}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel(r"$|u|^2$")

    fig.suptitle(result["name"])
    fig.tight_layout()
    filename = result["name"].lower().replace(" ", "_").replace("+", "plus")
    fig.savefig(f"{filename}_solution_evolution.pdf", bbox_inches="tight")
    fig.savefig(f"{filename}_solution_evolution.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------
# Plot4-style comparison of all four convergence histories
# ---------------------------------------------------------------------
def plot_convergence(results):
    fig, ax = plt.subplots(figsize=(8, 5.5))

    max_len = 0
    for result in results:
        errors = result["errors"]
        ax.plot(
            np.arange(len(errors)),
            errors,
            "-o",
            label=f'{result["name"]} ({result["iterations"]} iterations)',
        )
        max_len = max(max_len, len(errors))

    ax.axhline(TOL, linestyle="--", linewidth=1, label=r"$10^{-9}$ tolerance")
    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"Residual norm $\|F\|_2$")
    ax.set_title(r"Newton convergence for four initial guesses")
    ax.set_yscale("log")
    ax.set_xticks(np.arange(max_len))
    ax.legend()
    fig.tight_layout()
    fig.savefig("four_seed_convergence_comparison.pdf", bbox_inches="tight")
    fig.savefig("four_seed_convergence_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    results = []

    for name, seed_fn in SEEDS:
        result = run_newton(name, seed_fn)
        results.append(result)
        plot_evolution(result)

    plot_convergence(results)

    print("\nSummary")
    print("-" * 65)
    for result in results:
        print(
            f'{result["name"]:24s}  '
            f'iterations = {result["iterations"]:2d}, '
            f'final error = {result["errors"][-1]:.3e}'
        )

    print("\nWrote:")
    for name, _ in SEEDS:
        filename = name.lower().replace(" ", "_").replace("+", "plus")
        print(f"  {filename}_solution_evolution.pdf")
    print("  four_seed_convergence_comparison.pdf")
