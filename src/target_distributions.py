import numpy as np


def get_target_distribution(name: str) -> dict:
  """Devuelve una distribución objetivo 2D con log-densidad y gradiente exacto."""
  if name == "Banana-Shaped (Rosenbrock)":
    b = 0.40
    s0_sq = 4.0
    s1_sq = 0.36

    def log_prob(q: np.ndarray) -> float:
      x, y = q[0], q[1]
      return float(-0.5 * ((x**2) / s0_sq + ((y - b * x**2) ** 2) / s1_sq))

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
      x, y = q[0], q[1]
      u = x / s0_sq
      v = (y - b * x**2) / s1_sq
      return np.array([-u + 2.0 * b * x * v, -v], dtype=float)

    bounds = (-4.5, 4.5, -1.5, 7.0)
    start = np.array([-2.2, 2.0], dtype=float)

  elif name == "Bimodal Mixture":
    mu1 = np.array([-2.0, -2.0], dtype=float)
    mu2 = np.array([2.0, 2.0], dtype=float)
    var = 0.64

    def log_prob(q: np.ndarray) -> float:
      lw1 = -0.5 * float(np.sum((q - mu1) ** 2)) / var
      lw2 = -0.5 * float(np.sum((q - mu2) ** 2)) / var
      return float(np.logaddexp(lw1, lw2))

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
      lw1 = -0.5 * float(np.sum((q - mu1) ** 2)) / var
      lw2 = -0.5 * float(np.sum((q - mu2) ** 2)) / var
      log_z = float(np.logaddexp(lw1, lw2))
      r1 = np.exp(lw1 - log_z)
      r2 = np.exp(lw2 - log_z)
      g1 = -(q - mu1) / var
      g2 = -(q - mu2) / var
      return r1 * g1 + r2 * g2

    bounds = (-4.5, 4.5, -4.5, 4.5)
    start = np.array([-2.5, -1.5], dtype=float)

  else:  # "Bivariate Correlated Gaussian"
    rho = 0.92
    inv_det = 1.0 / (1.0 - rho**2)
    prec = inv_det * np.array([[1.0, -rho], [-rho, 1.0]], dtype=float)

    def log_prob(q: np.ndarray) -> float:
      return float(-0.5 * (q @ prec @ q))

    def grad_log_prob(q: np.ndarray) -> np.ndarray:
      return -(prec @ q)

    bounds = (-3.6, 3.6, -3.6, 3.6)
    start = np.array([-2.0, 1.5], dtype=float)

  return {
      "name": name,
      "log_prob": log_prob,
      "grad_log_prob": grad_log_prob,
      "bounds": bounds,
      "start": start,
  }


def evaluate_contour_grid(log_prob_fn, bounds: tuple[float, float, float, float], res: int = 90):
  """Evalúa la densidad sobre una malla 2D para graficar curvas de nivel."""
  xmin, xmax, ymin, ymax = bounds
  xs = np.linspace(xmin, xmax, res)
  ys = np.linspace(ymin, ymax, res)
  X, Y = np.meshgrid(xs, ys)
  Z = np.zeros_like(X, dtype=float)
  for i in range(res):
    for j in range(res):
      Z[i, j] = log_prob_fn(np.array([X[i, j], Y[i, j]], dtype=float))
  Z = np.exp(Z - np.max(Z))
  return X, Y, Z
