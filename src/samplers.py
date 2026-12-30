import time
import numpy as np


def compute_autocorrelation(x: np.ndarray, max_lag: int = 50) -> np.ndarray:
  """Calcula la función de autocorrelación (ACF) normalizada hasta max_lag."""
  n = len(x)
  max_lag = min(max_lag, n - 2)
  x_c = x - np.mean(x)
  var = float(np.dot(x_c, x_c))
  if var < 1e-12:
    return np.zeros(max_lag + 1, dtype=float)

  acf = np.ones(max_lag + 1, dtype=float)
  for k in range(1, max_lag + 1):
    acf[k] = float(np.dot(x_c[:-k], x_c[k:]) / var)
  return acf


def compute_ess(samples: np.ndarray, max_lag: int = 100) -> np.ndarray:
  """Estima el tamaño efectivo de muestra (ESS) por dimensión."""
  n, d = samples.shape
  ess = np.zeros(d, dtype=float)
  for j in range(d):
    acf = compute_autocorrelation(samples[:, j], max_lag=max_lag)
    # Truncamiento al primer valor no positivo para evitar ruido en la cola
    tau = 1.0
    for k in range(1, len(acf)):
      if acf[k] <= 0.0:
        break
      tau += 2.0 * acf[k]
    ess[j] = float(n / max(tau, 1.0))
  return ess


def run_rwmh(
    log_prob_fn,
    q0: np.ndarray,
    n_samples: int = 1500,
    burn_in: int = 300,
    proposal_std: float = 0.45,
    seed: int = 42,
) -> dict:
  """Random-Walk Metropolis-Hastings (RWMH) con propuesta gaussiana isotrópica."""
  t0 = time.perf_counter()
  rng = np.random.default_rng(seed)
  total = n_samples + burn_in
  dim = len(q0)

  chain = np.zeros((total, dim), dtype=float)
  q = q0.copy().astype(float)
  log_p = float(log_prob_fn(q))
  accepted = 0

  for i in range(total):
    q_prop = q + rng.normal(0.0, proposal_std, size=dim)
    log_p_prop = float(log_prob_fn(q_prop))
    log_alpha = log_p_prop - log_p

    if np.log(rng.uniform(0.0, 1.0)) < log_alpha:
      q = q_prop
      log_p = log_p_prop
      if i >= burn_in:
        accepted += 1
    chain[i] = q

  post = chain[burn_in:]
  elapsed_ms = (time.perf_counter() - t0) * 1000.0
  return {
      "samples": post,
      "accept_rate": float(accepted / max(n_samples, 1)),
      "ess": compute_ess(post),
      "runtime_ms": float(elapsed_ms),
  }


def leapfrog(
    q: np.ndarray,
    p: np.ndarray,
    grad_log_prob_fn,
    step_size: float,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
  """Integrador simpléctico Leapfrog para dinámica Hamiltoniana."""
  q_cur = q.copy().astype(float)
  p_cur = p.copy().astype(float)

  # Medio paso inicial en momento
  p_cur += 0.5 * step_size * grad_log_prob_fn(q_cur)
  for step in range(n_steps):
    q_cur += step_size * p_cur
    if step != n_steps - 1:
      p_cur += step_size * grad_log_prob_fn(q_cur)
  # Medio paso final en momento y negación para reversibilidad
  p_cur += 0.5 * step_size * grad_log_prob_fn(q_cur)
  p_cur = -p_cur
  return q_cur, p_cur


def run_hmc(
    log_prob_fn,
    grad_log_prob_fn,
    q0: np.ndarray,
    n_samples: int = 1500,
    burn_in: int = 300,
    step_size: float = 0.18,
    n_leapfrog: int = 12,
    seed: int = 42,
) -> dict:
  """Hamiltonian Monte Carlo (HMC) con paso de aceptación Metropolis."""
  t0 = time.perf_counter()
  rng = np.random.default_rng(seed)
  total = n_samples + burn_in
  dim = len(q0)

  chain = np.zeros((total, dim), dtype=float)
  q = q0.copy().astype(float)
  log_p = float(log_prob_fn(q))
  accepted = 0

  for i in range(total):
    p0 = rng.normal(0.0, 1.0, size=dim)
    current_H = -log_p + 0.5 * float(np.dot(p0, p0))

    q_prop, p_prop = leapfrog(q, p0, grad_log_prob_fn, step_size, n_leapfrog)
    log_p_prop = float(log_prob_fn(q_prop))
    if np.isfinite(log_p_prop):
      proposed_H = -log_p_prop + 0.5 * float(np.dot(p_prop, p_prop))
      log_alpha = current_H - proposed_H
      if np.log(rng.uniform(0.0, 1.0)) < log_alpha:
        q = q_prop
        log_p = log_p_prop
        if i >= burn_in:
          accepted += 1
    chain[i] = q

  post = chain[burn_in:]
  elapsed_ms = (time.perf_counter() - t0) * 1000.0
  return {
      "samples": post,
      "accept_rate": float(accepted / max(n_samples, 1)),
      "ess": compute_ess(post),
      "runtime_ms": float(elapsed_ms),
  }
