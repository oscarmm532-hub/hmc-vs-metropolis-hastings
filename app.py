import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from samplers import compute_autocorrelation, run_hmc, run_rwmh
from target_distributions import evaluate_contour_grid, get_target_distribution

st.set_page_config(
    page_title="HMC vs. Metropolis-Hastings MCMC Lab",
    page_icon="⚛️",
    layout="wide",
)

st.title("⚛️ Bayesian MCMC: Hamiltonian Monte Carlo (HMC) vs. Metropolis-Hastings")
st.markdown(
    "From-scratch **Hamiltonian Monte Carlo (HMC)** with a symplectic **Leapfrog** integrator"
    " vs. **Random-Walk Metropolis-Hastings (RWMH)** built with **Python**, **NumPy**,"
    " **Pandas**, **Matplotlib**, and **Streamlit**, comparing acceptance rate, autocorrelation,"
    " and **Effective Sample Size (ESS)**."
)

with st.sidebar:
  st.header("MCMC Sampler Controls")
  target_name = st.selectbox(
      "Target 2D Posterior",
      ["Bivariate Correlated Gaussian", "Banana-Shaped (Rosenbrock)", "Bimodal Mixture"],
      index=0,
  )
  n_samples = st.slider("Post Burn-in Samples", 500, 3000, 1400, 100)
  burn_in = st.slider("Burn-in Steps", 100, 800, 250, 50)
  rwmh_std = st.slider("RWMH Proposal Std (σ)", 0.10, 1.50, 0.45, 0.05)
  hmc_eps = st.slider("HMC Leapfrog Step Size (ε)", 0.04, 0.45, 0.16, 0.02)
  hmc_L = st.slider("HMC Leapfrog Steps (L)", 3, 25, 12, 1)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

target = get_target_distribution(target_name)
rwmh = run_rwmh(
    target["log_prob"],
    target["start"],
    n_samples=n_samples,
    burn_in=burn_in,
    proposal_std=rwmh_std,
    seed=int(seed),
)
hmc = run_hmc(
    target["log_prob"],
    target["grad_log_prob"],
    target["start"],
    n_samples=n_samples,
    burn_in=burn_in,
    step_size=hmc_eps,
    n_leapfrog=hmc_L,
    seed=int(seed) + 7,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("RWMH Accept Rate", f"{rwmh['accept_rate'] * 100:.1f}%")
m2.metric("HMC Accept Rate", f"{hmc['accept_rate'] * 100:.1f}%")
m3.metric("RWMH Mean ESS", f"{np.mean(rwmh['ess']):.0f} / {n_samples}")
m4.metric(
    "HMC Mean ESS",
    f"{np.mean(hmc['ess']):.0f} / {n_samples}",
    delta=f"{np.mean(hmc['ess']) - np.mean(rwmh['ess']):+.0f} vs RWMH",
)

X, Y, Z = evaluate_contour_grid(target["log_prob"], target["bounds"])
xmin, xmax, ymin, ymax = target["bounds"]

col_left, col_right = st.columns(2)
show_n = min(150, len(rwmh["samples"]))

with col_left:
  st.subheader("1. Random-Walk Metropolis-Hastings")
  fig1, ax1 = plt.subplots(figsize=(5.8, 4.4), dpi=120)
  ax1.contour(X, Y, Z, levels=7, cmap="Greys", alpha=0.55)
  ax1.plot(
      rwmh["samples"][:show_n, 0],
      rwmh["samples"][:show_n, 1],
      color="#dc2626",
      alpha=0.35,
      linewidth=0.9,
      label=f"First {show_n} steps",
  )
  ax1.scatter(
      rwmh["samples"][:, 0],
      rwmh["samples"][:, 1],
      s=8,
      alpha=0.35,
      color="#dc2626",
      label="Posterior Samples",
  )
  ax1.set_xlim(xmin, xmax)
  ax1.set_ylim(ymin, ymax)
  ax1.set_xlabel("q₁")
  ax1.set_ylabel("q₂")
  ax1.set_title(f"RWMH (Accept={rwmh['accept_rate']*100:.1f}%, ESS={np.mean(rwmh['ess']):.0f})", fontsize=9.8, fontweight="bold")
  ax1.legend(fontsize=7.6, loc="upper left")
  ax1.grid(True, linestyle="--", alpha=0.3)
  fig1.subplots_adjust(left=0.11, right=0.96, top=0.90, bottom=0.12)
  st.pyplot(fig1)
  plt.close(fig1)

with col_right:
  st.subheader("2. Hamiltonian Monte Carlo (Leapfrog)")
  fig2, ax2 = plt.subplots(figsize=(5.8, 4.4), dpi=120)
  ax2.contour(X, Y, Z, levels=7, cmap="Greys", alpha=0.55)
  ax2.plot(
      hmc["samples"][:show_n, 0],
      hmc["samples"][:show_n, 1],
      color="#2563eb",
      alpha=0.35,
      linewidth=0.9,
      label=f"First {show_n} steps",
  )
  ax2.scatter(
      hmc["samples"][:, 0],
      hmc["samples"][:, 1],
      s=8,
      alpha=0.35,
      color="#2563eb",
      label="Posterior Samples",
  )
  ax2.set_xlim(xmin, xmax)
  ax2.set_ylim(ymin, ymax)
  ax2.set_xlabel("q₁")
  ax2.set_ylabel("q₂")
  ax2.set_title(f"HMC (Accept={hmc['accept_rate']*100:.1f}%, ESS={np.mean(hmc['ess']):.0f})", fontsize=9.8, fontweight="bold")
  ax2.legend(fontsize=7.6, loc="upper left")
  ax2.grid(True, linestyle="--", alpha=0.3)
  fig2.subplots_adjust(left=0.11, right=0.96, top=0.90, bottom=0.12)
  st.pyplot(fig2)
  plt.close(fig2)

st.subheader("3. Mixing Diagnostics: Trace Plot & Autocorrelation (q₁)")
fig3, (ax_tr, ax_acf) = plt.subplots(1, 2, figsize=(11.6, 3.4), dpi=120)

trace_len = min(300, n_samples)
ax_tr.plot(rwmh["samples"][:trace_len, 0], color="#dc2626", alpha=0.8, linewidth=1.3, label="RWMH")
ax_tr.plot(hmc["samples"][:trace_len, 0], color="#2563eb", alpha=0.85, linewidth=1.3, label="HMC")
ax_tr.set_xlabel("Iteration (Post Burn-in)")
ax_tr.set_ylabel("q₁")
ax_tr.set_title(f"Trace Plot (First {trace_len} Samples)", fontsize=9.8, fontweight="bold")
ax_tr.legend(fontsize=8.0, loc="upper right")
ax_tr.grid(True, linestyle="--", alpha=0.35)

max_lag = 45
lags = np.arange(max_lag + 1)
acf_rw = compute_autocorrelation(rwmh["samples"][:, 0], max_lag=max_lag)
acf_hmc = compute_autocorrelation(hmc["samples"][:, 0], max_lag=max_lag)
ax_acf.plot(lags, acf_rw, color="#dc2626", marker="o", markersize=3, linewidth=1.8, label="RWMH ACF")
ax_acf.plot(lags, acf_hmc, color="#2563eb", marker="s", markersize=3, linewidth=1.8, label="HMC ACF")
ax_acf.axhline(0.0, color="#111827", linewidth=0.9, linestyle="--")
ax_acf.set_xlabel("Lag k")
ax_acf.set_ylabel("Autocorrelation")
ax_acf.set_title("ACF Decay (Faster Drop = Better Mixing)", fontsize=9.8, fontweight="bold")
ax_acf.legend(fontsize=8.0, loc="upper right")
ax_acf.grid(True, linestyle="--", alpha=0.35)

fig3.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.16, wspace=0.20)
st.pyplot(fig3)
plt.close(fig3)

summary_df = pd.DataFrame([
    {
        "Sampler": "Random-Walk Metropolis-Hastings",
        "Accept Rate (%)": round(rwmh["accept_rate"] * 100.0, 1),
        "ESS (q₁)": round(float(rwmh["ess"][0]), 1),
        "ESS (q₂)": round(float(rwmh["ess"][1]), 1),
        "Runtime (ms)": round(rwmh["runtime_ms"], 2),
    },
    {
        "Sampler": f"Hamiltonian Monte Carlo (L={hmc_L}, ε={hmc_eps})",
        "Accept Rate (%)": round(hmc["accept_rate"] * 100.0, 1),
        "ESS (q₁)": round(float(hmc["ess"][0]), 1),
        "ESS (q₂)": round(float(hmc["ess"][1]), 1),
        "Runtime (ms)": round(hmc["runtime_ms"], 2),
    },
])
st.dataframe(summary_df, use_container_width=True, hide_index=True)
