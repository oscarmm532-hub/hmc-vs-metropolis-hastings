# Bayesian MCMC: Hamiltonian Monte Carlo (HMC) vs. Metropolis-Hastings

A from-scratch **Bayesian MCMC** workstation built with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit**, comparing **Hamiltonian Monte Carlo (HMC)** using a symplectic **Leapfrog** integrator against **Random-Walk Metropolis-Hastings (RWMH)** across correlated and multimodal 2D posteriors, measuring acceptance rate, autocorrelation (ACF), and **Effective Sample Size (ESS)**.

🚀 **Live Demo:** [Try the HMC vs. Metropolis-Hastings Lab Here](https://oscar-hmc-vs-rwmh.streamlit.app/)

## Modular MCMC Architecture
```mermaid
flowchart LR
    A["Target 2D Posterior<br/>log p(q) • Exact ∇log p(q)"] --> B["RWMH Engine<br/>Isotropic Gaussian Proposal"]
    A --> C["HMC Engine<br/>Symplectic Leapfrog (ε, L)"]
    B --> D["Metropolis Accept / Reject<br/>Post Burn-in Chain"]
    C --> D
    D --> E["Mixing Diagnostics<br/>Accept Rate • ACF • ESS"]
```

## Project Structure
* `src/samplers.py` — Implements **Random-Walk Metropolis-Hastings (`run_rwmh`)**, the reversible symplectic **Leapfrog integrator (`leapfrog`)**, **Hamiltonian Monte Carlo (`run_hmc`)**, normalized **autocorrelation (`compute_autocorrelation`)**, and truncated **Effective Sample Size (`compute_ess`)**.
* `src/target_distributions.py` — Defines three 2D target posteriors with exact analytical log-densities and gradients (`Bivariate Correlated Gaussian`, `Banana-Shaped (Rosenbrock)`, and `Bimodal Mixture`), plus a 2D contour grid evaluator.
* `app.py` — Interactive Streamlit workstation with controls for target posterior, post burn-in samples, burn-in length, RWMH proposal scale ($\sigma$), HMC step size ($\epsilon$), and Leapfrog steps ($L$), plotting posterior contours, sample paths, trace plots, ACF decay, and a summary metrics table.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Gradient-Guided vs. Random-Walk Mixing:** Demonstrates how HMC avoids diffusive zig-zagging in strongly correlated valleys (`ρ = 0.92`) and curved Banana posteriors to achieve higher **ESS**.
* **Symplectic Leapfrog Reversibility:** Uses half-step momentum updates and momentum negation at the end of each trajectory to preserve volume and Hamiltonian energy approximately.
* **Quantitative Convergence Diagnostics:** Tracks acceptance rate, **ACF** decay over lag $k$, and per-dimension **ESS** alongside runtime directly in NumPy.
<img width="943" height="400" alt="image" src="https://github.com/user-attachments/assets/161cd40a-8538-40c3-a411-a1694be04edf" />

