from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.integrate import cumulative_trapezoid
from torch import nn


X0_GRID = np.linspace(-4, 4, 1601)
X_GRID = np.linspace(-6, 6, 1201)
TEST_TIMES = (0, 0.05, 0.15, 0.3, 0.5, 1, 1.5, 2, 2.5, 3, 4)


def potential(x):
    return (x**2 - 1)**2


Z = np.trapezoid(np.exp(-potential(X0_GRID)), X0_GRID)


def density_and_score(t, x):
    if t == 0:
        return np.exp(-potential(x)) / Z, -4 * x * (x**2 - 1)

    a = np.exp(-t)
    variance = -np.expm1(-2 * t)
    difference = x[:, None] - a * X0_GRID
    log_integrand = -potential(X0_GRID) - difference**2 / (2 * variance)
    maximum = log_integrand.max(axis=1)
    integrand = np.exp(log_integrand - maximum[:, None])
    integral = np.trapezoid(integrand, X0_GRID, axis=1)
    density = np.exp(maximum) * integral / (Z * np.sqrt(2 * np.pi * variance))
    derivative = np.trapezoid(-difference * integrand, X0_GRID, axis=1)
    return density, derivative / (variance * integral)


# Part (b). Compare the OU marginals with a standard normal.
def choose_terminal_time(output):
    normal = np.exp(-X_GRID**2 / 2) / np.sqrt(2 * np.pi)
    densities = [density_and_score(t, X_GRID)[0] for t in TEST_TIMES]
    errors = np.abs(densities - normal)
    max_error = errors.max(axis=1)
    tv = 0.5 * np.trapezoid(errors, X_GRID, axis=1)
    tolerance = 1e-3
    T = next(t for t, error, distance in zip(TEST_TIMES, max_error, tv)
             if error < tolerance and distance < tolerance)

    print(f"Z = {Z:.9f}")
    print("   t    Maximum PDF error     TV distance")
    for t, error, distance in zip(TEST_TIMES, max_error, tv):
        print(f"{t:4g}    {error:17.6g}     {distance:11.6g}")
    print(f"Selected T = {T:g}")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
    ax = axes[0]
    for t in (0, 0.05, 0.15, 0.5, T):
        ax.plot(X_GRID, densities[TEST_TIMES.index(t)], label=f"t = {t:g}")
    ax.plot(X_GRID, normal, "k--", label="Standard normal")
    ax.set(xlim=(-3.5, 3.5), xlabel="x", ylabel="Density")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.semilogy(TEST_TIMES, max_error, "o-", label="Maximum PDF error")
    ax.semilogy(TEST_TIMES, tv, "s-", label="Total variation")
    ax.axhline(tolerance, color="black", linestyle="--", label="Tolerance")
    ax.set(xlabel="t", ylabel="Distance to standard normal")
    ax.legend(fontsize=8)
    fig.savefig(output / "diffusion_densities.pdf")
    plt.close(fig)
    return T


# Part (c). Fit the score using targets obtained by quadrature.
def score_data(times, positions):
    inputs = []
    targets = []
    densities = []
    for t in times:
        radius = 2 + 2.5 * np.sqrt(-np.expm1(-2 * t))
        x = radius * positions
        density, score = density_and_score(t, x)
        inputs.append(np.column_stack((np.full_like(x, t), x)))
        targets.append(score)
        densities.append(density)

    inputs = torch.tensor(np.concatenate(inputs), dtype=torch.float32)
    targets = torch.tensor(np.concatenate(targets), dtype=torch.float32)
    densities = torch.tensor(np.concatenate(densities), dtype=torch.float32)
    return inputs, targets, densities


def learned_score(model, t, x):
    inputs = torch.stack((torch.sqrt(t), x**2 / 4), dim=-1)
    return x * (model(inputs).squeeze(-1) - 1)


def fit_score(T):
    times = T * np.linspace(0, 1, 121)**2
    positions = np.linspace(0, 1, 129)
    inputs, targets, densities = score_data(times, positions)
    model = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64),
                          nn.SiLU(), nn.Linear(64, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    steps = 5000
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0002)

    for step in range(steps):
        idx = torch.randint(len(inputs), (512,))
        t, x = inputs[idx].T
        residual = learned_score(model, t, x) - targets[idx]
        loss = ((densities[idx] + 0.01) * residual**2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if (step + 1) % 1000 == 0:
            print(f"Step {step + 1:4d}, loss {loss.item():.6g}")

    return model.eval()


@torch.no_grad()
def check_score(model, T, output):
    times = T * np.linspace(0, 1, 121)**2
    validation_times = (times[1:] + times[:-1]) / 2
    positions = (np.arange(128) + 0.5) / 128
    inputs, targets, densities = score_data(validation_times, positions)
    residual = learned_score(model, *inputs.T) - targets
    rmse = torch.sqrt((densities * residual**2).sum() / densities.sum())
    print(f"Validation score RMSE: {rmse:.6g}")

    fig, axes = plt.subplots(1, 4, figsize=(9, 2.65), sharey=True, layout="constrained")
    x = np.linspace(-1.8, 1.8, 401)
    x_tensor = torch.tensor(x, dtype=torch.float32)
    for ax, t in zip(axes, (0, 0.05, 0.15, T)):
        _, score = density_and_score(t, x)
        prediction = learned_score(model, torch.full_like(x_tensor, t), x_tensor)
        ax.plot(x, score, color="black", label="Quadrature")
        ax.plot(x, prediction, "--", color="tab:blue", label="MLP")
        ax.set(title=f"t = {t:g}", xlabel="x")
    axes[0].set_ylabel("Score")
    axes[-1].legend(fontsize=8)
    fig.savefig(output / "diffusion_score.pdf")
    plt.close(fig)


def sample_gibbs(rng, n):
    density, _ = density_and_score(0, X0_GRID)
    cdf = cumulative_trapezoid(density, X0_GRID, initial=0)
    return np.interp(rng.random(n), cdf / cdf[-1], X0_GRID)


def score_at_time(model, t, x):
    return learned_score(model, torch.full_like(x, t), x)


def ode_step(model, t, x, dt):
    velocity = -x - score_at_time(model, t, x)
    midpoint = x + 0.5 * dt * velocity
    return x + dt * (-midpoint - score_at_time(model, t + 0.5 * dt, midpoint))


def cdf_error(samples, density):
    cdf = cumulative_trapezoid(density, X_GRID, initial=0)
    exact_cdf = np.interp(np.sort(samples), X_GRID, cdf)
    empirical_cdf = np.arange(1, len(samples) + 1) / len(samples)
    return np.maximum(empirical_cdf - exact_cdf,
                      exact_cdf - (empirical_cdf - 1 / len(samples))).max()


# Part (d). Start both forward processes from the same Gibbs samples.
@torch.no_grad()
def forward_processes(model, T, rng, output):
    initial = sample_gibbs(rng, 10000)
    times = np.linspace(0, T, 801)
    dt = times[1] - times[0]
    ode = torch.tensor(initial, dtype=torch.float32)
    sde = initial.copy()
    ode_paths = np.empty((len(times), len(initial)), dtype=np.float32)
    sde_paths = np.empty_like(ode_paths)
    ode_paths[0], sde_paths[0] = initial, initial

    for i, t in enumerate(times[:-1]):
        ode = ode_step(model, t, ode, dt)
        sde = np.exp(-dt) * sde + np.sqrt(-np.expm1(-2 * dt)) * rng.normal(size=len(sde))
        ode_paths[i + 1], sde_paths[i + 1] = ode.numpy(), sde

    fig = plt.figure(figsize=(9, 5.4), layout="constrained")
    grid = fig.add_gridspec(2, 4)
    ax_ode = fig.add_subplot(grid[0, :2])
    ax_sde = fig.add_subplot(grid[0, 2:], sharey=ax_ode)
    colors = np.where(initial[:28] < 0, "tab:blue", "tab:orange")
    for ax, paths, title in ((ax_ode, ode_paths, "Probability flow ODE"),
                             (ax_sde, sde_paths, "Ornstein–Uhlenbeck SDE")):
        for path, color in zip(paths[:, :28].T, colors):
            ax.plot(times, path, color=color, alpha=0.55, linewidth=0.75)
        ax.set(title=title, xlabel="t", ylabel="Position", ylim=(-4.4, 4.4))

    print("Forward comparison (maximum CDF error)")
    print("   t        ODE        SDE")
    first_ax = None
    for j, target_time in enumerate((0, 0.25, 1, T)):
        i = np.argmin(np.abs(times - target_time))
        t = times[i]
        density, _ = density_and_score(t, X_GRID)
        ax = fig.add_subplot(grid[1, j], sharey=first_ax)
        first_ax = ax if j == 0 else first_ax
        bins = np.linspace(-5, 5, 81)
        ax.hist(ode_paths[i], bins=bins, density=True, histtype="step", label="ODE")
        ax.hist(sde_paths[i], bins=bins, density=True, histtype="step", label="SDE")
        ax.plot(X_GRID, density, "k--", label="Exact PDF")
        ax.set(title=f"t = {t:.3g}", xlabel="x", xlim=(-3.5, 3.5))
        print(f"{t:5.3f}    {cdf_error(ode_paths[i], density):.6f}    "
              f"{cdf_error(sde_paths[i], density):.6f}")
    first_ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    fig.savefig(output / "diffusion_forward.pdf")
    plt.close(fig)


# Part (e). Start both reverse processes from the same Gaussian samples.
@torch.no_grad()
def backward_processes(model, T, rng, output):
    initial = rng.normal(size=20000)
    ode = torch.tensor(initial, dtype=torch.float32)
    sde = ode.clone()
    times = np.linspace(T, 0, 1601)
    dt = times[0] - times[1]

    for t in times[:-1]:
        ode = ode_step(model, t, ode, -dt)
        drift = sde + 2 * score_at_time(model, t, sde)
        sde = sde + dt * drift + np.sqrt(2 * dt) * torch.randn_like(sde)

    density, _ = density_and_score(0, X_GRID)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True, layout="constrained")
    print("Backward comparison with the Gibbs density")
    for ax, sample, name, color in ((axes[0], ode.numpy(), "ODE", "tab:blue"),
                                   (axes[1], sde.numpy(), "SDE", "tab:orange")):
        bins = np.linspace(-2.5, 2.5, 61)
        ax.hist(sample, bins=bins, density=True, color=color, alpha=0.55, label="Samples")
        ax.plot(X_GRID, density, "k-", label="Gibbs density")
        ax.set(title=f"Backward {name}", xlabel="x", xlim=(-2, 2))
        ax.legend()
        print(f"{name} CDF error: {cdf_error(sample, density):.6f}, "
              f"mean: {sample.mean():.5f}, second moment: {np.mean(sample**2):.5f}, "
              f"fraction below zero: {np.mean(sample < 0):.5f}, "
              f"range: [{sample.min():.3f}, {sample.max():.3f}]")
    print(f"Gibbs second moment: {np.trapezoid(X_GRID**2 * density, X_GRID):.5f}")
    axes[0].set_ylabel("Density")
    fig.savefig(output / "diffusion_backward.pdf")
    plt.close(fig)


def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    rng = np.random.default_rng(0)
    output = Path(__file__).resolve().parents[1] / "latex" / "images"
    output.mkdir(parents=True, exist_ok=True)

    T = choose_terminal_time(output)
    model = fit_score(T)
    check_score(model, T, output)
    forward_processes(model, T, rng, output)
    backward_processes(model, T, rng, output)


if __name__ == "__main__":
    main()
