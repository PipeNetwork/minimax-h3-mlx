"""Correctness of the res_multistep integrator against ComfyUI's reference loop.

Torch-free: the reference (`sample_res_multistep`, eta = 0, no cfg++) is transliterated into
numpy below, and the MLX scheduler is checked against it trajectory-for-trajectory. Runs on the
CPU so it can execute while a GPU render is in flight.

    ./.venv/bin/python tests/test_sampler.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx.scheduler import MiniMaxH3Scheduler

mx.set_default_device(mx.cpu)

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'}  {name}{(' — ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def comfy_res_multistep(x: np.ndarray, sigmas: np.ndarray, denoiser) -> np.ndarray:
    """ComfyUI `res_multistep` with eta = 0, cfg_pp = False, in float32 numpy.

    Mirrors comfy/k_diffusion/sampling.py line for line: `sigma_down` is `sigmas[i + 1]` when
    eta = 0, so `t_old` collapses onto `t` and `c2 = (t_prev - t) / h`.
    """
    x = x.astype(np.float32)
    old_denoised = None
    for i in range(len(sigmas) - 1):
        sigma, sigma_next = np.float32(sigmas[i]), np.float32(sigmas[i + 1])
        denoised = denoiser(x, sigma).astype(np.float32)
        if sigma_next == 0 or old_denoised is None:
            d = (x - denoised) / sigma
            x = x + d * (sigma_next - sigma)
        else:
            sigma_prev = np.float32(sigmas[i - 1])
            t, t_next, t_prev = -np.log(sigma), -np.log(sigma_next), -np.log(sigma_prev)
            h = t_next - t
            c2 = (t_prev - t) / h
            phi1 = np.float32(np.expm1(-h)) / np.float32(-h)
            phi2 = (phi1 - np.float32(1.0)) / np.float32(-h)
            b1 = phi1 - phi2 / c2
            b2 = phi2 / c2
            x = (sigma_next / sigma) * x + h * (b1 * denoised + b2 * old_denoised)
        old_denoised = denoised
    return x


def drive_scheduler(sched: MiniMaxH3Scheduler, x0_noise: np.ndarray, denoiser) -> np.ndarray:
    """Run a full trajectory through the MLX scheduler with a numpy denoiser.

    The scheduler derives `denoised = x + sigma_t * model_output`, so the fake model inverts that
    relation with the same float32 `sigma_t` the scheduler will use, making `denoised` match the
    reference's up to one multiply/divide round trip.
    """
    x = mx.array(x0_noise.astype(np.float32))
    for t in sched.timesteps.tolist():
        sigma_t = np.float32(1.0) - np.float32(t)
        denoised = denoiser(np.array(x, dtype=np.float32), sigma_t)
        model_output = mx.array((denoised.astype(np.float32) - np.array(x)) / sigma_t)
        x = sched.step(model_output, float(t), x)
    return np.array(x, dtype=np.float32)


def test_res_multistep_matches_comfy() -> None:
    rng = np.random.default_rng(7)

    def denoiser(x, sigma):
        # Smooth, nonlinear, sigma-dependent x0 prediction; nothing model-specific.
        return np.tanh(x) * (np.float32(1.0) - np.float32(0.5) * np.float32(sigma))

    for n, shift in [(16, 12.0), (21, 12.0), (50, 12.0), (16, 3.0)]:
        sched = MiniMaxH3Scheduler(shift=shift, sampler="res_multistep")
        sched.set_timesteps(n)
        sigmas = np.array(sched.sigmas.tolist(), dtype=np.float32)
        noise = rng.standard_normal(64).astype(np.float32)

        want = comfy_res_multistep(noise, sigmas, denoiser)
        got = drive_scheduler(sched, noise, denoiser)
        err = float(np.max(np.abs(got - want)))
        check(f"comfy parity n={n} shift={shift}", err < 5e-5, f"max abs err {err:.2e}")


def test_first_and_terminal_steps_are_euler() -> None:
    for sampler in ("euler", "res_multistep"):
        sched = MiniMaxH3Scheduler(shift=12.0, sampler=sampler)
        sched.set_timesteps(16)
        x = mx.array(np.linspace(-2, 2, 8).astype(np.float32))
        v = mx.array(np.full(8, 0.25, dtype=np.float32))
        stepped = sched.step(v, float(sched.timesteps[0].item()), x)
        if sampler == "euler":
            ref_first = np.array(stepped)
        else:
            check("first step identical to euler", bool(np.array_equal(np.array(stepped), ref_first)))

    # Terminal step returns the x0 prediction exactly: ratio = 0 collapses the blend.
    sched = MiniMaxH3Scheduler(shift=12.0, sampler="res_multistep")
    sched.set_timesteps(16)
    t_last = float(sched.timesteps[-1].item())
    sched._step_index = sched.num_inference_steps - 1
    x = mx.array(np.ones(4, dtype=np.float32))
    v = mx.array(np.full(4, 0.5, dtype=np.float32))
    sigma_t = np.float32(1.0) - np.float32(t_last)
    want = np.array(x) + float(sigma_t) * np.array(v)
    got = np.array(sched.step(v, t_last, x))
    check("terminal step is one-shot x0", bool(np.allclose(got, want, atol=1e-7)))


def test_set_timesteps_resets_multistep_state() -> None:
    sched = MiniMaxH3Scheduler(shift=12.0, sampler="res_multistep")
    sched.set_timesteps(16)
    x = mx.array(np.ones(4, dtype=np.float32))
    v = mx.array(np.zeros(4, dtype=np.float32))
    sched.step(v, float(sched.timesteps[0].item()), x)
    check("old_denoised recorded", sched._old_denoised is not None)
    sched.set_timesteps(16)
    check("set_timesteps clears old_denoised", sched._old_denoised is None)


def test_second_order_accuracy_on_gaussian_prior() -> None:
    """On a closed-form denoiser, res_multistep at 21 points must beat euler at 21 clearly.

    For x0 ~ N(0, I) and x = (1-sigma) x0 + sigma eps, the posterior-mean denoiser is
    D(x, sigma) = (1-sigma) / ((1-sigma)^2 + sigma^2) * x. Ground truth comes from a 200k-point
    float64 Euler integration of the same ODE.
    """
    c = lambda s: (1.0 - s) / ((1.0 - s) ** 2 + s ** 2)

    # Fine-grid ground truth in float64 on the raw (unshifted) sigma axis.
    fine = np.linspace(1.0, 0.0, 200_001)
    x = 1.0  # scalar suffices: the denoiser is linear, so every component evolves identically
    for i in range(len(fine) - 1):
        s, s_next = fine[i], fine[i + 1]
        d = (x - c(s) * x) / s if s > 0 else 0.0
        x = x + d * (s_next - s)
    truth = x

    def denoiser(xv, sigma):
        return (np.float32(c(float(sigma))) * xv).astype(np.float32)

    results = {}
    for sampler in ("euler", "res_multistep"):
        sched = MiniMaxH3Scheduler(shift=12.0, sampler=sampler)
        sched.set_timesteps(21)
        out = drive_scheduler(sched, np.ones(1, dtype=np.float32), denoiser)
        results[sampler] = abs(float(out[0]) - truth)
    # Both samplers share the same terminal one-shot jump (sigma_last -> 0 is Euler in both), so
    # the ratio on this toy understates the gap; ~45% lower error is what the coefficients buy.
    check(
        "res_multistep(21) error < 0.7 * euler(21) error",
        results["res_multistep"] < 0.7 * results["euler"],
        f"euler {results['euler']:.5f} vs res {results['res_multistep']:.5f} (truth {truth:.5f})",
    )


def main() -> int:
    test_res_multistep_matches_comfy()
    test_first_and_terminal_steps_are_euler()
    test_set_timesteps_resets_multistep_state()
    test_second_order_accuracy_on_gaussian_prior()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} failure(s): {FAILURES}")
        return 1
    print("sampler suite passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
