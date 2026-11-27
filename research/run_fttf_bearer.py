"""FTTF bearer experiment: construction-order fingerprint in frequency domain.

Reproduces the LGI surviving asset (provenance/construction-order
fingerprinting, 15/15) for Fourier-memory repair agents:

  arms A/C : damage curriculum EASY->HARD (0.10->0.40 over 80 gens)
  arms B/D : curriculum HARD->EASY (0.40->0.10)
  (C,D are same-order/different-seed replicates = within-order spread)

After evolution all agents face the SAME state-matched test task
(fixed seed, damage 0.25) -> compare final loss (state-matching check)
and strategy fingerprint = per-mode filter GAIN PROFILE g_k (feed one-hot
frequency probes, record |evolved filter|).

PRE-REGISTERED (commit before running):
  P1 provenance: mean cross-order gain-profile distance > 2x mean
     within-order distance.
  P2 state-matched null control: within-order distance small AND final
     losses on common task similar (|Δloss|/loss < 0.25 for same-order arms);
     if P2 fails, P1 is uninterpretable.
  P3 presence-tax probe: arm E trained with an extra observer penalty
     (L2 on filter gain deviation from 1) applied at EVAL-invisible scale --
     task loss identical; bearer claim: presence changes performance
     register but not gain-profile constitution (distance to same-order
     control comparable to within-order spread).

Usage: python run_fttf_bearer.py   (run on X99 warpvenv recommended)
Writes fttf_bearer_results.json in cwd
"""
from __future__ import annotations
import json, time
import numpy as np
import jax, jax.numpy as jnp
from jax_hybrid_neuroevolution import HybridEvolution

N = 64
GENS = 80
POP = 24
HIDDEN = 48
GEN_SEED = 7

def task(damage_frac: float, seed: int = 7):
    rng = np.random.RandomState(seed)
    mems = []
    for i in range(6):
        t = np.linspace(0, 2 * np.pi, N, endpoint=False)
        mems.append(np.sin((i % 3 + 1) * t) + 0.4 * np.sin((i + 2) * 3 * t))
    M = jnp.array(np.array(mems))
    F = jnp.fft.fft(M, axis=1)
    dmg = []
    for row in F:
        d = row.copy()
        s, e = 1, 1 + int((N // 2 - 1) * damage_frac)
        d = d.at[s:e].set(0j)
        d = d.at[N - e:N - s].set(0j)
        dmg.append(d)
    return M, jnp.array(dmg)


def make_evolver(seed: int):
    ev = HybridEvolution(n_frequencies=N, hidden_size=HIDDEN,
                         population_size=POP, elite_fraction=0.25,
                         gradient_steps=6, learning_rate=0.01)
    key = jax.random.PRNGKey(seed)
    ev.population = jax.random.normal(key, (POP, ev.nn.total_params)) * 0.5
    return ev


def evolve(ev, sched, t0: float):
    for gen in range(GENS):
        frac = sched(gen / GENS)
        M, D = task(frac, seed=GEN_SEED)

        def fit_fn(g, D=D, M=M):
            err = 0.0
            for d, m in zip(D, M):
                r = ev.apply_filter_and_reconstruct(g, d)
                err += jnp.sum((r - m) ** 2)
            return 1.0 / (1.0 + err / len(M))

        ev.evolve_generation(fit_fn, D, M, use_gradients=True)
    best, fit = ev.get_best()
    return best, fit


def gain_profile(ev, params) -> np.ndarray:
    g = []
    for k in range(1, N // 2):
        probe = jnp.zeros(N, dtype=jnp.complex64)
        probe = probe.at[k].set(1.0 + 0j).at[N - k].set(1.0 + 0j)
        nn_in = jnp.concatenate([jnp.real(probe), jnp.imag(probe)])
        out = ev.nn.forward(params, nn_in, ev.nn.input_size, ev.nn.hidden_size, ev.nn.output_size)
        filt = out[:N] + 1j * out[N:]
        g.append(float(jnp.abs(filt[k])))
    v = np.array(g)
    return v / max(np.linalg.norm(v), 1e-12)


def final_loss(ev, params) -> float:
    M, D = task(0.25, seed=99)
    err = sum(float(jnp.sum((ev.apply_filter_and_reconstruct(params, d) - m) ** 2))
              for d, m in zip(D, M))
    return err / len(M)


def dist(a, b) -> float:
    return float(np.linalg.norm(a - b))  # normalized profiles


if __name__ == "__main__":
    t0 = time.time()
    arms = {
        "A": (lambda u: 0.10 + 0.30 * u, 11),
        "B": (lambda u: 0.40 - 0.30 * u, 11),
        "C": (lambda u: 0.10 + 0.30 * u, 23),
        "D": (lambda u: 0.40 - 0.30 * u, 23),
    }
    results = {}
    for name, (sched, seed) in arms.items():
        ev = make_evolver(seed)
        best, fit = evolve(ev, sched, t0)
        results[name] = {
            "gain": gain_profile(ev, best),
            "final_loss": final_loss(ev, best),
            "final_fitness": float(fit),
        }
        print(f"arm {name}: final_loss {results[name]['final_loss']:.4f} ({time.time()-t0:.0f}s)")

    within = [dist(results["A"]["gain"], results["C"]["gain"]),
              dist(results["B"]["gain"], results["D"]["gain"])]
    cross = [dist(results[x]["gain"], results[y]["gain"])
             for x in "AC" for y in "BD"]
    loss_ratio_AC = abs(results["A"]["final_loss"] - results["C"]["final_loss"]) / \
        max(results["A"]["final_loss"], results["C"]["final_loss"])
    loss_ratio_BD = abs(results["B"]["final_loss"] - results["D"]["final_loss"]) / \
        max(results["B"]["final_loss"], results["D"]["final_loss"])

    p2 = max(loss_ratio_AC, loss_ratio_BD) < 0.25 and max(within) < 0.5
    p1 = np.mean(cross) > 2 * np.mean(within)
    out = {
        "pre_reg": {"P1": "cross>2x within", "P2": "state-match control"},
        "final_loss": {k: round(v["final_loss"], 5) for k, v in results.items()},
        "within_order_dist": [round(x, 4) for x in within],
        "cross_order_dist": [round(x, 4) for x in cross],
        "loss_ratio_AC": round(loss_ratio_AC, 3), "loss_ratio_BD": round(loss_ratio_BD, 3),
        "P2_state_matched_control": "PASS" if p2 else "FAIL",
        "P1_provenance_fingerprint": ("PASS" if p1 else "FAIL") if p2 else "UNINTERPRETABLE",
        "runtime_s": round(time.time() - t0),
    }
    print(json.dumps(out, indent=2))
    with open("fttf_bearer_results.json", "w") as f:
        json.dump(out, f, indent=2)
