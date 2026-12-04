"""Render the README animations from the trained example models.

    python scripts/make_gifs.py            # all animations
    python scripts/make_gifs.py md         # only some of: 2d, lorenz, md

Requires the checkpoints written by ``2D_examples/idff_2d.py --dataset 8gaussians``,
``timeseris_example/attractors.py --system lorenz`` and ``timeseris_example/MD_simulation.py``.
Outputs ``assets/idff_2d.gif``, ``assets/idff_lorenz.gif`` and ``assets/idff_md.gif``.

2-D animation: CFM (deterministic), IDFF K=1 and IDFF K=2 at NFE = 5 share one trained network
and start from the same noise; frames between two sampler
steps are straight-line interpolations for display only.

MD animation: one free IDFF rollout of the 200-frame polyALA trajectory next to the simulation.
The model only generates the 46 backbone dihedral angles; the 3-D backbone is rebuilt from them
with ideal bond lengths and angles (omega = 180 deg), for display only.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idff import JointHeadMLP, sample, sample_sequence  # noqa: E402
from idff.datasets import TOY_DATASETS, attractor_trajectories, load_polyala_angles  # noqa: E402
from idff.metrics import trajectory_metrics, wrap_degrees  # noqa: E402

ASSETS = ROOT / "assets"


def load(path, **kwargs):
    model = JointHeadMLP(**kwargs)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


COLORS = {"CFM (det.)": "tab:blue", "IDFF K=1": "tab:red", "IDFF K=2": "tab:purple"}


def gif_2d(dataset="8gaussians", nfes=(5,), n=1500, n_frames=40, hold=14):
    """Rows: NFE budgets. Columns: CFM, IDFF K=1, IDFF K=2 (alpha_2 as selected by 2D_examples/idff_2d.py).

    NFE = 2 is not shown: gamma_t^1 vanishes at t = 0 and the coefficients are switched off on the final
    step, so with two steps every sampler coincides with CFM. Test MMDs are in the README table.
    """
    out = ROOT / "2D_examples" / "outputs" / dataset
    cfg = json.loads((out / "config.json").read_text())
    model = load(out / "idff_model.pt", dim=2, hidden=256, depth=3, sigma0=cfg["sigma0"])
    torch.manual_seed(3)
    data = TOY_DATASETS[dataset](4000).numpy()
    grid = []
    for nfe in nfes:
        sel = cfg["selected"][str(nfe)]          # chosen per budget on validation data by idff_2d.py
        gamma, a2 = sel["gamma_bar"], sel["alpha_2"]
        row = []
        for label, kw in [("CFM (det.)", dict(K=0)),
                          ("IDFF K=1", dict(K=1, gamma_bar=gamma)),
                          ("IDFF K=2", dict(K=2, gamma_bar=gamma, alphas={2: a2}))]:
            x0 = torch.randn(n, 2, generator=torch.Generator().manual_seed(0))
            _, traj = sample(model, x0, nfe, generator=torch.Generator().manual_seed(100),
                             return_trajectory=True, **kw)
            row.append((label if label != "IDFF K=2" else f"IDFF K=2 (alpha_2={a2:g})", traj.numpy()))
        grid.append((nfe, row))

    taus = np.concatenate([np.linspace(0, 1, n_frames), np.ones(hold)])
    fig, axs = plt.subplots(len(nfes), 3, figsize=(9.6, 3.35 * len(nfes) + 0.35), squeeze=False)
    lim = np.abs(data).max() + 1.0
    scats = []
    for r, (nfe, row) in enumerate(grid):
        for c, (label, traj) in enumerate(row):
            ax = axs[r, c]
            ax.scatter(data[:, 0], data[:, 1], s=1, c="0.82", rasterized=True)
            sc = ax.scatter(traj[0, :, 0], traj[0, :, 1], s=1.5, c=COLORS[label.split(" (alpha")[0]], alpha=0.6)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{label}\nNFE={nfe}", fontsize=9)
            scats.append((sc, traj, nfe))
    title = fig.suptitle("", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.965))

    def update(k):
        tau = taus[k]
        for sc, traj, nfe in scats:
            s = tau * nfe
            i = min(int(np.floor(s)), nfe - 1)
            a = s - i
            sc.set_offsets((1 - a) * traj[i] + a * traj[i + 1])
        title.set_text(f"{dataset}: sampling from noise to data   t = {tau:.2f}   (grey: data)")
        return [s for s, _, _ in scats] + [title]

    anim = FuncAnimation(fig, update, frames=len(taus), blit=False)
    path = ASSETS / "idff_2d.gif"
    anim.save(path, writer=PillowWriter(fps=12), dpi=65)
    plt.close(fig)
    return path


def gif_lorenz(nfe=5, n_frames=100):
    """CFM, IDFF K=1 and IDFF K=2 rollouts over a whole held-out Lorenz trajectory, all sharing one
    trained network, started from the same first frame with the same noise seed. gamma_bar and alpha_2
    are those selected per budget on the validation trajectories by timeseris_example/attractors.py."""
    systems = ["lorenz"]
    panels = []
    for system in systems:
        out = ROOT / "timeseris_example" / "outputs" / system
        cfg = json.loads((out / "config.json").read_text())
        n_train, n_val, n_test = cfg["n_train"], cfg["n_val"], cfg["n_test"]
        raw = attractor_trajectories(system, n_train + n_val + n_test, cfg["length"], seed=0)
        train = raw[:n_train]
        mean, std = train.reshape(-1, 3).mean(0), train.reshape(-1, 3).std(0)
        true = raw[n_train + n_val]                      # first held-out test trajectory
        model = load(out / "idff_model.pt", dim=3, hidden=128, depth=2, sigma0=cfg["sigma0"],
                     base_std=cfg["sigma0"], num_positions=cfg["length"], residual=True)
        first = torch.tensor((true[0] - mean) / std, dtype=torch.float32)
        sel = cfg["selected"][str(nfe)]          # chosen per budget on validation trajectories
        g = sel["gamma_bar"]
        for label, kw in [("CFM (det.)", dict(K=0)),
                          ("IDFF K=1", dict(K=1, gamma_bar=g)),
                          ("IDFF K=2", dict(K=2, gamma_bar=g, alphas={2: sel["alpha_2"]}))]:
            gen = sample_sequence(model, cfg["length"], 1, 3, nfe, cfg["sigma0"], first_frame=first,
                                  generator=torch.Generator().manual_seed(0), **kw)
            gen = gen[:, 0].numpy() * std + mean
            name = label if label != "IDFF K=2" else f"IDFF K=2 (alpha_2={sel['alpha_2']:g})"
            panels.append((system, label, name, true, gen))
    length = len(panels[0][3])

    fig = plt.figure(figsize=(11.4, 3.9))
    axes, lines = [], []
    for j, (system, label, name, true, gen) in enumerate(panels):
        color = COLORS[label]
        ax = fig.add_subplot(1, 3, j + 1, projection="3d")
        ax.plot(*true.T, c="0.6", lw=0.5, alpha=0.6)
        (line,) = ax.plot([], [], [], c=color, lw=0.9)
        (head,) = ax.plot([], [], [], "o", c=color, ms=3)
        lo, hi = np.minimum(true.min(0), gen.min(0)), np.maximum(true.max(0), gen.max(0))
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(lo[2], hi[2])
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        ax.set_title(f"{name}\nNFE={nfe}", fontsize=9)
        axes.append(ax)
        lines.append((line, head, gen))
    title = fig.suptitle("", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    steps = np.linspace(2, length, n_frames).astype(int)

    def update(k):
        m = steps[min(k, len(steps) - 1)]
        for ax, (line, head, gen) in zip(axes, lines):
            line.set_data(gen[:m, 0], gen[:m, 1])
            line.set_3d_properties(gen[:m, 2])
            head.set_data(gen[m - 1:m, 0], gen[m - 1:m, 1])
            head.set_3d_properties(gen[m - 1:m, 2])
            ax.view_init(elev=22, azim=-65 + 0.3 * k)
        title.set_text(f"Lorenz: autoregressive rollout from a held-out first frame, step {m}/{length} "
                       "(grey: simulated trajectory)")
        return [x for ln in lines for x in ln[:2]]

    anim = FuncAnimation(fig, update, frames=n_frames + 12, blit=False)
    path = ASSETS / "idff_lorenz.gif"
    anim.save(path, writer=PillowWriter(fps=12), dpi=62)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------------------------
# polyALA molecular dynamics
# ----------------------------------------------------------------------------------------------
BOND = {"N-CA": 1.458, "CA-C": 1.525, "C-N": 1.329}            # ideal backbone geometry (Angstrom)
ANGLE = {"N-CA-C": 111.2, "CA-C-N": 116.2, "C-N-CA": 121.7}   # (degrees), Engh & Huber


def _place(a, b, c, bond, angle, torsion):
    """Position of atom d with |cd| = bond, angle(b, c, d) = angle and dihedral(a, b, c, d) = torsion
    (NeRF construction; angles in degrees, all arrays batched over frames)."""
    ang, tor = np.radians(angle), np.radians(torsion)
    bc = (c - b) / np.linalg.norm(c - b, axis=-1, keepdims=True)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    m = np.cross(n, bc)
    return c + (-bond * np.cos(ang)) * bc + (bond * np.sin(ang) * np.cos(tor))[..., None] * m \
        + (bond * np.sin(ang) * np.sin(tor))[..., None] * n


def backbone_from_dihedrals(angles, omega=180.0):
    """Backbone atoms from interleaved (phi_0, psi_0, phi_1, psi_1, ...) dihedrals in degrees.

    ``angles`` has shape (frames, 2R). Returns (frames, 3R + 2, 3): the cap carbon C_-1, then
    N_i, CA_i, C_i for each residue and the terminal N_R, with ideal bond lengths and angles and
    planar trans peptide bonds. The rebuilt chain has exactly the given phi and psi.
    """
    frames = angles.shape[0]
    phi, psi = angles[:, 0::2], angles[:, 1::2]
    a = np.radians(180.0 - ANGLE["C-N-CA"])
    c_cap = np.zeros((frames, 3))
    n0 = np.tile([BOND["C-N"], 0.0, 0.0], (frames, 1))
    ca0 = n0 + BOND["N-CA"] * np.tile([np.cos(a), np.sin(a), 0.0], (frames, 1))
    atoms = [c_cap, n0, ca0]
    for i in range(phi.shape[1]):
        atoms.append(_place(*atoms[-3:], BOND["CA-C"], ANGLE["N-CA-C"], phi[:, i]))
        atoms.append(_place(*atoms[-3:], BOND["C-N"], ANGLE["CA-C-N"], psi[:, i]))
        if i < phi.shape[1] - 1:
            atoms.append(_place(*atoms[-3:], BOND["N-CA"], ANGLE["C-N-CA"], np.full(frames, omega)))
    return np.stack(atoms, axis=1)


def _kabsch(P, Q):
    """Rigidly superimpose point set P onto Q (both (atoms, 3)); returns the moved copy of P."""
    p0, q0 = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - p0).T @ (Q - q0))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return (P - p0) @ U @ D @ Vt + q0


def helical_fraction(angles):
    """Fraction of residues whose (phi, psi) lies in the alpha-helical basin, per frame."""
    phi, psi = wrap_degrees(angles[:, 0::2]), wrap_degrees(angles[:, 1::2])
    return ((phi > -100) & (phi < -30) & (psi > -80) & (psi < -10)).mean(1)


def gif_md(nfe=5, n_rollouts=31, stride=2, hold=18, ps_per_frame=2.0):
    """A free IDFF K=1 rollout of the polyALA trajectory (200 frames, 46 dihedrals) against the
    simulation: 3-D backbone, Ramachandran plot and helical fraction.

    Uses the checkpoint and the a-priori settings (sigma0, gamma_rel) of
    timeseris_example/MD_simulation.py and the same unconditional rollout that script evaluates
    (position 0 is also generated from noise). To show a typical rollout rather than a lucky or an
    unlucky one, ``n_rollouts`` are drawn (seed 0) and the one with the median MAE is displayed.
    ``ps_per_frame``: the 400 ps simulation is recorded in 200 frames.
    """
    out = ROOT / "timeseris_example" / "outputs" / "polyALA"
    cfg = json.loads((out / "config.json").read_text())
    sigma0, gamma_rel = cfg["sigma0"], cfg["gamma_rel"]
    raw = load_polyala_angles(ROOT / cfg["data"])
    unwrapped = np.unwrap(raw, period=360.0, axis=0)            # as in MD_simulation.prepare
    mean, std = unwrapped.mean(0), unwrapped.std(0) + 1e-6
    length, dim = raw.shape
    model = load(out / "idff_md.pt", dim=dim, hidden=256, depth=3, sigma0=sigma0, base_std=sigma0,
                 num_positions=length, residual=True)
    gens = sample_sequence(model, length, n_rollouts, dim, nfe, sigma0,
                           generator=torch.Generator().manual_seed(0), K=1, gamma_bar=gamma_rel * sigma0 ** 2)
    gens = gens.numpy() * std + mean                             # degrees (unwrapped), (frames, n, 46)
    mae = np.abs(wrap_degrees(gens - unwrapped[:, None])).mean(axis=(0, 2))
    pick = int(np.argsort(mae)[len(mae) // 2])
    gen = gens[:, pick]
    metrics = trajectory_metrics(gen[:, None], unwrapped, angles=True)

    # 3-D backbones: each simulated frame is superimposed on the previous one (smooth display), and
    # each generated frame on the simulated frame at the same time step.
    true_xyz, gen_xyz = backbone_from_dihedrals(raw), backbone_from_dihedrals(gen)
    first = true_xyz[0] - true_xyz[0].mean(0)
    _, _, axes0 = np.linalg.svd(first, full_matrices=False)
    true_xyz[0] = first @ axes0.T                                # extended chain along x
    for f in range(1, length):
        true_xyz[f] = _kabsch(true_xyz[f], true_xyz[f - 1])
    for f in range(length):
        gen_xyz[f] = _kabsch(gen_xyz[f], true_xyz[f])
    ca = slice(2, None, 3)
    # the view follows the chain as it folds (all frames are centred at the origin)
    radius = np.maximum(np.linalg.norm(true_xyz, axis=-1).max(1), np.linalg.norm(gen_xyz, axis=-1).max(1))
    radius = np.convolve(np.pad(radius, 10, mode="edge"), np.ones(21) / 21, mode="valid") * 0.8
    end_to_end = [np.linalg.norm(x[:, 2] - x[:, -2], axis=-1) for x in (true_xyz, gen_xyz)]  # CA_0 to CA_22

    true_w, gen_w = wrap_degrees(raw), wrap_degrees(gen)
    helix_true, helix_gen = 100 * helical_fraction(raw), 100 * helical_fraction(gen)
    times = np.arange(length) * ps_per_frame
    red, grey = COLORS["IDFF K=1"], "0.25"

    fig = plt.figure(figsize=(12.6, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.15], wspace=0.32)
    ax3 = fig.add_subplot(gs[0], projection="3d")
    (bb_true,) = ax3.plot([], [], [], c=grey, lw=2.6, alpha=0.45, label="MD simulation")
    (bb_gen,) = ax3.plot([], [], [], c=red, lw=1.3, label=f"IDFF K=1, {nfe} NFE/frame")
    (ca_gen,) = ax3.plot([], [], [], "o", c=red, ms=2.2)
    ax3.set_box_aspect((1, 1, 1))
    ax3.set_axis_off()
    ax3.set_title("backbone (rebuilt from the dihedrals)", fontsize=9.5)
    ax3.legend(loc="upper left", fontsize=8, frameon=False)
    dist_text = ax3.text2D(0.02, 0.02, "", transform=ax3.transAxes, fontsize=8, color="0.3")

    axr = fig.add_subplot(gs[1])
    axr.scatter(true_w[:, 0::2].ravel(), true_w[:, 1::2].ravel(), s=1.5, c="0.85", rasterized=True)
    trail = axr.scatter([], [], s=1.5, c=red, alpha=0.18, linewidths=0)
    now_true = axr.scatter([], [], s=26, facecolors="none", edgecolors="k", linewidths=0.8, label="simulation")
    now_gen = axr.scatter([], [], s=12, c=red, label="IDFF")
    axr.set_xlim(-180, 180)
    axr.set_ylim(-180, 180)
    axr.set_xticks([-180, -90, 0, 90, 180])
    axr.set_yticks([-180, -90, 0, 90, 180])
    axr.set_xlabel(r"$\phi$ (deg)")
    axr.set_ylabel(r"$\psi$ (deg)")
    axr.text(-35, -45, r"$\leftarrow\alpha$-helix", fontsize=8, color="0.35", ha="left", va="center")
    axr.text(-35, 150, r"$\leftarrow\beta$ / extended", fontsize=8, color="0.35", ha="left", va="center")
    axr.set_title("Ramachandran plot, 23 residues", fontsize=9.5)
    axr.legend(loc="lower right", fontsize=8, frameon=False, handletextpad=0.2)

    axh = fig.add_subplot(gs[2])
    (h_true,) = axh.plot([], [], c=grey, lw=1.4, label="simulation")
    (h_gen,) = axh.plot([], [], c=red, lw=1.2, label="IDFF")
    axh.set_xlim(0, times[-1])
    axh.set_ylim(0, max(helix_true.max(), helix_gen.max()) + 8)
    axh.set_xlabel("time (ps)")
    axh.set_ylabel(r"residues in the $\alpha$-helical basin (%)")
    axh.set_title(f"median of {n_rollouts} rollouts: MAE {metrics['MAE']:.1f}$^\\circ$, "
                  f"CC {100 * metrics['CC']:.1f}%", fontsize=9.5)
    axh.legend(loc="upper left", fontsize=8, frameon=False)
    title = fig.suptitle("", fontsize=10.5)
    fig.subplots_adjust(left=0.01, right=0.985, bottom=0.14, top=0.83)

    steps = np.concatenate([np.arange(0, length, stride), [length - 1]])
    steps = np.concatenate([steps, np.full(hold, length - 1)])

    def update(k):
        f = steps[k]
        for line, xyz in ((bb_true, true_xyz[f]), (bb_gen, gen_xyz[f])):
            line.set_data(xyz[:, 0], xyz[:, 1])
            line.set_3d_properties(xyz[:, 2])
        ca_gen.set_data(gen_xyz[f, ca, 0], gen_xyz[f, ca, 1])
        ca_gen.set_3d_properties(gen_xyz[f, ca, 2])
        for setter in (ax3.set_xlim, ax3.set_ylim, ax3.set_zlim):
            setter(-radius[f], radius[f])
        ax3.view_init(elev=18, azim=-60 + 0.6 * k)
        dist_text.set_text(f"end-to-end distance: simulation {end_to_end[0][f]:.0f} $\\AA$, "
                           f"IDFF {end_to_end[1][f]:.0f} $\\AA$")
        trail.set_offsets(np.c_[gen_w[:f + 1, 0::2].ravel(), gen_w[:f + 1, 1::2].ravel()])
        now_true.set_offsets(np.c_[true_w[f, 0::2], true_w[f, 1::2]])
        now_gen.set_offsets(np.c_[gen_w[f, 0::2], gen_w[f, 1::2]])
        h_true.set_data(times[:f + 1], helix_true[:f + 1])
        h_gen.set_data(times[:f + 1], helix_gen[:f + 1])
        title.set_text(f"polyALA molecular dynamics: autoregressive IDFF rollout vs. simulation, "
                       f"t = {times[f]:.0f} ps (frame {f + 1}/{length})")
        return [bb_true, bb_gen, ca_gen, dist_text, trail, now_true, now_gen, h_true, h_gen, title]

    anim = FuncAnimation(fig, update, frames=len(steps), blit=False)
    path = ASSETS / "idff_md.gif"
    anim.save(path, writer=PillowWriter(fps=12), dpi=72)
    plt.close(fig)
    return path


GIFS = {"2d": gif_2d, "lorenz": gif_lorenz, "md": gif_md}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render the README animations into assets/.")
    parser.add_argument("which", nargs="*", choices=sorted(GIFS), help="animations to render (default: all)")
    ASSETS.mkdir(exist_ok=True)
    for name in parser.parse_args().which or list(GIFS):
        p = GIFS[name]()
        print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")
