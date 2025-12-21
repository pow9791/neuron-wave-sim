"""
Simulate a nonlinear traveling wave along a stylized neocortical pyramidal neuron.

The simulation uses a spatially extended Hodgkin–Huxley model on several
one-dimensional cables that map onto a 3D neuron skeleton (soma + dendrites).
Color on the 3D plot represents membrane potential at each point.
"""
from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from typing import List

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.collections import LineCollection

# Use a non-interactive backend so the script works in headless environments.
matplotlib.use("Agg")


@dataclass
class Cable:
    """A cable represents a 1D simulation domain mapped to 3D coordinates."""

    coordinates: np.ndarray  # (n, 3) array of x, y, z positions along the cable
    v_m: np.ndarray  # membrane potential (mV)
    m: np.ndarray  # Na+ activation gate
    h: np.ndarray  # Na+ inactivation gate
    n: np.ndarray  # K+ activation gate

    @property
    def dx(self) -> float:
        # Uniform spacing along each cable
        diffs = np.diff(self.coordinates, axis=0)
        return float(np.mean(np.linalg.norm(diffs, axis=1)))


@dataclass
class SimulationConfig:
    frames: int = 240
    dt: float = 0.01
    diffusion: float = 0.05  # axial conductance term
    c_m: float = 1.0  # membrane capacitance (uF/cm^2)
    g_na: float = 120.0  # sodium conductance (mS/cm^2)
    g_k: float = 36.0  # potassium conductance (mS/cm^2)
    g_l: float = 0.3  # leak conductance (mS/cm^2)
    e_na: float = 50.0  # sodium reversal potential (mV)
    e_k: float = -77.0  # potassium reversal potential (mV)
    e_l: float = -54.4  # leak reversal potential (mV)
    resting_potential: float = -65.0
    baseline_current: float = 0.5
    stimulus_peak: float = 8.0
    stimulus_width: float = 0.08  # as a fraction of cable length
    stimulus_center: float = 0.2  # normalized position along apical dendrite


class PyramidalNeuronWave:
    def __init__(self, config: SimulationConfig, points_per_branch: int = 80):
        self.config = config
        self.cables = self._build_geometry(points_per_branch)

    def _build_geometry(self, n: int) -> List[Cable]:
        """Create a stylized pyramidal neuron skeleton and initialize states."""

        def make_curve(start, end, curvature: float = 0.0) -> np.ndarray:
            t = np.linspace(0, 1, n)
            start = np.array(start)
            end = np.array(end)
            arc = (1 - t)[:, None] * start + t[:, None] * end
            if curvature != 0:
                # Bend in the x-axis for a gentle curve
                arc[:, 0] += curvature * np.sin(math.pi * t)
            return arc

        soma_center = np.array([0.0, 0.0, 0.0])
        soma_radius = 6.0
        theta = np.linspace(0, 2 * math.pi, n)
        soma_ring = np.stack(
            [
                soma_center[0] + soma_radius * np.cos(theta),
                soma_center[1] + soma_radius * np.sin(theta),
                soma_center[2] + 0.5 * np.sin(2 * theta),
            ],
            axis=1,
        )

        # Apical dendrite rising upwards with taper and curvature
        apical = make_curve(soma_center + np.array([0.0, 0.0, soma_radius]), (0.0, 0.0, 70.0), curvature=6.0)

        # Distal tuft splits from the apical tip with gentle fans
        tuft_left = make_curve(apical[-1], (18.0, 14.0, 90.0), curvature=-4.0)
        tuft_right = make_curve(apical[-1], (-15.0, -10.0, 88.0), curvature=4.0)
        tuft_mid = make_curve(apical[-1], (-4.0, 16.0, 92.0), curvature=2.5)

        # Basal dendrites fan out below the soma with tilt and torsion
        basal_a = make_curve(soma_center, (-30.0, 12.0, -26.0), curvature=-3.5)
        basal_b = make_curve(soma_center, (26.0, -14.0, -24.0), curvature=3.5)
        basal_c = make_curve(soma_center, (8.0, 22.0, -28.0), curvature=1.0)
        basal_d = make_curve(soma_center, (-14.0, -20.0, -22.0), curvature=-2.0)

        branches = [soma_ring, apical, tuft_left, tuft_right, tuft_mid, basal_a, basal_b, basal_c, basal_d]

        cables: List[Cable] = []
        for branch in branches:
            v_rest = np.full(len(branch), config.resting_potential)
            m0 = np.full(len(branch), 0.05)
            h0 = np.full(len(branch), 0.6)
            n0 = np.full(len(branch), 0.32)
            cables.append(Cable(coordinates=branch, v_m=v_rest, m=m0, h=h0, n=n0))

        # Seed a depolarizing current on the apical dendrite to trigger a wave
        apical_cable = cables[1]
        peak_index = int(config.stimulus_center * (len(apical_cable.v_m) - 1))
        width = max(4, int(config.stimulus_width * len(apical_cable.v_m)))
        indices = np.arange(len(apical_cable.v_m))
        stimulus_shape = np.exp(-((indices - peak_index) ** 2) / (2 * width**2))
        apical_cable.v_m += 10.0 * stimulus_shape

        return cables

    def step(self):
        """Advance all cables by one time step using an explicit scheme."""
        c = self.config
        for cable in self.cables:
            v_m, m, h, n = cable.v_m, cable.m, cable.h, cable.n
            dx = cable.dx
            laplacian = np.zeros_like(v_m)
            laplacian[1:-1] = (v_m[2:] - 2 * v_m[1:-1] + v_m[:-2]) / (dx**2)
            laplacian[0] = (v_m[1] - v_m[0]) / (dx**2)
            laplacian[-1] = (v_m[-2] - v_m[-1]) / (dx**2)

            def alpha_m(v):
                return 0.1 * (v + 40.0) / (1.0 - np.exp(-(v + 40.0) / 10.0))

            def beta_m(v):
                return 4.0 * np.exp(-(v + 65.0) / 18.0)

            def alpha_h(v):
                return 0.07 * np.exp(-(v + 65.0) / 20.0)

            def beta_h(v):
                return 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))

            def alpha_n(v):
                return 0.01 * (v + 55.0) / (1.0 - np.exp(-(v + 55.0) / 10.0))

            def beta_n(v):
                return 0.125 * np.exp(-(v + 65.0) / 80.0)

            a_m, b_m = alpha_m(v_m), beta_m(v_m)
            a_h, b_h = alpha_h(v_m), beta_h(v_m)
            a_n, b_n = alpha_n(v_m), beta_n(v_m)

            dm = a_m * (1 - m) - b_m * m
            dh = a_h * (1 - h) - b_h * h
            dn = a_n * (1 - n) - b_n * n

            i_na = c.g_na * (m**3) * h * (v_m - c.e_na)
            i_k = c.g_k * (n**4) * (v_m - c.e_k)
            i_l = c.g_l * (v_m - c.e_l)

            axial = c.diffusion * laplacian
            i_baseline = c.baseline_current

            stimulus = 0.0
            if cable is self.cables[1]:
                normalized_pos = np.linspace(0.0, 1.0, len(v_m))
                stimulus_shape = np.exp(
                    -((normalized_pos - c.stimulus_center) ** 2) / (2 * c.stimulus_width**2)
                )
                stimulus = c.stimulus_peak * stimulus_shape

            d_v = (axial - i_na - i_k - i_l + i_baseline + stimulus) / c.c_m

            cable.v_m = v_m + c.dt * d_v
            cable.m = np.clip(m + c.dt * dm, 0.0, 1.0)
            cable.h = np.clip(h + c.dt * dh, 0.0, 1.0)
            cable.n = np.clip(n + c.dt * dn, 0.0, 1.0)

    def _draw_cable(self, ax, cable: Cable, cmap) -> LineCollection:
        segments = np.stack([cable.coordinates[:-1], cable.coordinates[1:]], axis=1)
        lc = LineCollection(segments[:, :, :3], cmap=cmap, linewidths=2.5)
        lc.set_array((cable.v_m[:-1] + cable.v_m[1:]) / 2)
        ax.add_collection3d(lc, zs=segments[:, :, 2].flatten())
        return lc

    def animate(self, output_path: str, dpi: int = 120, fps: int = 30, limit_frames: int | None = None):
        frames = limit_frames or self.config.frames
        fig = plt.figure(figsize=(7, 7))
        ax = fig.add_subplot(111, projection="3d")
        ax.view_init(elev=20, azim=35)
        ax.set_xlim(-30, 30)
        ax.set_ylim(-30, 30)
        ax.set_zlim(-30, 90)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_title("Nonlinear traveling wave in a pyramidal neuron")
        cmap = plt.cm.plasma

        collections: List[LineCollection] = []
        for cable in self.cables:
            collections.append(self._draw_cable(ax, cable, cmap))

        def init():
            return collections

        def update(_frame: int):
            self.step()
            for cable, col in zip(self.cables, collections):
                col.set_array((cable.v_m[:-1] + cable.v_m[1:]) / 2)
            return collections

        anim = animation.FuncAnimation(fig, update, init_func=init, frames=frames, blit=False)

        writer = animation.FFMpegWriter(fps=fps, bitrate=1800)
        try:
            anim.save(output_path, writer=writer, dpi=dpi)
        except (RuntimeError, FileNotFoundError):
            # Fallback: save individual frames if ffmpeg is not available
            frame_dir = os.path.splitext(output_path)[0]
            os.makedirs(frame_dir, exist_ok=True)
            for i, _ in enumerate(range(frames)):
                update(i)
                fig.savefig(os.path.join(frame_dir, f"frame_{i:04d}.png"), dpi=dpi)
        finally:
            plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frames",
        type=int,
        default=240,
        help="Number of animation frames to generate (default: 240)",
    )
    parser.add_argument(
        "--points",
        type=int,
        default=80,
        help="Number of discretization points per branch (default: 80)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="pyramidal_wave.mp4",
        help="Path to the output video file (default: pyramidal_wave.mp4)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Frames per second for the exported video (default: 30)",
    )
    parser.add_argument(
        "--limit-frames",
        type=int,
        default=None,
        help="Limit the number of frames when rendering (useful for quick tests)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = SimulationConfig(frames=args.frames)
    sim = PyramidalNeuronWave(config=config, points_per_branch=args.points)
    sim.animate(output_path=args.output, fps=args.fps, limit_frames=args.limit_frames)


if __name__ == "__main__":
    main()
