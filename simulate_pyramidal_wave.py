"""
Simulate a nonlinear traveling wave along a stylized neocortical pyramidal neuron.

The simulation uses a FitzHugh-Nagumo-style reaction-diffusion model on several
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
    u: np.ndarray  # membrane potential state
    v: np.ndarray  # recovery variable

    @property
    def dx(self) -> float:
        # Uniform spacing along each cable
        diffs = np.diff(self.coordinates, axis=0)
        return float(np.mean(np.linalg.norm(diffs, axis=1)))


@dataclass
class SimulationConfig:
    frames: int = 240
    dt: float = 0.01
    diffusion: float = 0.03
    a: float = 0.1
    gamma: float = 1.0
    epsilon: float = 0.01
    initial_wave_position: float = 0.2  # position along primary apical dendrite (0-1)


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

        soma = np.array([[0.0, 0.0, 0.0]])

        # Apical dendrite rising upwards with a slight curve
        apical = make_curve(soma[0], (0.0, 0.0, 60.0), curvature=6.0)

        # Distal tuft splits from the apical tip
        tuft_left = make_curve(apical[-1], (15.0, 10.0, 80.0), curvature=-4.0)
        tuft_right = make_curve(apical[-1], (-12.0, -8.0, 78.0), curvature=4.0)

        # Basal dendrites fan out below the soma
        basal_a = make_curve(soma[0], (-25.0, 10.0, -20.0), curvature=-3.0)
        basal_b = make_curve(soma[0], (20.0, -12.0, -22.0), curvature=3.5)
        basal_c = make_curve(soma[0], (5.0, 20.0, -24.0), curvature=1.0)

        branches = [apical, tuft_left, tuft_right, basal_a, basal_b, basal_c]

        cables: List[Cable] = []
        for branch in branches:
            u0 = np.zeros(len(branch))
            v0 = np.zeros(len(branch))
            cables.append(Cable(coordinates=branch, u=u0, v=v0))

        # Seed a traveling wave on the apical dendrite
        apical_cable = cables[0]
        peak_index = int(config.initial_wave_position * (len(apical_cable.u) - 1))
        width = max(4, len(apical_cable.u) // 10)
        indices = np.arange(len(apical_cable.u))
        apical_cable.u = 0.8 * np.exp(-((indices - peak_index) ** 2) / (2 * width**2))

        return cables

    def step(self):
        """Advance all cables by one time step using an explicit scheme."""
        c = self.config
        for cable in self.cables:
            u, v = cable.u, cable.v
            dx = cable.dx
            laplacian = np.zeros_like(u)
            laplacian[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / (dx**2)
            laplacian[0] = (u[1] - u[0]) / (dx**2)
            laplacian[-1] = (u[-2] - u[-1]) / (dx**2)

            du = c.diffusion * laplacian + u * (u - c.a) * (1 - u) - v
            dv = c.epsilon * (u - c.gamma * v)

            cable.u = u + c.dt * du
            cable.v = v + c.dt * dv

    def _draw_cable(self, ax, cable: Cable, cmap) -> LineCollection:
        segments = np.stack([cable.coordinates[:-1], cable.coordinates[1:]], axis=1)
        lc = LineCollection(segments[:, :, :3], cmap=cmap, linewidths=2.5)
        lc.set_array((cable.u[:-1] + cable.u[1:]) / 2)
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
                col.set_array((cable.u[:-1] + cable.u[1:]) / 2)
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
