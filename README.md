# Pyramidal neuron traveling wave simulation

This repository provides a minimal, headless-friendly Python script that animates
a nonlinear traveling wave propagating through a stylized neocortical pyramidal
neuron. The morphology is represented by 3D curves (soma, apical dendrite with
tuft, and basal dendrites) while membrane dynamics follow a
FitzHugh–Nagumo-style reaction–diffusion model on each cable.

## Quick start

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Generate a video (uses `ffmpeg` if available) or a folder of PNG frames as a
fallback:

```bash
python simulate_pyramidal_wave.py --output pyramidal_wave.mp4
```

Useful flags:

- `--frames`: number of animation frames to compute (default 240)
- `--points`: discretization points per branch (default 80)
- `--limit-frames`: cap frames during rendering (helpful for quick tests)
- `--fps`: playback frames per second (default 30)

If `ffmpeg` is unavailable, the script automatically writes individual frames to a
folder named after the output path (e.g., `pyramidal_wave/`).

## Model outline

- **Geometry**: 3D curves for the apical dendrite, distal tuft branches, and
  basal dendrites. Colors encode membrane potential along each cable.
- **Dynamics**: Explicit finite-difference update of the FitzHugh–Nagumo model:
  \(\partial_t u = D \nabla^2 u + u(u-a)(1-u) - v\) and
  \(\partial_t v = \varepsilon (u - \gamma v)\).
- **Initialization**: A Gaussian depolarization is seeded along the apical
  dendrite to launch a traveling pulse that branches into the tuft.
