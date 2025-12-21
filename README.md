# Pyramidal neuron traveling wave simulation

This repository provides a minimal, headless-friendly Python script that animates
a nonlinear traveling wave propagating through a stylized neocortical pyramidal
neuron. The morphology is represented by 3D curves (soma ring, apical dendrite
with tuft, and basal dendrites) while membrane dynamics follow a spatially
extended Hodgkin–Huxley model on each cable.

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

- **Geometry**: 3D curves for a toroidal soma, a tapered apical dendrite, a
  trifurcating apical tuft, and four basal dendrites with curvature and torsion.
  Colors encode membrane potential along each cable.
- **Dynamics**: Explicit finite-difference update of the Hodgkin–Huxley model:
  \(C_m\,\partial_t V = D\nabla^2 V - g_\mathrm{Na} m^3 h (V - E_\mathrm{Na}) -
  g_\mathrm{K} n^4 (V - E_\mathrm{K}) - g_\mathrm{L} (V - E_\mathrm{L}) + I\),
  with gating kinetics for \(m, h, n\) driven by standard \(\alpha\)/\(\beta\)
  rate laws. A localized Gaussian current on the apical shaft sustains the
  nonlinear traveling wave.
- **Initialization**: Resting membrane potential across the morphology plus a
  Gaussian depolarization and optional driving current on the apical dendrite to
  launch a traveling pulse that branches into the tuft.
