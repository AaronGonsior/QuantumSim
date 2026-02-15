================================================================================
                    GO QUANTUM SIMULATOR (Go Quantum Sim)
================================================================================

OVERVIEW
========
Go Quantum Sim is a quantum wave function simulator that models the behavior
of quantum particles (photons/electrons) in complex optical and photonic
systems. It supports both 2D and 3D simulations, enabling visualization of
quantum phenomena like diffraction, interference, and propagation through
optical elements like mirrors, lenses, and pinholes.

The simulator uses the time-dependent Schrödinger equation solved via Runge-
Kutta 4th-order (RK4) integration to accurately evolve quantum wave packets
through user-defined scenes.


KEY FEATURES
============
• 2D and 3D quantum simulations
• Complex scene support: mirrors, lenses, pinholes, absorbing walls
• Pinhole camera scenes (optical imaging through diffraction)
• Gaussian pulse generation with customizable frequency and direction
• Incoherent source modeling for realistic illumination
• GPU acceleration option (via Python/Taichi)
• Real-time visualization and GIF animation generation
• Sensor plane rendering with overlay graphics
• Raytraced scene overview generation


GETTING STARTED
===============

REQUIREMENTS
• Go 1.22 or later
• Python 3.8+ (for GPU simulations)
• Taichi (if using GPU mode): pip install taichi
• Pillow (for image processing): pip install Pillow

BUILD
-----
No explicit build required. Simply run:
  go run main.go [mode] [scene]

Or compile:
  go build -o quantum-sim.exe


RUNNING SIMULATIONS
===================

Basic Usage:
  go run main.go [mode] [scene]

Modes:
  1  - 2D Simulation
       1 1 = Original (Mirror + Lens + Double Slit)
       1 2 = 2D Pinhole Camera Scene
  2  - 3D Simulation (Pinhole Camera) [default]
  gif- Generate GIFs from recent output folders

Examples:
  go run main.go           # Run 3D simulation (default)
  go run main.go 1         # Run 2D original scene
  go run main.go 1 2       # Run 2D pinhole camera
  go run main.go gif       # Convert recent outputs to GIFs


OUTPUT
======
Simulation results are saved to the 'out/' directory with timestamped folders:
  out/YYYYMMDD_HHMMSS_[type]/
  ├── quantum/pure/           (3D: pure wavefunction intensity)
  ├── quantum/overlay/        (3D: intensity with expected object overlay)
  ├── overview/               (2D pinhole: full scene view)
  ├── sensor/                 (2D pinhole: sensor reading)
  ├── raytracing/             (scene geometry and expected outline)
  └── *.gif                   (animated simulation results)

Each frame is saved as a PNG image, and GIFs are automatically generated for
easy visualization of the evolution.


CUSTOMIZATION
=============
Edit parameters in main.go to customize simulations:

2D Simulation (run2D):
  - width, height         : Grid size (pixels)
  - dt                    : Time step
  - steps                 : Number of simulation steps
  - saveInterval          : Save frame every N steps
  - Materials & positions : Mirror focal length, lens parameters, slit size

3D Simulation (run3D):
  - sizeFactor            : Scale 3D grid (4 = default ~1000x480x480)
  - dt                    : Time step
  - steps                 : Number of steps
  - Sphere position/size  : Object to photograph
  - Pinhole parameters    : Pinhole size, camera box dimensions
  - Light source position : Location of illumination

2D Pinhole (run2DPinhole):
  - sizeFactor            : Scale 2D grid
  - photonVelocity        : Use directional photons (true) or radial (false)
  - averagingPhotons      : Photons injected per step
  - lens                  : Enable/disable lens in camera


GPU MODE
========
To enable GPU acceleration (3D simulations):
  1. Set useGPU = true in run3D() function (main.go, line ~181)
  2. Ensure Python and Taichi are installed
  3. Run: go run main.go

GPU simulations use gpu_sim.py with identical physics but optimized
execution on NVIDIA/AMD/CPU backends via Taichi.


PHYSICS
=======
The simulator solves:
  i ∂ψ/∂t = Hψ = [-½∇² + V]ψ

Where:
  ψ   = Complex wavefunction
  H   = Hamiltonian operator (kinetic + potential energy)
  V   = Potential (materials, boundaries)

Integration: RK4 with adaptive frequency sources for incoherent effects
Boundary conditions: Absorbing walls (complex potential) prevent reflection
Material modeling: Mirrors, glass lenses, absorbing walls via potential terms


TROUBLESHOOTING
===============
• Slow performance: Reduce sizeFactor or steps
• No GPU found: Ensure Taichi is installed and useGPU=true; falls back to CPU
• Output folder empty: Check file permissions in working directory
• Images too dim/bright: Adjust visualization scale in render functions


PROJECT STRUCTURE
=================
Go Quantum Sim/
  ├── main.go              : Main entry point and simulation runners
  ├── go.mod               : Go module definition
  ├── gpu_sim.py           : GPU implementation (Taichi)
  ├── simulation/          : 2D simulation package (core physics)
  ├── simulation3d/        : 3D simulation package
  ├── assets/              : Auxiliary files (editor workspaces)
  ├── out/                 : Output directory (auto-generated)
  └── README.txt           : This file


LICENSE & CREDITS
=================
Quantum simulator for research and educational purposes.
Implements standard quantum mechanics via finite-difference method.

For questions or contributions, refer to PROJECT_CONTEXT.md for technical details.
