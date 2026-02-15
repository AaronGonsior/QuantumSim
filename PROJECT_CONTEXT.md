# Go Quantum Simulator - Technical Architecture & Implementation Details

## Project Overview

**Go Quantum Sim** is a sophisticated quantum wave function simulator that solves the time-dependent Schrödinger equation numerically. The project investigates quantum optical phenomena—particularly wave-particle duality, diffraction, and interference—through detailed simulations of photons propagating through complex optical scenes.

The simulator supports both **CPU-based simulations in Go** and **GPU-accelerated simulations via Taichi (Python)**, enabling flexible trade-offs between performance and development speed.

---

## Core Physics Implementation

### Governing Equation
The simulator solves the **time-dependent Schrödinger equation**:

```
i ∂ψ/∂t = Ĥψ = [-½∇² + V(r)]ψ
```

Where:
- **ψ(r,t)** = Complex wavefunction (stored as [real, imaginary] components)
- **∇²** = Laplacian operator (kinetic energy)
- **V(r,t)** = Real and complex potential (material properties, boundaries)
- **ℏ** = Reduced Planck constant (normalized to 1.0 in grid units)

### Time Integration: Runge-Kutta 4th Order (RK4)

Implementation in `simulation/` and `simulation3d/` packages via `EvolveRK4()`:

```
k₁ = H(ψⁿ, t)
k₂ = H(ψⁿ + ½Δt·k₁, t + ½Δt)
k₃ = H(ψⁿ + ½Δt·k₂, t + ½Δt)
k₄ = H(ψⁿ + Δt·k₃, t + Δt)

ψⁿ⁺¹ = ψⁿ + (Δt/6)(k₁ + 2k₂ + 2k₃ + k₄)
```

RK4 is chosen for **4th-order accuracy** and **stability** at the chosen Δt (~0.1-0.12 grid units).

### Spatial Discretization: 7-Point Stencil

The Laplacian is computed using a **7-point finite-difference stencil** (3D):

```
∇²ψ ≈ (1/h²)[ψ(i±1,j,k) + ψ(i,j±1,k) + ψ(i,j,k±1) - 6·ψ(i,j,k)]
```

Where `h = 1.0` (normalized grid spacing, scaled by `resolution` parameter if applicable).

---

## Material Model & Potentials

Materials are represented by **complex potential** assigned to grid voxels:

### Real Potential (Energy)
- **Vacuum**: V_real = 0.0 (free propagation)
- **Glass (Lens)**: V_real = -1.5 (attractive, increases local refractive index)
- **Wall/Absorbing Boundary**: V_real = +10.0 to +20.0 (repulsive)
- **Mirror**: V_real = +10.0 (reflects waves)

The refractive index emerges from:
```
n(E) = √(1 - V_real / E)
```
where E = k²/2 (photon/particle energy).

### Imaginary Potential (Absorption)
- **Vacuum/Transparent**: V_imag = 0.0
- **Absorbing Materials**: V_imag < 0 (typically -1.0 to -5.0)

Absorption causes exponential decay: `ψ → ψ exp(-|V_imag|·t)`

The imaginary potential is applied via:
```
d/dt ψ ← -i·V_imag·ψ
```
in the solver, effectively damping waves in absorbing regions.

---

## Source Implementation: Incoherent Photon Model

### Gaussian Pulse Generation

**Gaussian envelope**:
```
env(r) = exp(-|r - r₀|² / (2σ²))
```

**Plane wave or directional component**:
```
phase(r) = kₓ·x + kᵧ·y + kᵧ·z
```
or (radial for incoherent):
```
phase(r) = freq · |r - r₀|
```

**Combined**: 
```
ψ_added = env(r) · exp(i·phase)
```

### Incoherent Source Model

To simulate realistic light sources (non-coherent), multiple photons at **random frequencies and directions** are injected each timestep:

```
for j in 1..averagingPhotons:
    freq ← uniform(f_min, f_max)
    θ, φ ← random(0, 2π) × random(0, π)  [3D spherical]
    k⃗ = freq · (sin φ cos θ, sin φ sin θ, cos φ)
    AddGaussianPulse(state, grid, x₀, y₀, z₀, σ, kₓ, kᵧ, kᵨ)
```

This produces **incoherent averaging** over many random realizations, creating realistic diffraction/interference patterns without perfect temporal coherence.

---

## Scene Design & Optical Elements

### 3D Pinhole Camera Configuration

The primary 3D simulation (`run3D()`) models a **pinhole camera** observing a reflective sphere:

```
                 Light Source (yellow point)
                         ↓
        +─────────────────────────────────────+
        │         FREE SPACE REGION          │
        │                                    │
        │            [Sphere]                │
        │          (mirror object)           │
        │                                    │
  Front │    ┌──────────[Pinhole]──────┐   │
  Wall  │    │  Camera Box Interior    │    │ Back Wall
  (⊗)   │    │                         │    │ (Absorbing)
  Thick │    │  (1 pixel sensor plane) │    │
 Opaque │    └─────────────────────────┘    │
        │                                    │
        +─────────────────────────────────────+
            ← Quantum Wave Propagation →
```

**Parameters** (fraction of grid size):
- **Sphere**: center=(0.5W, 0.5H, 0.5D), radius=0.12H, material=Mirror
- **Front Wall**: x=0.21W, thickness=5 voxels, aperture=none (pinhole drilled)
- **Pinhole**: center=(0.5H, 0.5D), radius=0.02H (diffraction-limited ~λ/4)
- **Lens Hood**: absorbing cylinder around pinhole
- **Back Wall** (Sensor): x=0.044W, absorbing
- **Side Walls**: box enclosure
- **Light Source**: x=0.95·(0.21W), y=0.875H, z=0.625D

**Geometric Magnification**:
```
M = v / u = (Distance: Pinhole → Sensor) / (Distance: Sphere → Pinhole)
Projected Diameter = Sphere Diameter × M
```

### 2D Pinhole Camera

2D cross-section variant (`run2DPinhole()`) with identical optical principle but simplified geometry:
- Circle instead of sphere
- Slit instead of pinhole
- Same camera geometry and magnification calculations

### 2D Original Scene

Classic optical setup (`run2D()`):
- **Parabolic Mirror**: focuses light
- **Glass Lens**: additional focusing element
- **Double-Slit Wall**: classical interference experiment

---

## Rendering & Visualization

### Intensity Accumulation

**Quantum mechanical intensity** (probability density):
```
I(r) = |ψ(r)|² = [Re(ψ)]² + [Im(ψ)]²
```

Accumulated over simulation:
```
accumulator[r] += |ψ(r,tⁿ)|²
```

This models "long-exposure" photography of quantum processes.

### Sensor Plane Rendering

For 3D simulations, the sensor plane is a 2D slice at x = x_sensor:

1. **Map pixel** (u, v) ∈ [-1, 1]² to **physical coordinates** on sensor plane
2. **Query** intensity and material from 3D grid at sensor location
3. **Apply visualization scale** and colormap:
   - Cyan/Blue: Intensity (I > 0)
   - Red: Walls/Boundaries
   - Gray: Absorbing material
4. **Overlay Graphics** (optional):
   - Circle showing expected geometric image of sphere (red outline)

### Raytracing for Scene Overview

**Basic forward raytracing** to render 3D scene geometry:

```
for each pixel (x, y):
    ray ← Camera.GetRay(x, y)
    distance ← 0
    while distance < max_distance:
        point ← ray.origin + distance * ray.direction
        if point in material:
            color ← material.color
            break
        distance += step_size
    image[x, y] ← color
```

Produces static overview of optical setup (sphere, walls, camera box, light source).

### GIF Generation

Frames are collected and animated via PIL/Pillow:
```python
frames = [Image.open(path) for path in sorted_paths]
frames[0].save(output.gif, save_all=True, append_images=frames[1:], duration=100, loop=0)
```

Duration: 100ms per frame, infinite loop.

---

## 2D Simulation Package (`simulation/`)

### Grid Representation
- **Complex wavefunction**: `psi[y][x] = (real, imag)`
- **Potential**: `potential[y][x] = (real, imag)`
- **Materials**: `material[y][x]` (enum: Vacuum, Mirror, Glass, Wall, AbsorbingWall)
- **Accumulator**: `accumulator[y][x]` for intensity averaging

### Key Functions

#### `EvolveRK4(state, grid, dt)`
Performs one RK4 timestep for entire grid.

#### `AddGaussianPulse(state, grid, x0, y0, sigma, kx, ky, intensity)`
Injects Gaussian pulse with momentum (kx, ky) at (x0, y0).

#### `AddIncoherentRadialSource2D(state, grid, x0, y0, sigma, freq, intensity)`
Radial source: phase increases with distance from source center.

#### `AccumulateIntensity(state)`
Updates accumulator with |ψ|² from current wavefunction.

#### `SaveFrame(state, grid, filename, sensorX, sensorYStart, sensorYEnd)`
Renders intensity + material info to PNG, optionally marks sensor line.

#### `SaveSensorFrame(state, sensorX, sensorYStart, sensorYEnd, expansion, filename)`
Extracts 1D sensor data and expands to 2D image for visualization.

#### `GenerateGIF(frame_directory, output_path)`
Collects all PNGs from directory and creates animated GIF.

---

## 3D Simulation Package (`simulation3d/`)

### Grid Representation
- **Complex wavefunction**: `psi[x][y][z] = (real, imag)`
- **Potential**: `potential[x][y][z] = (real, imag)`
- **Materials**: `material[x][y][z]`
- **Accumulator**: `accumulator[x][y][z]`

### Camera System

**Camera struct**:
```go
type Camera struct {
    Pos        [3]float64  // Camera position
    Target     [3]float64  // Look-at point
    Up         [3]float64  // Up vector (0,1,0)
    SensorSize float64     // Physical size of sensor plane
}
```

**Derived frame**:
```
Forward = (Target - Pos).Normalized()
Right = Forward × Up
Up = Right × Forward
```

Maps image pixels → sensor plane via:
```
u, v ∈ [-1, 1]  (normalized image coords)
Physical = Pos + Forward * (sensor distance) + u * Right * (sensor_size/2) + v * Up * (sensor_size/2)
```

### Key Functions

#### `EvolveRK4_3D(state, grid, dt)`
3D RK4 evolution with 7-point Laplacian stencil.

#### `AddGaussianPulse3D(state, grid, x0, y0, z0, sigma, kx, ky, kz)`
Gaussian with 3D momentum vector.

#### `AddIncoherentRadialSource3D(state, grid, x0, y0, z0, sigma, freq)`
Spherical wave from point source.

#### `AccumulateIntensity(state)`
|ψ|² accumulation (same as 2D).

#### `RenderSensorPlane(state, grid, camera, width, height, filename, overlay_diameter)`
- Map output pixels to camera frame
- Sample accumulator at sensor plane locations
- Apply colormap and optional overlay graphics
- Save PNG

#### `RenderRaytraceScene(grid, camera, width, height, filename, light_source_pos)`
- Cast rays for static geometry visualization
- Includes light source highlight

#### `RenderExpectedOutline(width, height, sensor_size, projected_diameter, filename)`
- Geometric circle showing expected image of sphere
- White fill, red outline for reference

---

## GPU Implementation (`gpu_sim.py`)

Uses **Taichi** framework for SIMD/GPU computation with identical physics:

### Taichi Kernels

- `init_grid()`: Zero initialization
- `set_box(), set_sphere(), set_cylinder()`: Material setup
- `apply_boundary_absorption()`: Border damping
- `compute_derivative()`: ∂ψ/∂t calculation
- `rk4_combine_step(), rk4_final_step()`: RK4 integration
- `inject_gaussian_pulse(), inject_incoherent_source()`: Source injection
- `accumulate_intensity()`: |ψ|² update
- `render_sensor()`: Sensor plane rendering

### Performance Benefits

- **Parallelization**: Taichi auto-parallelizes loops over spatial dimensions
- **GPU Backend**: Can target NVIDIA (CUDA), AMD (HIP), or Intel (Metal)
- **CPU Fallback**: Defaults to CPU backend for portability
- **Memory Efficiency**: Vectorized field operations

### Compatibility

`gpu_sim.py` replicates exact scene setup and physics from `main.go`, ensuring identical results between CPU (Go) and GPU (Python/Taichi) simulations.

---

## Parameter Tuning Guide

### Simulation Accuracy

| Parameter | Impact | Typical Values |
|-----------|--------|-----------------|
| **dt** (timestep) | Larger→faster but unstable; smaller→accurate | 0.1-0.15 |
| **steps** | Total simulation duration | 5000-60000 |
| **resolution** | Grid spacing (1.0 = coarse) | 0.5-1.0 |
| **σ (pulse width)** | Spatial extent of source | 0.025 * H |
| **frequency** | Wavelength ~ 2π/freq | 1.8-3.5 |

### Stability Criteria

**CFL Condition** (Courant-Friedrichs-Lewy):
```
Δt ≤ (Δx)² / (2 * max_frequency²)
```

With resolution=1.0 and freq~3, Δt ≤ 0.15 is safe.

### Physical Scaling

- **Grid Size**: Control via `width, height, depth` and `sizeFactor`
- **Physical Distances**: Proportional to grid dimensions
- **Wavelength**: λ ~ 2π / frequency (grid units)
- **Diffraction Pattern Size**: λ · L / d (L=distance, d=aperture)

---

## Known Limitations & Future Work

### Current Limitations

1. **Non-unitary RK4**: Wavefunction normalization can drift over long simulations
2. **Scalar Wavefunctions**: No polarization/spin degrees of freedom
3. **No Dispersion Relation**: Treats all frequencies equally (ω ∝ k²)
4. **Absorbing Potentials**: Approximate via imaginary V; not perfectly matched layers
5. **CPU Performance**: 3D simulations at large scales require GPU acceleration

### Potential Improvements

- **Symplectic/Unitary Integrators**: Preserve normalization
- **Vectorial Waves**: Include polarization
- **Adaptive Timestepping**: Adjust dt based on error estimates
- **PML (Perfectly Matched Layers)**: Better boundary conditions
- **Real-time Visualization**: GPU-based interactive viewer
- **Generalized Potentials**: Support for Kerr nonlinearity, time-varying fields

---

## Development Workflow

### Building & Testing

```bash
# Standard build
go build -o quantum-sim.exe

# Run with specific configuration
go run main.go 1 1  # 2D original
go run main.go 2    # 3D pinhole (default)

# Generate GIFs from previous runs
go run main.go gif
```

### Debugging

- Add `fmt.Printf()` statements in evolution loops to monitor wavefunction stats
- Save intermediate frames at high frequency (`saveInterval = 1`) to identify instabilities
- Check `accumulator` values for NaN/Inf (numerical issues)
- Visualize potential grid with separate raytrace render

### Performance Profiling

```bash
go run -cpuprofile=cpu.prof main.go 2
go tool pprof cpu.prof
```

---

## References & Physics Background

### Quantum Mechanics

- **Schrödinger Equation**: Governs non-relativistic quantum systems
- **Wavefunction**: Probability amplitude; |ψ|² = probability density
- **Potential Energy**: Material properties; real component = refractive index, imaginary = absorption

### Numerical Methods

- **Finite Difference**: Discretizes spatial derivatives on regular grids
- **RK4 Integration**: Explicit, stable ODE solver for moderate timesteps
- **Von Neumann Stability**: Analysis for hyperbolic/parabolic PDE schemes

### Optics & Photonics

- **Diffraction**: Spreading of waves through apertures (Fresnel/Fraunhofer regimes)
- **Interference**: Superposition of coherent/incoherent waves
- **Geometric Optics**: Ray-based limit (high frequency, small wavelength)
- **Wave-Particle Duality**: Photons exhibit both wave and particle behavior

---

## Code Organization Summary

```
Go Quantum Sim/
├── main.go
│   ├── run2D()              # 2D mirror+lens+slit scene
│   ├── run2DPinhole()       # 2D pinhole camera
│   ├── run3D()              # 3D pinhole camera (main focus)
│   └── generateRecentGIFs() # Utility for batch animation
│
├── simulation/
│   ├── grid.go              # 2D grid + materials
│   ├── state.go             # Wavefunction state
│   ├── solver.go            # RK4 evolution
│   ├── source.go            # Gaussian + incoherent sources
│   └── rendering.go         # Image output + GIF generation
│
├── simulation3d/
│   ├── grid3d.go            # 3D grid + materials
│   ├── state3d.go           # 3D wavefunction
│   ├── solver3d.go          # 3D RK4
│   ├── source3d.go          # 3D sources
│   ├── camera.go            # Camera system
│   └── rendering3d.go       # 3D rendering + raytracing
│
├── gpu_sim.py               # Taichi GPU implementation
├── go.mod                   # Go module
└── out/                     # Simulation outputs (auto-generated)
```

---

**Last Updated**: February 2026  
**Go Version**: 1.22.1  
**Status**: Active development, research-focused
