package simulation

import (
	"math"
	"math/cmplx"
	"sync"
)

// var numWorkers = runtime.NumCPU()
var numWorkers = 256

// parallelLoop executes a loop from 0 to n-1 in parallel chunks
func parallelLoop(n int, fn func(start, end int)) {
	var wg sync.WaitGroup
	chunkSize := (n + numWorkers - 1) / numWorkers
	for i := 0; i < numWorkers; i++ {
		start := i * chunkSize
		end := start + chunkSize
		if start >= n {
			break
		}
		if end > n {
			end = n
		}
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			fn(s, e)
		}(start, end)
	}
	wg.Wait()
}

// AddGaussianPulse adds a new Gaussian pulse to the existing state
// This differs from InitializeGaussian which overwrites/normalizes the state.
func AddGaussianPulse(s *State, g *Grid, x0, y0, sigma, kx, ky, intensity float64) {
	// We don't normalize here because we want to add to existing energy
	// However, usually one wants to inject a standardized amount of probability.
	// Let's calculate a normalized packet first, then add it.

	// But to keep it simple and consistent with "generating a new photon",
	// we will just add the values. If we normalized, we'd reduce the amplitude of the existing wave.
	// Instead, let's just add a packet with a fixed amplitude.

	// Amplitude scaling: The integral of |A * exp(-r^2/2s^2)|^2 dx dy = 1
	// Integral of exp(-r^2/s^2) = pi * s^2
	// So |A|^2 * pi * s^2 = 1 => A = 1 / (s * sqrt(pi))

	amplitude := intensity / (sigma * math.Sqrt(math.Pi))

	for x := 0; x < g.Width; x++ {
		for y := 0; y < g.Height; y++ {
			px := float64(x) * g.Resolution
			py := float64(y) * g.Resolution

			distSq := (px-x0)*(px-x0) + (py-y0)*(py-y0)

			// Optimization: Skip if too far (e.g. > 4 sigma)
			if distSq > 16*sigma*sigma {
				continue
			}

			envelope := amplitude * math.Exp(-distSq/(2*sigma*sigma))
			phase := cmplx.Exp(complex(0, kx*px+ky*py))

			s.WaveFunction[x][y] += complex(envelope, 0) * phase
		}
	}
	// Do NOT re-normalize entire state, as that would squash the old wave.
	// We allow total probability > 1 (representing multiple photons/particles).
}

// InitializeGaussian creates a Gaussian wave packet
// x0, y0: center position
// sigma: width of the packet
// kx, ky: momentum (wavenumber) components
func InitializeGaussian(s *State, g *Grid, x0, y0, sigma, kx, ky float64) {
	for x := 0; x < g.Width; x++ {
		for y := 0; y < g.Height; y++ {
			// Physical coordinates
			px := float64(x) * g.Resolution
			py := float64(y) * g.Resolution

			// Gaussian envelope
			distSq := (px-x0)*(px-x0) + (py-y0)*(py-y0)
			envelope := math.Exp(-distSq / (2 * sigma * sigma))

			// Plane wave component (momentum)
			phase := cmplx.Exp(complex(0, kx*px+ky*py))

			s.WaveFunction[x][y] = complex(envelope, 0) * phase
		}
	}
	Normalize(s)
}

// Normalize ensures the total probability is 1
func Normalize(s *State) {
	totalProb := 0.0
	for x := range s.WaveFunction {
		for y := range s.WaveFunction[x] {
			totalProb += AbsSq(s.WaveFunction[x][y])
		}
	}
	norm := math.Sqrt(totalProb)
	if norm > 0 {
		for x := range s.WaveFunction {
			for y := range s.WaveFunction[x] {
				s.WaveFunction[x][y] /= complex(norm, 0)
			}
		}
	}
}

// applyHamiltonian computes H|psi>
// H = -1/2 * Laplacian + V
func applyHamiltonian(g *Grid, wf [][]complex128) [][]complex128 {
	res := make([][]complex128, g.Width)
	dx := g.Resolution
	idx2 := 1.0 / (dx * dx)

	// Pre-allocate rows
	for x := 0; x < g.Width; x++ {
		res[x] = make([]complex128, g.Height)
	}

	parallelLoop(g.Width, func(start, end int) {
		for x := start; x < end; x++ {
			for y := 0; y < g.Height; y++ {
				// Laplacian (Finite Difference 9-point Isotropic stencil)
				// Standard 5-point is anisotropic at high frequencies.
				// 9-point:
				//   1/6 * (4 neighbors) + 1/12 * (4 diagonals) - 5/3 * center ??
				//
				// A common isotropic stencil (O(h^2) isotropy):
				// D2 ~ (1/dx^2) * [
				//      (1/6)   (2/3)   (1/6)
				//      (2/3)   (-10/3) (2/3)
				//      (1/6)   (2/3)   (1/6)
				// ]
				// But simpler "Mehrstellen" or similar mixes:
				// L_iso = (2/3)*L_cross + (1/3)*L_diag
				// Where L_cross = (u_{i+1} + u_{i-1} + ...) - 4u
				//       L_diag  = 0.5 * ( (u_{i+1,j+1} + ...) - 4u ) (Corrected for distance sqrt(2))

				// Let's use the standard "isotropic" weights for the 2D Laplacian:
				// Center weight: -20/6 = -10/3
				// Nearest neighbors (N,S,E,W): 4/6 = 2/3
				// Diagonals (NE,NW,SE,SW): 1/6

				var valN, valS, valE, valW complex128
				var valNE, valNW, valSE, valSW complex128

				if x > 0 {
					valW = wf[x-1][y]
					if y > 0 {
						valNW = wf[x-1][y-1]
					}
					if y < g.Height-1 {
						valSW = wf[x-1][y+1]
					}
				}
				if x < g.Width-1 {
					valE = wf[x+1][y]
					if y > 0 {
						valNE = wf[x+1][y-1]
					}
					if y < g.Height-1 {
						valSE = wf[x+1][y+1]
					}
				}
				if y > 0 {
					valS = wf[x][y-1]
				}
				if y < g.Height-1 {
					valN = wf[x][y+1]
				}

				center := wf[x][y]

				// Weights
				wCenter := -10.0 / 3.0
				wNearest := 2.0 / 3.0
				wDiag := 1.0 / 6.0

				sumNearest := valN + valS + valE + valW
				sumDiag := valNE + valNW + valSE + valSW

				laplacian := (sumNearest*complex(wNearest, 0) + sumDiag*complex(wDiag, 0) + center*complex(wCenter, 0)) * complex(idx2, 0)

				// Kinetic Energy: -1/2 * Laplacian
				kinetic := complex(-0.5, 0) * laplacian

				// Potential Energy: V * psi
				// Add Absorbing Boundary Condition (Imaginary Potential)
				vReal := g.Potential[x][y]
				vImag := 0.0

				// Simple absorbing layer at borders (width 20px)
				border := 20
				if x < border || x > g.Width-border || y < border || y > g.Height-border {
					// Increase absorption closer to edge
					dist := 0.0
					if x < border {
						dist = math.Max(dist, float64(border-x))
					}
					if x > g.Width-border {
						dist = math.Max(dist, float64(x-(g.Width-border)))
					}
					if y < border {
						dist = math.Max(dist, float64(border-y))
					}
					if y > g.Height-border {
						dist = math.Max(dist, float64(y-(g.Height-border)))
					}

					// Smooth ramp up
					vImag = -0.5 * (dist / float64(border)) // Negative imaginary potential absorbs
				}

				potential := complex(vReal, vImag) * center

				res[x][y] = kinetic + potential
			}
		}
	})
	return res
}

// EvolveRK4 performs one time step using Runge-Kutta 4th order method
func EvolveRK4(s *State, g *Grid, dt float64) {
	psi0 := s.WaveFunction

	// k1 = -i * H * psi0
	k1 := applyHamiltonian(g, psi0)
	scaleAndAdd(k1, complex(0, -1), psi0, complex(0, 0)) // Just scale k1 by -i

	// k2 = -i * H * (psi0 + dt/2 * k1)
	tmp := combine(psi0, k1, dt/2)
	k2 := applyHamiltonian(g, tmp)
	scaleAndAdd(k2, complex(0, -1), nil, complex(0, 0))

	// k3 = -i * H * (psi0 + dt/2 * k2)
	tmp = combine(psi0, k2, dt/2)
	k3 := applyHamiltonian(g, tmp)
	scaleAndAdd(k3, complex(0, -1), nil, complex(0, 0))

	// k4 = -i * H * (psi0 + dt * k3)
	tmp = combine(psi0, k3, dt)
	k4 := applyHamiltonian(g, tmp)
	scaleAndAdd(k4, complex(0, -1), nil, complex(0, 0))

	// psi_new = psi0 + dt/6 * (k1 + 2k2 + 2k3 + k4)
	parallelLoop(g.Width, func(start, end int) {
		for x := start; x < end; x++ {
			for y := 0; y < g.Height; y++ {
				term := k1[x][y] + 2.0*k2[x][y] + 2.0*k3[x][y] + k4[x][y]
				s.WaveFunction[x][y] += complex(dt/6.0, 0) * term
			}
		}
	})
	s.Time += dt
}

// Helpers for RK4

// scaleAndAdd: target = scalar * target (if source is nil) or ... wait, let's simplify
// Actually, let's just write a simpler loop in combine and in the main function.
// The helper was getting messy.

func scaleAndAdd(target [][]complex128, scale complex128, source [][]complex128, sourceScale complex128) {
	parallelLoop(len(target), func(start, end int) {
		for x := start; x < end; x++ {
			for y := range target[x] {
				target[x][y] *= scale
				if source != nil {
					target[x][y] += source[x][y] * sourceScale // Not really used in the logic above exactly like this
				}
			}
		}
	})
}

// combine returns a new grid: a + factor * b
func combine(a, b [][]complex128, factor float64) [][]complex128 {
	res := make([][]complex128, len(a))
	for x := range a {
		res[x] = make([]complex128, len(a[x]))
	}

	cf := complex(factor, 0)
	parallelLoop(len(a), func(start, end int) {
		for x := start; x < end; x++ {
			for y := range a[x] {
				res[x][y] = a[x][y] + cf*b[x][y]
			}
		}
	})
	return res
}

// AccumulateIntensity adds |psi|^2 to the accumulated intensity array
func AccumulateIntensity(s *State) {
	parallelLoop(len(s.WaveFunction), func(start, end int) {
		for x := start; x < end; x++ {
			for y := range s.WaveFunction[x] {
				dens := AbsSq(s.WaveFunction[x][y])
				s.AccumulatedIntensity[x][y] += dens
			}
		}
	})
}

// AddIncoherentRadialSource2D adds a 2D radial wave with random phase noise
func AddIncoherentRadialSource2D(s *State, g *Grid, x0, y0, sigma, frequency, intensity float64) {
	amplitude := intensity

	for x := 0; x < g.Width; x++ {
		for y := 0; y < g.Height; y++ {
			px := float64(x) * g.Resolution
			py := float64(y) * g.Resolution

			distSq := (px-x0)*(px-x0) + (py-y0)*(py-y0)

			if distSq > 16*sigma*sigma {
				continue
			}

			dist := math.Sqrt(distSq)
			envelope := amplitude * math.Exp(-distSq/(2*sigma*sigma))

			if dist > 0.1 {
				// Propagation phase
				propPhase := cmplx.Exp(complex(0, frequency*dist))

				// Random phase noise
				randPhaseVal := math.Pi * 2.0 * float64(x*y%1000) / 1000.0 // Pseudo-random
				randPhase := cmplx.Exp(complex(0, randPhaseVal))

				// 2D radial decay is 1/sqrt(r) for amplitude
				s.WaveFunction[x][y] += complex(envelope/math.Sqrt(dist), 0) * propPhase * randPhase
			}
		}
	}
}
