package simulation3d

import (
	"math"
	"math/cmplx"

	//"runtime"
	"sync"
)

var numWorkers = 256

// parallelLoop3D executes a loop over X in parallel
func parallelLoop3D(n int, fn func(start, end int)) {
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

// InitializeRadialSource3D creates a constant radial light source in 3D
func InitializeRadialSource3D(s *State3D, g *Grid3D, x0, y0, z0, sigma, frequency float64) {
	for x := 0; x < g.Width; x++ {
		for y := 0; y < g.Height; y++ {
			for z := 0; z < g.Depth; z++ {
				px := float64(x) * g.Resolution
				py := float64(y) * g.Resolution
				pz := float64(z) * g.Resolution

				distSq := (px-x0)*(px-x0) + (py-y0)*(py-y0) + (pz-z0)*(pz-z0)
				dist := math.Sqrt(distSq)

				envelope := math.Exp(-distSq / (2 * sigma * sigma))
				if dist > 0 {
					phase := cmplx.Exp(complex(0, frequency*dist))
					s.WaveFunction[x][y][z] = complex(envelope/dist, 0) * phase
				} else {
					s.WaveFunction[x][y][z] = complex(envelope, 0)
				}
			}
		}
	}
	Normalize3D(s)
}

// AddRadialPulse3D adds a spherical wave packet
func AddRadialPulse3D(s *State3D, g *Grid3D, x0, y0, z0, sigma, frequency float64) {
	amplitude := 1.0 // Arbitrary source strength

	for x := 0; x < g.Width; x++ {
		for y := 0; y < g.Height; y++ {
			for z := 0; z < g.Depth; z++ {
				px := float64(x) * g.Resolution
				py := float64(y) * g.Resolution
				pz := float64(z) * g.Resolution

				distSq := (px-x0)*(px-x0) + (py-y0)*(py-y0) + (pz-z0)*(pz-z0)

				if distSq > 16*sigma*sigma {
					continue
				}

				dist := math.Sqrt(distSq)
				envelope := amplitude * math.Exp(-distSq/(2*sigma*sigma))

				if dist > 0 {
					phase := cmplx.Exp(complex(0, frequency*dist))
					s.WaveFunction[x][y][z] += complex(envelope, 0) * phase
				}
			}
		}
	}
}

// AddGaussianPulse3D adds a Gaussian wave packet in 3D with specific momentum
func AddGaussianPulse3D(s *State3D, g *Grid3D, x0, y0, z0, sigma, kx, ky, kz float64) {
	for x := 0; x < g.Width; x++ {
		for y := 0; y < g.Height; y++ {
			for z := 0; z < g.Depth; z++ {
				px := float64(x) * g.Resolution
				py := float64(y) * g.Resolution
				pz := float64(z) * g.Resolution

				distSq := (px-x0)*(px-x0) + (py-y0)*(py-y0) + (pz-z0)*(pz-z0)

				// Optimization: Skip far away points
				if distSq > 16*sigma*sigma {
					continue
				}

				envelope := math.Exp(-distSq / (2 * sigma * sigma))

				phase := cmplx.Exp(complex(0, kx*px+ky*py+kz*pz))
				s.WaveFunction[x][y][z] += complex(envelope, 0) * phase
			}
		}
	}
}

// InitializeGaussian3D creates a Gaussian wave packet in 3D
func InitializeGaussian3D(s *State3D, g *Grid3D, x0, y0, z0, sigma, kx, ky, kz float64) {
	for x := 0; x < g.Width; x++ {
		for y := 0; y < g.Height; y++ {
			for z := 0; z < g.Depth; z++ {
				px := float64(x) * g.Resolution
				py := float64(y) * g.Resolution
				pz := float64(z) * g.Resolution

				distSq := (px-x0)*(px-x0) + (py-y0)*(py-y0) + (pz-z0)*(pz-z0)
				envelope := math.Exp(-distSq / (2 * sigma * sigma))

				phase := cmplx.Exp(complex(0, kx*px+ky*py+kz*pz))
				s.WaveFunction[x][y][z] = complex(envelope, 0) * phase
			}
		}
	}
	Normalize3D(s)
}

// Normalize3D ensures total probability is 1
func Normalize3D(s *State3D) {
	totalProb := 0.0
	for x := range s.WaveFunction {
		for y := range s.WaveFunction[x] {
			for z := range s.WaveFunction[x][y] {
				totalProb += AbsSq(s.WaveFunction[x][y][z])
			}
		}
	}
	norm := math.Sqrt(totalProb)
	if norm > 0 {
		normFactor := complex(1.0/norm, 0)
		parallelLoop3D(len(s.WaveFunction), func(start, end int) {
			for x := start; x < end; x++ {
				for y := range s.WaveFunction[x] {
					for z := range s.WaveFunction[x][y] {
						s.WaveFunction[x][y][z] *= normFactor
					}
				}
			}
		})
	}
}

// applyHamiltonian3D computes H|psi> in 3D with Absorbing Boundaries
// results are written to out
func applyHamiltonian3D(g *Grid3D, wf, out [][][]complex128) {
	width, height, depth := g.Width, g.Height, g.Depth

	dx := g.Resolution
	idx2 := 1.0 / (dx * dx)
	kineticFactor := complex(-0.5*idx2, 0)

	parallelLoop3D(width, func(start, end int) {
		for x := start; x < end; x++ {
			for y := 0; y < height; y++ {
				for z := 0; z < depth; z++ {
					// 3D 19-point Isotropic Laplacian Stencil
					// Includes face-neighbors and edge-diagonals (but not corner-diagonals)
					// Standard "isotropic" weights for 3D:
					// Center: -4
					// 6 Face Neighbors: 2/6 = 1/3
					// 12 Edge Neighbors: 1/6

					// Note: idx2 = 1/(dx^2)

					// Weights
					// Actually, simpler generalized form:
					// Center: -24/6 = -4.0
					// Face: 2/6 = 1/3
					// Edge: 1/6 = 1/6

					// Let's stick to standard 6-point for now if we want pure speed,
					// but user asked to fix starburst.
					// Isotropic 3D requires carefully summing 18 neighbors.

					// Center
					center := wf[x][y][z]

					// Sum Face Neighbors (6)
					var sumFace complex128
					if x > 0 {
						sumFace += wf[x-1][y][z]
					}
					if x < width-1 {
						sumFace += wf[x+1][y][z]
					}
					if y > 0 {
						sumFace += wf[x][y-1][z]
					}
					if y < height-1 {
						sumFace += wf[x][y+1][z]
					}
					if z > 0 {
						sumFace += wf[x][y][z-1]
					}
					if z < depth-1 {
						sumFace += wf[x][y][z+1]
					}

					// Sum Edge Neighbors (12)
					var sumEdge complex128
					// X-Y plane edges
					if x > 0 && y > 0 {
						sumEdge += wf[x-1][y-1][z]
					}
					if x > 0 && y < height-1 {
						sumEdge += wf[x-1][y+1][z]
					}
					if x < width-1 && y > 0 {
						sumEdge += wf[x+1][y-1][z]
					}
					if x < width-1 && y < height-1 {
						sumEdge += wf[x+1][y+1][z]
					}

					// X-Z plane edges
					if x > 0 && z > 0 {
						sumEdge += wf[x-1][y][z-1]
					}
					if x > 0 && z < depth-1 {
						sumEdge += wf[x-1][y][z+1]
					}
					if x < width-1 && z > 0 {
						sumEdge += wf[x+1][y][z-1]
					}
					if x < width-1 && z < depth-1 {
						sumEdge += wf[x+1][y][z+1]
					}

					// Y-Z plane edges
					if y > 0 && z > 0 {
						sumEdge += wf[x][y-1][z-1]
					}
					if y > 0 && z < depth-1 {
						sumEdge += wf[x][y-1][z+1]
					}
					if y < height-1 && z > 0 {
						sumEdge += wf[x][y+1][z-1]
					}
					if y < height-1 && z < depth-1 {
						sumEdge += wf[x][y+1][z+1]
					}

					// Weights for Isotropic
					// Best isotropy for 3D 19-point:
					// Center: -4.0
					// Face: 1/3
					// Edge: 1/6

					laplacianTerm := (sumFace*complex(1.0/3.0, 0) + sumEdge*complex(1.0/6.0, 0) + center*complex(-4.0, 0))

					// Scale by 1/dx^2 is outside, but here our weights sum to 0.
					// Wait, sum weights: 6*(1/3) + 12*(1/6) = 2 + 2 = 4. Center is -4. Correct.

					kinetic := kineticFactor * laplacianTerm

					// Potential Energy + Absorbing Boundary
					vReal := g.Potential[x][y][z]
					vImag := 0.0

					// Material based absorption
					if g.Materials[x][y][z] == AbsorbingWall {
						vImag = -5.0 // Absorbing (reduced from -20 for stability with larger dt)
					}

					// Absorbing layer at boundaries (20 cells thick)
					border := 10
					if x < border || x > width-border || y < border || y > height-border || z < border || z > depth-border {
						dist := 0.0
						if x < border {
							dist = math.Max(dist, float64(border-x))
						}
						if x > width-border {
							dist = math.Max(dist, float64(x-(width-border)))
						}
						if y < border {
							dist = math.Max(dist, float64(border-y))
						}
						if y > height-border {
							dist = math.Max(dist, float64(y-(height-border)))
						}
						if z < border {
							dist = math.Max(dist, float64(border-z))
						}
						if z > depth-border {
							dist = math.Max(dist, float64(z-(depth-border)))
						}

						// Absorption coefficient
						// Increased from -0.5 to -2.0 to ensure no reflection
						vImag = -2.0 * (dist / float64(border))
					}

					potential := complex(vReal, vImag) * center

					out[x][y][z] = kinetic + potential
				}
			}
		}
	})
}

func scaleAndAdd3D(target [][][]complex128, scale complex128, source [][][]complex128, sourceScale complex128) {
	parallelLoop3D(len(target), func(start, end int) {
		for x := start; x < end; x++ {
			for y := range target[x] {
				for z := range target[x][y] {
					target[x][y][z] *= scale
					if source != nil {
						target[x][y][z] += source[x][y][z] * sourceScale
					}
				}
			}
		}
	})
}

func combine3D(a, b, out [][][]complex128, factor float64) {
	width := len(a)
	height := len(a[0])
	depth := len(a[0][0])

	cf := complex(factor, 0)
	parallelLoop3D(width, func(start, end int) {
		for x := start; x < end; x++ {
			for y := 0; y < height; y++ {
				for z := 0; z < depth; z++ {
					out[x][y][z] = a[x][y][z] + cf*b[x][y][z]
				}
			}
		}
	})
}

// EvolveRK4_3D performs one time step using RK4
func EvolveRK4_3D(s *State3D, g *Grid3D, dt float64) {
	psi0 := s.WaveFunction
	k1 := s.K1
	k2 := s.K2
	k3 := s.K3
	k4 := s.K4
	tmp := s.Tmp

	// K1
	applyHamiltonian3D(g, psi0, k1)
	scaleAndAdd3D(k1, complex(0, -1), nil, 0)

	// Tmp = psi0 + (dt/2)*K1
	combine3D(psi0, k1, tmp, dt/2)

	// K2
	applyHamiltonian3D(g, tmp, k2)
	scaleAndAdd3D(k2, complex(0, -1), nil, 0)

	// Tmp = psi0 + (dt/2)*K2
	combine3D(psi0, k2, tmp, dt/2)

	// K3
	applyHamiltonian3D(g, tmp, k3)
	scaleAndAdd3D(k3, complex(0, -1), nil, 0)

	// Tmp = psi0 + dt*K3
	combine3D(psi0, k3, tmp, dt)

	// K4
	applyHamiltonian3D(g, tmp, k4)
	scaleAndAdd3D(k4, complex(0, -1), nil, 0)

	parallelLoop3D(g.Width, func(start, end int) {
		dt6 := complex(dt/6.0, 0)
		for x := start; x < end; x++ {
			for y := 0; y < g.Height; y++ {
				for z := 0; z < g.Depth; z++ {
					term := k1[x][y][z] + 2.0*k2[x][y][z] + 2.0*k3[x][y][z] + k4[x][y][z]
					s.WaveFunction[x][y][z] += dt6 * term
				}
			}
		}
	})
	s.Time += dt
}
