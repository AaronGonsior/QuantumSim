package simulation3d

import (
	"math"
	"math/cmplx"
	"math/rand"
)

// AddIncoherentRadialSource3D adds a spherical wave packet with random phase noise
func AddIncoherentRadialSource3D(s *State3D, g *Grid3D, x0, y0, z0, sigma, frequency float64) {
	amplitude := 1.0 // Arbitrary source strength

	// We iterate over the source region and add a random phase to each point
	// To make it spatially incoherent but locally correlated (optional), we could smooth the noise,
	// but for "spatially random phase factor at each time step" as requested, we'll just do per-pixel random phase.
	// Or do we want the WHOLE source to have ONE random phase shift?
	// "multiply the source amplitude by a spatially random phase factor".
	// This implies phi(r) is random.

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
					// Regular propagation phase
					propPhase := cmplx.Exp(complex(0, frequency*dist))

					// Random Phase Noise: exp(i * random_phase)
					// Random phase between 0 and 2pi
					randPhaseVal := rand.Float64() * 2.0 * math.Pi
					randPhase := cmplx.Exp(complex(0, randPhaseVal))

					// Add to wavefunction
					s.WaveFunction[x][y][z] += complex(envelope, 0) * propPhase * randPhase
				}
			}
		}
	}
}

// AccumulateIntensity adds |psi|^2 to the accumulated intensity array
func AccumulateIntensity(s *State3D) {
	parallelLoop3D(len(s.WaveFunction), func(start, end int) {
		for x := start; x < end; x++ {
			for y := range s.WaveFunction[x] {
				for z := range s.WaveFunction[x][y] {
					dens := AbsSq(s.WaveFunction[x][y][z])
					s.AccumulatedIntensity[x][y][z] += dens
				}
			}
		}
	})
}


