package simulation3d

import (
	"math/cmplx"
)

// MaterialType3D represents the type of material at a grid point
type MaterialType3D int

const (
	Vacuum MaterialType3D = iota
	Glass
	Wall
	Mirror
	AbsorbingWall
)

// Grid3D represents the 3D simulation domain
type Grid3D struct {
	Width      int
	Height     int
	Depth      int
	Resolution float64 // Physical size of each cell

	Materials [][][]MaterialType3D
	Potential [][][]float64
}

// State3D represents the quantum state of the system in 3D
type State3D struct {
	WaveFunction         [][][]complex128
	AccumulatedIntensity [][][]float64 // Stores integrated probability density |psi|^2
	Time                 float64

	// Scratch buffers for RK4 solver to avoid re-allocation
	K1, K2, K3, K4, Tmp [][][]complex128
}

// MakeComplex3D creates a 3D complex array
func MakeComplex3D(width, height, depth int) [][][]complex128 {
	arr := make([][][]complex128, width)
	for x := 0; x < width; x++ {
		arr[x] = make([][]complex128, height)
		for y := 0; y < height; y++ {
			arr[x][y] = make([]complex128, depth)
		}
	}
	return arr
}

// NewGrid3D creates a new 3D grid
func NewGrid3D(width, height, depth int, resolution float64) *Grid3D {
	materials := make([][][]MaterialType3D, width)
	potential := make([][][]float64, width)

	for x := 0; x < width; x++ {
		materials[x] = make([][]MaterialType3D, height)
		potential[x] = make([][]float64, height)
		for y := 0; y < height; y++ {
			materials[x][y] = make([]MaterialType3D, depth)
			potential[x][y] = make([]float64, depth)
			for z := 0; z < depth; z++ {
				materials[x][y][z] = Vacuum
				potential[x][y][z] = 0.0
			}
		}
	}

	return &Grid3D{
		Width:      width,
		Height:     height,
		Depth:      depth,
		Resolution: resolution,
		Materials:  materials,
		Potential:  potential,
	}
}

// NewState3D initializes a new empty 3D state
func NewState3D(grid *Grid3D) *State3D {
	wf := MakeComplex3D(grid.Width, grid.Height, grid.Depth)
	acc := make([][][]float64, grid.Width)
	for x := 0; x < grid.Width; x++ {
		acc[x] = make([][]float64, grid.Height)
		for y := 0; y < grid.Height; y++ {
			acc[x][y] = make([]float64, grid.Depth)
		}
	}

	return &State3D{
		WaveFunction:         wf,
		AccumulatedIntensity: acc,
		Time:                 0,
		K1:                   MakeComplex3D(grid.Width, grid.Height, grid.Depth),
		K2:                   MakeComplex3D(grid.Width, grid.Height, grid.Depth),
		K3:                   MakeComplex3D(grid.Width, grid.Height, grid.Depth),
		K4:                   MakeComplex3D(grid.Width, grid.Height, grid.Depth),
		Tmp:                  MakeComplex3D(grid.Width, grid.Height, grid.Depth),
	}
}

// SetBoxObject places a material in a 3D box region
func (g *Grid3D) SetBoxObject(x1, y1, z1, x2, y2, z2 int, mat MaterialType3D, potentialVal float64) {
	for x := x1; x < x2 && x < g.Width; x++ {
		for y := y1; y < y2 && y < g.Height; y++ {
			for z := z1; z < z2 && z < g.Depth; z++ {
				if x >= 0 && y >= 0 && z >= 0 {
					g.Materials[x][y][z] = mat
					g.Potential[x][y][z] = potentialVal
				}
			}
		}
	}
}

// SetSphereObject places a material in a spherical region
func (g *Grid3D) SetSphereObject(cx, cy, cz int, radius float64, mat MaterialType3D, potentialVal float64) {
	// Bounding box for efficiency
	r := int(radius + 1)
	x1, x2 := cx-r, cx+r
	y1, y2 := cy-r, cy+r
	z1, z2 := cz-r, cz+r

	rSq := radius * radius

	for x := x1; x <= x2; x++ {
		for y := y1; y <= y2; y++ {
			for z := z1; z <= z2; z++ {
				if x >= 0 && x < g.Width && y >= 0 && y < g.Height && z >= 0 && z < g.Depth {
					dx := float64(x - cx)
					dy := float64(y - cy)
					dz := float64(z - cz)
					if dx*dx+dy*dy+dz*dz <= rSq {
						g.Materials[x][y][z] = mat
						g.Potential[x][y][z] = potentialVal
					}
				}
			}
		}
	}
}

// SetCylinderObject places a material in a cylindrical region (aligned with X axis)
func (g *Grid3D) SetCylinderObject(cx, cy, cz int, radius float64, length int, mat MaterialType3D, potentialVal float64) {
	rSq := radius * radius
	// Cylinder along X
	for x := cx; x < cx+length; x++ {
		for y := int(float64(cy) - radius - 1); y <= int(float64(cy)+radius+1); y++ {
			for z := int(float64(cz) - radius - 1); z <= int(float64(cz)+radius+1); z++ {
				if x >= 0 && x < g.Width && y >= 0 && y < g.Height && z >= 0 && z < g.Depth {
					dy := float64(y - cy)
					dz := float64(z - cz)
					if dy*dy+dz*dz <= rSq {
						g.Materials[x][y][z] = mat
						g.Potential[x][y][z] = potentialVal
					}
				}
			}
		}
	}
}

// AbsSq returns the squared magnitude of a complex number
func AbsSq(c complex128) float64 {
	return cmplx.Abs(c) * cmplx.Abs(c)
}
