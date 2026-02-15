package simulation

import (
	"math/cmplx"
)

// MaterialType represents the type of material at a grid point
type MaterialType int

const (
	Vacuum MaterialType = iota
	Glass
	Wall
	Mirror        // Perfect reflector, similar to Wall but conceptually distinct if needed
	AbsorbingWall // Absorbing boundary
)

// Grid represents the simulation domain
type Grid struct {
	Width      int
	Height     int
	Resolution float64 // Physical size of each cell (e.g., in nanometers or arbitrary units)

	Materials [][]MaterialType
	Potential [][]float64 // The potential V(x,y) derived from materials
}

// State represents the quantum state of the system
type State struct {
	WaveFunction         [][]complex128
	AccumulatedIntensity [][]float64 // Stores integrated probability density |psi|^2
	Time                 float64
}

// NewGrid creates a new grid with the specified dimensions and resolution
func NewGrid(width, height int, resolution float64) *Grid {
	materials := make([][]MaterialType, width)
	potential := make([][]float64, width)
	for x := range materials {
		materials[x] = make([]MaterialType, height)
		potential[x] = make([]float64, height)
		for y := range materials[x] {
			materials[x][y] = Vacuum
			potential[x][y] = 0.0
		}
	}
	return &Grid{
		Width:      width,
		Height:     height,
		Resolution: resolution,
		Materials:  materials,
		Potential:  potential,
	}
}

// NewState initializes a new empty state
func NewState(grid *Grid) *State {
	wf := make([][]complex128, grid.Width)
	acc := make([][]float64, grid.Width)
	for x := range wf {
		wf[x] = make([]complex128, grid.Height)
		acc[x] = make([]float64, grid.Height)
	}
	return &State{
		WaveFunction:         wf,
		AccumulatedIntensity: acc,
		Time:                 0,
	}
}

// SetRectangularObject places a material in a rectangular region
func (g *Grid) SetRectangularObject(x1, y1, x2, y2 int, mat MaterialType, potentialVal float64) {
	for x := x1; x < x2 && x < g.Width; x++ {
		for y := y1; y < y2 && y < g.Height; y++ {
			if x >= 0 && y >= 0 {
				g.Materials[x][y] = mat
				g.Potential[x][y] = potentialVal
			}
		}
	}
}

// SetLensObject places a material in a lens shape (double convex or plano-convex)
// cx, cy: center of the lens
// r: radius of curvature (approximate)
// width: thickness of the lens
// height: vertical size of the lens
func (g *Grid) SetLensObject(cx, cy, width, height int, mat MaterialType, potentialVal float64) {
	// Elliptical/Parabolic approximation for a lens shape
	rx := float64(width) / 2.0
	ry := float64(height) / 2.0

	for x := cx - width/2; x < cx+width/2; x++ {
		for y := cy - height/2; y < cy+height/2; y++ {
			if x >= 0 && x < g.Width && y >= 0 && y < g.Height {
				// Check if point is inside ellipse
				dx := float64(x - cx)
				dy := float64(y - cy)
				if (dx*dx)/(rx*rx)+(dy*dy)/(ry*ry) <= 1.0 {
					g.Materials[x][y] = mat
					g.Potential[x][y] = potentialVal
				}
			}
		}
	}
}

// SetParabolicMirror places a parabolic mirror at the left
// focus: x-coordinate of focus (relative to vertex)
// vertexX: x-coordinate of the vertex of the parabola
func (g *Grid) SetParabolicMirror(vertexX int, focalLength float64, mat MaterialType, potentialVal float64) {
	// Parabola equation: x = vertexX + (y - cy)^2 / (4 * f) (opening to the right)
	// We want it opening to the right so light from left hits it?
	// Wait, user said "mirror all the way to the left".
	// Usually means light goes left -> hits mirror -> reflects right.
	// So parabola should open to the RIGHT. Vertex at left.

	cy := float64(g.Height) / 2.0
	// Convert focalLength to pixels roughly
	f := focalLength / g.Resolution

	// Draw a thick parabola line
	thickness := 3.0

	for x := 0; x < g.Width/2; x++ { // Limit search to left half
		for y := 0; y < g.Height; y++ {
			// Ideal x for this y
			yDiff := float64(y) - cy
			idealX := float64(vertexX) + (yDiff*yDiff)/(4.0*f)

			if float64(x) >= idealX && float64(x) <= idealX+thickness {
				g.Materials[x][y] = mat
				g.Potential[x][y] = potentialVal
			}
		}
	}
}

// Abs returns the squared magnitude of a complex number (probability density)
func AbsSq(c complex128) float64 {
	return cmplx.Abs(c) * cmplx.Abs(c)
}

// SetCircleObject places a material in a circular region
func (g *Grid) SetCircleObject(cx, cy int, radius float64, mat MaterialType, potentialVal float64) {
	r := int(radius + 1)
	rSq := radius * radius

	for x := cx - r; x <= cx+r; x++ {
		for y := cy - r; y <= cy+r; y++ {
			if x >= 0 && x < g.Width && y >= 0 && y < g.Height {
				dx := float64(x - cx)
				dy := float64(y - cy)
				if dx*dx+dy*dy <= rSq {
					g.Materials[x][y] = mat
					g.Potential[x][y] = potentialVal
				}
			}
		}
	}
}
