package simulation

import (
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
)

// SaveFrame saves the current state as a PNG image
func SaveFrame(s *State, g *Grid, filename string, sensorX, sensorYStart, sensorYEnd int) error {
	img := image.NewRGBA(image.Rect(0, 0, g.Width, g.Height))

	// Find max probability for normalization (use AccumulatedIntensity if available)
	maxProb := 0.0
	for x := 0; x < g.Width; x++ {
		for y := 0; y < g.Height; y++ {
			p := s.AccumulatedIntensity[x][y]
			if p == 0 {
				p = AbsSq(s.WaveFunction[x][y])
			}
			if p > maxProb {
				maxProb = p
			}
		}
	}

	if maxProb == 0 {
		maxProb = 1.0
	}

	for x := 0; x < g.Width; x++ {
		for y := 0; y < g.Height; y++ {
			val := s.AccumulatedIntensity[x][y]
			if val == 0 {
				val = AbsSq(s.WaveFunction[x][y])
			}

			// Use Gamma Correction (power 0.3) to compress dynamic range
			// This makes faint waves visible while keeping bright spots bright
			normalized := val / maxProb
			displayVal := math.Pow(normalized, 0.3)
			intensity := uint8(255 * displayVal)

			// Color mapping based on material
			mat := g.Materials[x][y]
			var r, gr, b uint8

			// Tint materials
			if mat == Glass {
				// Blue tint for glass
				r = 0
				gr = intensity
				b = uint8(mathMin(255, float64(intensity)+50))
			} else if mat == Wall || mat == Mirror {
				// Red for wall/mirror
				r = 150
				gr = 0
				b = 0
			} else if mat == AbsorbingWall {
				// Dark grey for absorbing
				r = 50
				gr = 50
				b = 50
			} else {
				// Cyan for quantum wave
				r = 0
				gr = intensity
				b = intensity
			}

			// Draw Sensor line in Yellow
			if x == sensorX && y >= sensorYStart && y < sensorYEnd {
				r = 255
				gr = 255
				b = 0
			}

			img.Set(x, y, color.RGBA{r, gr, b, 255})
		}
	}

	f, err := os.Create(filename)
	if err != nil {
		return err
	}
	defer f.Close()

	return png.Encode(f, img)
}

// SaveSensorFrame saves the 1D sensor data as a 2D image
func SaveSensorFrame(s *State, sensorX, sensorYStart, sensorYEnd, height int, filename string) error {
	width := sensorYEnd - sensorYStart
	img := image.NewRGBA(image.Rect(0, 0, width, height))

	// Collect sensor data
	data := make([]float64, width)
	maxVal := 0.0
	for i := 0; i < width; i++ {
		y := sensorYStart + i
		// Check bounds
		if y >= 0 && y < len(s.AccumulatedIntensity[0]) && sensorX >= 0 && sensorX < len(s.AccumulatedIntensity) {
			val := s.AccumulatedIntensity[sensorX][y]
			data[i] = val
			if val > maxVal {
				maxVal = val
			}
		}
	}

	if maxVal == 0 {
		maxVal = 1.0
	}

	// Draw image
	for x := 0; x < width; x++ {
		// Normalize
		val := data[x]
		// Gamma Correction
		normalized := val / maxVal
		displayVal := math.Pow(normalized, 0.45) // Slightly higher gamma for sensor visibility
		intensity := uint8(255 * displayVal)

		// Cyan color for sensor data
		col := color.RGBA{0, intensity, intensity, 255}

		// Vertical band
		for y := 0; y < height; y++ {
			img.Set(x, y, col)
		}
	}

	f, err := os.Create(filename)
	if err != nil {
		return err
	}
	defer f.Close()

	return png.Encode(f, img)
}

func mathMin(a, b float64) float64 {
	if a < b {
		return a
	}
	return b
}
