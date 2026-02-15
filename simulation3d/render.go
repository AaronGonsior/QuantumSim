package simulation3d

import (
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
)

// Camera defines the viewpoint
type Camera struct {
	Pos        [3]float64 // x, y, z
	Target     [3]float64
	Up         [3]float64
	FOV        float64 // For raytracing (degrees)
	SensorSize float64 // Physical size of sensor plane (for RenderSensorPlane)
}

// RenderSensorPlane renders the wave function density on a plane defined by the camera.
// It acts like a sensor array placed at Cam.Pos, facing Cam.Target.
// If overlayDiameter > 0, it draws a circle overlay of that diameter (in physical units).
func RenderSensorPlane(s *State3D, g *Grid3D, cam Camera, width, height int, filename string, overlayDiameter float64) error {
	img := image.NewRGBA(image.Rect(0, 0, width, height))

	// Vectors defining the sensor plane orientation
	forward := sub(cam.Target, cam.Pos)
	forward = normalize(forward)

	right := cross(forward, cam.Up)
	right = normalize(right)

	up := cross(right, forward)
	up = normalize(up)

	// Sensor physical size
	// Use Camera.SensorSize if set, otherwise default to 33% of grid height
	sensorSize := cam.SensorSize
	if sensorSize <= 0 {
		sensorSize = float64(g.Height) * 0.33 // Default: ~33% of grid height
	}
	aspect := float64(width) / float64(height)
	halfHeight := sensorSize / 2.0
	halfWidth := halfHeight * aspect

	// Calculate max density on sensor plane for auto-normalization
	localMaxDens := 0.0

	// We can't easily do a parallel reduction without a mutex or channel, so let's just do a quick sampling or single-threaded pass
	// Since the sensor size isn't huge (120x120 or 180x180), single-threaded max-finding is fine.
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			// Re-calculate world position (duplicated code, but efficient enough)
			u := (float64(x)/float64(width))*2.0 - 1.0
			v := (float64(y)/float64(height))*2.0 - 1.0
			v = -v
			offset := add(mul(right, u*halfWidth), mul(up, v*halfHeight))
			worldPos := add(cam.Pos, offset)
			gx := int(worldPos[0] / g.Resolution)
			gy := int(worldPos[1] / g.Resolution)
			gz := int(worldPos[2] / g.Resolution)

			if gx >= 0 && gx < g.Width && gy >= 0 && gy < g.Height && gz >= 0 && gz < g.Depth {
				d := s.AccumulatedIntensity[gx][gy][gz]
				if d == 0 {
					d = AbsSq(s.WaveFunction[gx][gy][gz])
				}
				if d > localMaxDens {
					localMaxDens = d
				}
			}
		}
	}

	// Use local max for scaling, but clamp it to avoid division by zero or extreme noise
	// If localMaxDens is very small, we might be looking at nothing, so keep a safe lower bound.
	safeMaxDens := localMaxDens
	if safeMaxDens < 0.00001 {
		safeMaxDens = 0.00001
	}

	parallelLoop3D(height, func(start, end int) {
		for y := start; y < end; y++ {
			for x := 0; x < width; x++ {
				// Normalized coordinates (-1 to 1)
				u := (float64(x)/float64(width))*2.0 - 1.0
				v := (float64(y)/float64(height))*2.0 - 1.0
				v = -v // Flip Y

				// Calculate world position on the sensor plane
				// Point = Pos + u * Right * W + v * Up * H
				// We ignore 'forward' offset, assuming the sensor is exactly at Pos.
				offset := add(mul(right, u*halfWidth), mul(up, v*halfHeight))
				worldPos := add(cam.Pos, offset)

				// Sample Grid
				gx := int(worldPos[0] / g.Resolution)
				gy := int(worldPos[1] / g.Resolution)
				gz := int(worldPos[2] / g.Resolution)

				pixelColor := color.RGBA{0, 0, 0, 255}

				if gx >= 0 && gx < g.Width && gy >= 0 && gy < g.Height && gz >= 0 && gz < g.Depth {
					// Sample Wave Function OR Accumulated Intensity
					dens := s.AccumulatedIntensity[gx][gy][gz]
					if dens == 0 {
						dens = AbsSq(s.WaveFunction[gx][gy][gz])
					}

					// Visualization
					val := dens / safeMaxDens
					if val > 1.0 {
						val = 1.0
					}
					if val > 1.0 {
						val = 1.0
					}

					// Intensity map (Blue/White glow)
					intensity := uint8(val * 255)

					pixelColor = color.RGBA{0, intensity, intensity, 255}

					// Optional: Show walls if we are inside one?
					// This acts like a cross-section scanner.
					mat := g.Materials[gx][gy][gz]
					if mat == Wall || mat == Mirror {
						pixelColor = color.RGBA{100, 0, 0, 255} // Red for walls
					} else if mat == AbsorbingWall {
						pixelColor = color.RGBA{50, 50, 50, 255} // Dark Grey for absorbing walls
					}
				}

				// Overlay Circle
				if overlayDiameter > 0 {
					// Calculate distance from center in pixels
					centerX := float64(width) / 2.0
					centerY := float64(height) / 2.0
					dx := float64(x) - centerX
					dy := float64(y) - centerY
					distPixels := math.Sqrt(dx*dx + dy*dy)

					// Convert physical diameter to pixels
					// Sensor width corresponds to 'width' pixels
					// So scale = width / sensorSize
					scale := float64(width) / sensorSize
					radiusPixels := (overlayDiameter / 2.0) * scale

					// Circle thickness in pixels
					thickness := 1.5

					if math.Abs(distPixels-radiusPixels) < thickness {
						// Draw red overlay
						pixelColor = color.RGBA{255, 50, 50, 255}
					}
				}

				img.Set(x, y, pixelColor)
			}
		}
	})

	f, err := os.Create(filename)
	if err != nil {
		return err
	}
	defer f.Close()

	return png.Encode(f, img)
}

// Vector math helpers
func sub(a, b [3]float64) [3]float64         { return [3]float64{a[0] - b[0], a[1] - b[1], a[2] - b[2]} }
func add(a, b [3]float64) [3]float64         { return [3]float64{a[0] + b[0], a[1] + b[1], a[2] + b[2]} }
func mul(a [3]float64, s float64) [3]float64 { return [3]float64{a[0] * s, a[1] * s, a[2] * s} }
func cross(a, b [3]float64) [3]float64 {
	return [3]float64{
		a[1]*b[2] - a[2]*b[1],
		a[2]*b[0] - a[0]*b[2],
		a[0]*b[1] - a[1]*b[0],
	}
}
func dot(a, b [3]float64) float64 { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }
func normalize(a [3]float64) [3]float64 {
	l := math.Sqrt(dot(a, a))
	if l == 0 {
		return [3]float64{0, 0, 0}
	}
	return mul(a, 1.0/l)
}
