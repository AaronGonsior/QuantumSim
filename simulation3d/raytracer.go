package simulation3d

import (
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
)

// RenderRaytraceScene renders the static scene geometry using ray casting.
// This visualizes the materials in the grid (Walls, Mirrors, etc.).
func RenderRaytraceScene(g *Grid3D, cam Camera, width, height int, filename string, sourcePos [3]float64) error {
	img := image.NewRGBA(image.Rect(0, 0, width, height))

	// Camera vectors
	forward := sub(cam.Target, cam.Pos)
	forward = normalize(forward)

	right := cross(forward, cam.Up)
	right = normalize(right)

	up := cross(right, forward)
	up = normalize(up)

	// Field of view setup
	fov := 60.0 * math.Pi / 180.0
	aspect := float64(width) / float64(height)
	halfWidth := math.Tan(fov / 2.0)
	halfHeight := halfWidth / aspect

	parallelLoop3D(height, func(start, end int) {
		for y := start; y < end; y++ {
			for x := 0; x < width; x++ {
				// Normalized device coordinates
				u := (float64(x)/float64(width))*2.0 - 1.0
				v := (float64(y)/float64(height))*2.0 - 1.0
				v = -v

				offset := add(mul(right, u*halfWidth), mul(up, v*halfHeight))
				rayDir := add(forward, offset)
				rayDir = normalize(rayDir)
				rayPos := cam.Pos

				stepSize := g.Resolution * 0.2
				maxDist := 1000.0 // Increased for larger scene

				hit := false
				var hitMat MaterialType3D
				hitDist := 0.0
				var hitPos [3]float64
				var normal [3]float64

				// Initialize prev voxel indices
				prevGx := int(rayPos[0] / g.Resolution)
				prevGy := int(rayPos[1] / g.Resolution)
				prevGz := int(rayPos[2] / g.Resolution)

				dist := 0.0
				for dist < maxDist {
					p := add(rayPos, mul(rayDir, dist))

					// Check for Light Source (Sphere around sourcePos)
					sRad := 3.0 // Slightly larger to be visible
					sDistVec := sub(p, sourcePos)
					if dot(sDistVec, sDistVec) < sRad*sRad {
						hit = true
						hitMat = MaterialType3D(999) // Special ID for Light
						hitDist = dist
						hitPos = p
						normal = normalize(sDistVec)
						break
					}

					// Grid coordinates
					gx := int(p[0] / g.Resolution)
					gy := int(p[1] / g.Resolution)
					gz := int(p[2] / g.Resolution)

					// Check grid hit
					if gx >= 0 && gx < g.Width && gy >= 0 && gy < g.Height && gz >= 0 && gz < g.Depth {
						mat := g.Materials[gx][gy][gz]
						if mat != Vacuum {
							hit = true
							hitMat = mat
							hitDist = dist
							hitPos = p

							// Calculate Normal based on face entry
							normal = [3]float64{0, 0, 0}
							// Prioritize the axis that changed
							if gx != prevGx {
								normal[0] = float64(prevGx - gx)
							} else if gy != prevGy {
								normal[1] = float64(prevGy - gy)
							} else if gz != prevGz {
								normal[2] = float64(prevGz - gz)
							} else {
								// Fallback (inside or corner case)
								normal = mul(rayDir, -1)
							}
							normal = normalize(normal)
							break
						}
					}

					prevGx, prevGy, prevGz = gx, gy, gz
					dist += stepSize
				}

				col := color.RGBA{10, 10, 20, 255} // Dark background

				if hit {
					var r, g_col, b uint8
					isEmissive := false

					switch hitMat {
					case Wall:
						r, g_col, b = 200, 50, 50 // Red
					case AbsorbingWall:
						r, g_col, b = 120, 120, 120 // Light Grey
					case Mirror:
						r, g_col, b = 220, 220, 220 // White/Silver
					case Glass:
						r, g_col, b = 100, 200, 250 // Blue
					case MaterialType3D(999):
						r, g_col, b = 255, 255, 0 // Yellow
						isEmissive = true
					default:
						r, g_col, b = 255, 0, 255 // Magenta
					}

					// Lighting
					if !isEmissive {
						// Light Direction
						lightDir := sub(sourcePos, hitPos)
						lightDir = normalize(lightDir)

						// Diffuse
						diffuse := dot(normal, lightDir)
						if diffuse < 0.2 {
							diffuse = 0.2 // Ambient
						}

						// Simple fake specular for Mirror
						if hitMat == Mirror {
							// Reflect rayDir around normal
							// R = I - 2(N.I)N
							rayDotN := dot(rayDir, normal)
							refl := sub(rayDir, mul(normal, 2.0*rayDotN))
							spec := dot(refl, lightDir)
							if spec > 0 {
								spec = math.Pow(spec, 10) // Shininess
								diffuse += spec * 0.8
							}
						}

						r = uint8(math.Min(255, float64(r)*diffuse))
						g_col = uint8(math.Min(255, float64(g_col)*diffuse))
						b = uint8(math.Min(255, float64(b)*diffuse))
					}

					// Fog
					// Only apply mild fog to keep scene visible
					fogDist := 800.0
					fogFactor := 1.0 - (hitDist / fogDist)
					if fogFactor < 0.0 {
						fogFactor = 0.0
					}
					if isEmissive {
						fogFactor = 1.0
					}

					r = uint8(float64(r) * fogFactor)
					g_col = uint8(float64(g_col) * fogFactor)
					b = uint8(float64(b) * fogFactor)

					col = color.RGBA{r, g_col, b, 255}
				}

				img.Set(x, y, col)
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

// RenderExpectedOutline creates a simplified image showing the expected sphere outline on the sensor
func RenderExpectedOutline(width, height int, sensorSize, projectedDiameter float64, filename string) error {
	img := image.NewRGBA(image.Rect(0, 0, width, height))

	// Background color (Dark Blue/Black like the simulation output)
	bgCol := color.RGBA{0, 0, 30, 255}

	// Sphere color (White/Bright like the reflection)
	sphereCol := color.RGBA{255, 255, 255, 255}

	// Outline color (Red for visibility)
	outlineCol := color.RGBA{255, 50, 50, 255}

	centerX := float64(width) / 2.0
	centerY := float64(height) / 2.0

	// Scale factor to map physical sensor size to image pixels
	// The simulation output maps the physical sensor width (sensorSize) to 'width' pixels
	pixelsPerUnit := float64(width) / sensorSize

	projectedRadiusPixels := (projectedDiameter / 2.0) * pixelsPerUnit

	// Loop over all pixels
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			dx := float64(x) - centerX
			dy := float64(y) - centerY
			dist := math.Sqrt(dx*dx + dy*dy)

			if math.Abs(dist-projectedRadiusPixels) < 1.5 {
				// Draw Outline (1.5px thickness)
				img.Set(x, y, outlineCol)
			} else if dist < projectedRadiusPixels {
				// Inside Sphere
				img.Set(x, y, sphereCol)
			} else {
				// Background
				img.Set(x, y, bgCol)
			}
		}
	}

	f, err := os.Create(filename)
	if err != nil {
		return err
	}
	defer f.Close()

	return png.Encode(f, img)
}
