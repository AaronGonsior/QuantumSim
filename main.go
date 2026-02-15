package main

import (
	"fmt"
	"go-quantum-sim/simulation"
	"go-quantum-sim/simulation3d"
	"math"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

func main() {
	rand.Seed(time.Now().UnixNano())
	fmt.Println("Select simulation mode:")
	fmt.Println("1. 2D Simulation")
	fmt.Println("   1 1 = Original (Mirror + Lens + Double Slit)")
	fmt.Println("   1 2 = Pinhole Camera (2D version of 3D scene)")
	fmt.Println("2. 3D Simulation (Pinhole Camera)")

	// For now, hardcode to 3D for testing, or read arg
	mode := "2"
	scene := "1"
	if len(os.Args) > 1 {
		mode = os.Args[1]
	}
	if len(os.Args) > 2 {
		scene = os.Args[2]
	}

	if mode == "gif" {
		generateRecentGIFs()
		return
	}

	if mode == "1" {
		if scene == "2" {
			run2DPinhole()
		} else {
			run2D()
		}
	} else {
		run3D()
	}
}

// generateRecentGIFs finds output folders created in the last 48h and makes GIFs
func generateRecentGIFs() {
	outDir := "out"
	entries, err := os.ReadDir(outDir)
	if err != nil {
		fmt.Printf("Error reading out directory: %v\n", err)
		return
	}

	cutoff := time.Now().Add(-48 * time.Hour)
	fmt.Println("Scanning for recent output folders (last 48h)...")

	for _, e := range entries {
		if !e.IsDir() {
			continue
		}

		info, err := e.Info()
		if err != nil {
			continue
		}

		if info.ModTime().After(cutoff) {
			dirName := e.Name()
			fullPath := filepath.Join(outDir, dirName)
			fmt.Printf("Processing: %s\n", dirName)

			// Check structure: does it have overview/sensor subfolders?
			// or is it a flat structure (old 2D)?

			// Check for "overview" folder
			overviewPath := filepath.Join(fullPath, "overview")
			overviewGifPath := filepath.Join(fullPath, "simulation_overview.gif")
			if _, err := os.Stat(overviewPath); err == nil {
				if _, err := os.Stat(overviewGifPath); err == nil {
					fmt.Println("  - Skipping overview (GIF exists)")
				} else {
					fmt.Println("  - Found overview folder, generating GIF...")
					err := simulation.GenerateGIF(overviewPath, overviewGifPath)
					if err != nil {
						fmt.Printf("    Error: %v\n", err)
					}
				}
			}

			// Check for "sensor" folder
			sensorPath := filepath.Join(fullPath, "sensor")
			sensorGifPath := filepath.Join(fullPath, "simulation_sensor.gif")
			if _, err := os.Stat(sensorPath); err == nil {
				if _, err := os.Stat(sensorGifPath); err == nil {
					fmt.Println("  - Skipping sensor (GIF exists)")
				} else {
					fmt.Println("  - Found sensor folder, generating GIF...")
					err := simulation.GenerateGIF(sensorPath, sensorGifPath)
					if err != nil {
						fmt.Printf("    Error: %v\n", err)
					}
				}
			}

			// Check for "quantum/pure" (3D structure)
			purePath := filepath.Join(fullPath, "quantum", "pure")
			pureGifPath := filepath.Join(fullPath, "simulation_pure.gif")
			if _, err := os.Stat(purePath); err == nil {
				if _, err := os.Stat(pureGifPath); err == nil {
					fmt.Println("  - Skipping quantum/pure (GIF exists)")
				} else {
					fmt.Println("  - Found quantum/pure folder, generating GIF...")
					err := simulation.GenerateGIF(purePath, pureGifPath)
					if err != nil {
						fmt.Printf("    Error: %v\n", err)
					}
				}
			}

			// Check for "quantum/overlay" (3D structure)
			overlayPath := filepath.Join(fullPath, "quantum", "overlay")
			overlayGifPath := filepath.Join(fullPath, "simulation_overlay.gif")
			if _, err := os.Stat(overlayPath); err == nil {
				if _, err := os.Stat(overlayGifPath); err == nil {
					fmt.Println("  - Skipping quantum/overlay (GIF exists)")
				} else {
					fmt.Println("  - Found quantum/overlay folder, generating GIF...")
					err := simulation.GenerateGIF(overlayPath, overlayGifPath)
					if err != nil {
						fmt.Printf("    Error: %v\n", err)
					}
				}
			}

			// Check for flat structure (files directly in dir)
			// Heuristic: check if directory itself contains PNGs
			files, _ := os.ReadDir(fullPath)
			hasPng := false
			for _, f := range files {
				if strings.HasSuffix(f.Name(), ".png") {
					hasPng = true
					break
				}
			}

			// Avoid regenerating if subfolders exist (unless mixed, but usually exclusive)
			_, errOverview := os.Stat(overviewPath)
			_, errPure := os.Stat(purePath)

			if hasPng && os.IsNotExist(errOverview) && os.IsNotExist(errPure) {
				flatGifPath := filepath.Join(fullPath, "simulation.gif")
				if _, err := os.Stat(flatGifPath); err == nil {
					fmt.Println("  - Skipping flat structure (GIF exists)")
				} else {
					fmt.Println("  - Found flat PNGs, generating GIF...")
					err := simulation.GenerateGIF(fullPath, flatGifPath)
					if err != nil {
						fmt.Printf("    Error: %v\n", err)
					}
				}
			}
		}
	}
	fmt.Println("Done.")
}

func run3D() {
	// 3D Params - Only change these to scale the simulation
	sizeFactor := 4
	dt := 0.12
	steps := 10000
	saveInterval := 100
	photonVelocity := true

	// GPU TOGGLE
	useGPU := false

	if useGPU {
		fmt.Println("Launching GPU Simulation (Python/Taichi)...")
		cmd := exec.Command("python", "gpu_sim.py")
		cmd.Stdout = os.Stdout
		cmd.Stderr = os.Stderr
		err := cmd.Run()
		if err != nil {
			fmt.Printf("GPU Simulation failed: %v\n", err)
		}
		return
	}

	width := int(250 * sizeFactor)
	height := int(120 * sizeFactor)
	depth := int(120 * sizeFactor)
	resolution := 1.0

	// Derived values for positioning (all positions relative to grid dimensions)
	W := float64(width)
	H := float64(height)
	D := float64(depth)

	grid := simulation3d.NewGrid3D(width, height, depth, resolution)

	// Setup Scene: Room with walls
	fmt.Println("Setting up 3D Scene with Sphere and Pinhole Camera...")

	// ============================================================
	// SPHERE (Object to photograph)
	// ============================================================
	// Radius: Increased to ~16% of height to be clearly visible
	sphereX := int(0.5 * W)
	sphereY := int(0.50 * H)
	sphereZ := int(0.50 * D)
	sphereRadius := 0.12 * H

	// ROUGH SPHERE IMPLEMENTATION
	// Reverted to Smooth Sphere as requested.
	// Note: A smooth mirror reflects specularly. To be visible, the geometry must allow
	// the reflection to hit the camera.
	fmt.Println("Creating Smooth Sphere...")
	grid.SetSphereObject(sphereX, sphereY, sphereZ, sphereRadius, simulation3d.Mirror, 10.0)

	// ============================================================
	// PINHOLE CAMERA BOX
	// ============================================================
	// Camera spans from ~4% to ~21% of width in X
	// Centered in Y and Z, box size ~38% of height/depth
	camFrontX := int(0.21 * W) // Front face (with pinhole)
	camBackX := int(0.044 * W) // Back face (sensor plane)
	camBoxHalfSize := 0.19 * H // Half the box size in Y/Z

	camY1 := int(0.5*H - camBoxHalfSize)
	camY2 := int(0.5*H + camBoxHalfSize)
	camZ1 := int(0.5*D - camBoxHalfSize)
	camZ2 := int(0.5*D + camBoxHalfSize)

	// Pinhole center (center of Y/Z)
	pinholeY := int(0.50 * H)
	pinholeZ := int(0.50 * D)
	// Increased radius to ~4.5% of H for optimal diffraction limit at lower frequencies
	// Optimal size ~sqrt(f*lambda). f~30, lambda~4. sqrt(120)~11. Diameter 11 -> Radius 5.5.
	pinholeRadius := 0.02 * H

	// Define Wall Thickness for Quantum Tunneling Prevention
	wallThickness := 5

	// Inner Box Boundaries (Preserving original camera volume)
	innerBackX := camBackX + 1
	innerFrontX := camFrontX
	innerY1 := camY1 + 1
	innerY2 := camY2 - 1
	innerZ1 := camZ1 + 1
	innerZ2 := camZ2 - 1

	// Outer Box Boundaries (Expanded walls)
	outerBackX := innerBackX - wallThickness
	outerFrontX := innerFrontX + wallThickness
	outerY1 := innerY1 - wallThickness
	outerY2 := innerY2 + wallThickness
	outerZ1 := innerZ1 - wallThickness
	outerZ2 := innerZ2 + wallThickness

	// Front wall (with pinhole)
	// Covers full Y/Z face
	grid.SetBoxObject(innerFrontX, outerY1, outerZ1, outerFrontX, outerY2, outerZ2, simulation3d.AbsorbingWall, 10.0)

	// Drill the pinhole (through the thickened wall)
	// Length needs to be > wallThickness
	grid.SetCylinderObject(innerFrontX, pinholeY, pinholeZ, pinholeRadius, wallThickness+2, simulation3d.Vacuum, 0.0)

	// ============================================================
	// LENS HOOD (Protector around pinhole)
	// ============================================================
	hoodLength := int(0.039 * W) // ~4% of width
	hoodOuterRadius := 0.09 * H  // Increased to clear new pinhole size
	hoodInnerRadius := 0.06 * H  // Increased to clear new pinhole size (Radius 7.2 > Pinhole 5.0)

	// Hood attached to the FRONT of the new thick wall
	hoodStartX := outerFrontX
	// Solid cylinder (Absorbing)
	grid.SetCylinderObject(hoodStartX, pinholeY, pinholeZ, hoodOuterRadius, hoodLength, simulation3d.AbsorbingWall, 10.0)
	// Drill out center (Vacuum)
	grid.SetCylinderObject(hoodStartX, pinholeY, pinholeZ, hoodInnerRadius, hoodLength, simulation3d.Vacuum, 0.0)

	// Back Wall (Sensor plate)
	// Covers full Y/Z face
	grid.SetBoxObject(outerBackX, outerY1, outerZ1, innerBackX, outerY2, outerZ2, simulation3d.AbsorbingWall, 10.0)

	// Side Walls
	// Fill the gap between Front and Back walls
	// Bottom
	grid.SetBoxObject(outerBackX, outerY1, outerZ1, outerFrontX, innerY1, outerZ2, simulation3d.AbsorbingWall, 10.0)
	// Top
	grid.SetBoxObject(outerBackX, innerY2, outerZ1, outerFrontX, outerY2, outerZ2, simulation3d.AbsorbingWall, 10.0)
	// Left
	grid.SetBoxObject(outerBackX, outerY1, outerZ1, outerFrontX, outerY2, innerZ1, simulation3d.AbsorbingWall, 10.0)
	// Right
	grid.SetBoxObject(outerBackX, outerY1, innerZ2, outerFrontX, outerY2, outerZ2, simulation3d.AbsorbingWall, 10.0)

	// ============================================================
	// LIGHT SOURCE
	// ============================================================
	// Position: Moved forward to x=65 to better illuminate the sphere face
	// and reduce glare/diffraction on the camera front.
	sourceX := float64(outerFrontX) * 0.95
	sourceY := 0.875 * H
	sourceZ := 0.625 * D

	state := simulation3d.NewState3D(grid)

	// Wave packet parameters (relative to grid size)
	//sigma := 0.025 * H // ~2.5% of height
	//freq := 25.0       // Lower frequency to prevent aliasing on 1.0 grid

	//fmt.Println("Initializing 3D Radial Source...")
	//simulation3d.InitializeRadialSource3D(state, grid, sourceX, sourceY, sourceZ, sigma, freq)

	// ============================================================
	// SENSOR VISUALIZATION CAMERA
	// ============================================================
	// Sensor plane is just inside the back wall (camBackX is wall, camBackX+1 is vacuum)
	// Light travels from Source (High X) -> Pinhole -> Sensor (Low X)
	// We place the sensor at camBackX + 1, facing Positive X (towards pinhole)
	sensorPlaneX := float64(camBackX + 1)
	sensorCenterY := 0.50 * H
	sensorCenterZ := 0.50 * D

	// Sensor size for rendering (matches inner box dimensions, 87% to stay inside walls)
	sensorSize := 2.0 * camBoxHalfSize * 0.87

	fmt.Printf("Camera Setup Check:\n")
	fmt.Printf("  Back Wall (Absorbing): x=%d\n", camBackX)
	fmt.Printf("  Sensor Plane (Vacuum): x=%.1f\n", sensorPlaneX)
	fmt.Printf("  Front Wall (Pinhole):  x=%d\n", camFrontX)
	fmt.Printf("  Hood Start:            x=%d\n", camFrontX+1)
	fmt.Printf("  Light Source:          x=%.1f\n", sourceX)

	// Calculate Geometric Magnification
	// u = object distance (Sphere Center to Pinhole)
	// v = image distance (Pinhole to Sensor)
	u := float64(sphereX - camFrontX)
	v := float64(camFrontX - (camBackX + 1))
	magnification := v / u

	// Projected Sphere Size (Diameter)
	sphereDiameter := 2.0 * sphereRadius
	projectedDiameter := sphereDiameter * magnification

	// Sensor Coverage Percentage (approximate based on area)
	// Assuming sensor is a square of side length sensorSize
	// Projected Image Area = Pi * (d/2)^2
	// Sensor Area = sensorSize^2
	projectedArea := math.Pi * (projectedDiameter / 2.0) * (projectedDiameter / 2.0)
	sensorArea := sensorSize * sensorSize
	coveragePercent := (projectedArea / sensorArea) * 100.0

	fmt.Printf("\nGeometric Calculation:\n")
	fmt.Printf("  Object Dist (u): %.1f\n", u)
	fmt.Printf("  Image Dist (v):  %.1f\n", v)
	fmt.Printf("  Magnification:   %.3f\n", magnification)
	fmt.Printf("  Projected Size:  %.1f pixels (Diameter)\n", projectedDiameter)
	fmt.Printf("  Sensor Size:     %.1f pixels (Width)\n", sensorSize)
	fmt.Printf("  Sensor Coverage: %.1f%% (Area)\n\n", coveragePercent)

	visCam := simulation3d.Camera{
		Pos:        [3]float64{sensorPlaneX, sensorCenterY, sensorCenterZ},
		Target:     [3]float64{sensorPlaneX + 1, sensorCenterY, sensorCenterZ},
		Up:         [3]float64{0, 1, 0},
		SensorSize: sensorSize,
	}

	timestamp := time.Now().Format("20060102_150405")
	baseOutDir := fmt.Sprintf("out/%s_3d_pinhole", timestamp)
	quantumDir := fmt.Sprintf("%s/quantum", baseOutDir)
	quantumPureDir := fmt.Sprintf("%s/pure", quantumDir)
	quantumOverlayDir := fmt.Sprintf("%s/overlay", quantumDir)
	raytracingDir := fmt.Sprintf("%s/raytracing", baseOutDir)

	os.MkdirAll(quantumPureDir, 0755)
	os.MkdirAll(quantumOverlayDir, 0755)
	os.MkdirAll(raytracingDir, 0755)

	// ============================================================
	// RAYTRACING SCENE CAMERA
	// ============================================================
	// Position: ~83% along X, ~108% in Y and Z (slightly outside grid for overview)
	// Looking towards: ~22% along X, centered in Y/Z
	fmt.Println("Generating Raytraced Scene Overview...")
	sceneCam := simulation3d.Camera{
		Pos:    [3]float64{0.83 * W, 1.08 * H, 1.08 * D},
		Target: [3]float64{0.22 * W, 0.50 * H, 0.50 * D},
		Up:     [3]float64{0, 1, 0},
	}
	err := simulation3d.RenderRaytraceScene(grid, sceneCam, 800, 600, fmt.Sprintf("%s/scene_overview.png", raytracingDir), [3]float64{sourceX, sourceY, sourceZ})
	if err != nil {
		fmt.Printf("Error raytracing scene: %v\n", err)
	}

	// Generate Expected Outline Image
	fmt.Println("Generating Expected Sensor Outline...")
	err = simulation3d.RenderExpectedOutline(width, width, sensorSize, projectedDiameter, fmt.Sprintf("%s/expected_outline.png", raytracingDir))
	if err != nil {
		fmt.Printf("Error rendering expected outline: %v\n", err)
	}

	fmt.Printf("Starting 3D simulation (%d steps)...\n", steps)
	fmt.Printf("Grid: %dx%dx%d, Sensor size: %.1f\n", width, height, depth, sensorSize)

	// Control flag for photon velocity mode
	startTime := time.Now()

	for i := 0; i < steps; i++ {
		// Inject Incoherent Source Energy (Continuous)
		// Multiple frequencies per step for better incoherence averaging
		sigma := 0.025 * H // ~2.5% of height
		averagingPhotons := 10
		for j := 0; j < averagingPhotons; j++ {
			freq := rand.Float64()*0.4 + 1.8 // Range: 1.8 to 2.2

			if photonVelocity {
				// Random Direction
				theta := rand.Float64() * 2.0 * math.Pi // 0 to 2pi
				phi := rand.Float64() * math.Pi         // 0 to pi

				// Spherical to Cartesian momentum vector
				// |k| = freq
				kx := freq * math.Sin(phi) * math.Cos(theta)
				ky := freq * math.Sin(phi) * math.Sin(theta)
				kz := freq * math.Cos(phi)

				simulation3d.AddGaussianPulse3D(state, grid, sourceX, sourceY, sourceZ, sigma, kx, ky, kz)
			} else {
				simulation3d.AddIncoherentRadialSource3D(state, grid, sourceX, sourceY, sourceZ, sigma, freq)
			}
		}

		// Accumulate Intensity (Integration)
		simulation3d.AccumulateIntensity(state)

		// Update progress in console
		if i%10 == 0 && i > 0 { // Update every 10 steps to reduce overhead but keep it smooth
			elapsed := time.Since(startTime)
			avgStepDuration := elapsed / time.Duration(i)
			remainingSteps := steps - i
			eta := avgStepDuration * time.Duration(remainingSteps)
			fmt.Printf("\rStep: %d / %d | ETA: %s   ", i, steps, formatDuration(eta))
		}

		if i%saveInterval == 0 {

			// Pure Output (No Overlay)
			filenamePure := fmt.Sprintf("%s/frame_%06d.png", quantumPureDir, i)
			err := simulation3d.RenderSensorPlane(state, grid, visCam, width, width, filenamePure, 0.0)
			if err != nil {
				fmt.Println(err)
			}

			// Overlay Output
			filenameOverlay := fmt.Sprintf("%s/frame_%06d.png", quantumOverlayDir, i)
			err = simulation3d.RenderSensorPlane(state, grid, visCam, width, width, filenameOverlay, projectedDiameter)
			if err != nil {
				fmt.Println(err)
			}
		}

		simulation3d.EvolveRK4_3D(state, grid, dt)
	}

	fmt.Println("Simulation complete.")
	fmt.Println("Generating GIF...")
	err = simulation.GenerateGIF(quantumPureDir, "../simulation_3d_pinhole_pure.gif")
	if err != nil {
		fmt.Println(err)
	}
	err = simulation.GenerateGIF(quantumOverlayDir, "../simulation_3d_pinhole_overlay.gif")
	if err != nil {
		fmt.Println(err)
	}
}

func formatDuration(d time.Duration) string {
	d = d.Round(time.Second)
	h := d / time.Hour
	d -= h * time.Hour
	m := d / time.Minute
	d -= m * time.Minute
	s := d / time.Second
	if h > 0 {
		return fmt.Sprintf("%dh%dm%ds", h, m, s)
	}
	if m > 0 {
		return fmt.Sprintf("%dm%ds", m, s)
	}
	return fmt.Sprintf("%ds", s)
}

func run2D() {
	// Simulation parameters
	width := 600 // Extended grid from 400 to 600
	height := 300
	resolution := 0.5

	// Initialize Grid
	grid := simulation.NewGrid(width, height, resolution)

	// Define positions
	mirrorVertexX := 10
	lensCenterX := 300

	// Distance between Mirror Vertex and Lens Center (in pixels)
	//distMirrorLensPixels := float64(lensCenterX - mirrorVertexX)
	// Physical distance = pixels * resolution
	//distMirrorLensPhysical := distMirrorLensPixels * resolution

	// Set Focal Length to 90% of the distance
	mirrorFocalLength := 180.0 //0.9 * distMirrorLensPhysical

	// Add materials

	// Parabolic Mirror at the far left
	fmt.Println("Adding Parabolic Mirror...")
	fmt.Printf("Mirror Vertex: x=%d, Focal Length: %.2f (Physical)\n", mirrorVertexX, mirrorFocalLength)

	grid.SetParabolicMirror(mirrorVertexX, mirrorFocalLength, simulation.Mirror, 20.0)

	// Wall with a slit at the far right
	wallX := 350
	wallWidth := 10
	gapSize := 10
	slitDistance := 15 // Distance from center to center of slit

	// Glass Lens in the center
	fmt.Println("Adding Glass Lens...")

	// Calculate Lens Width to focus on the slit
	lensHeight := 50.0
	b := lensHeight / 2.0
	focalDistPixels := float64(wallX - lensCenterX) // Distance to slit

	// Physics constants for the simulation
	k := 2.0
	energy := k * k / 2.0
	potentialGlass := -1.5
	n := 0.0
	if 1.0-potentialGlass/energy >= 0 {
		n = 1.3228 // approx sqrt(1.75)
	} else {
		n = 1.5 // Fallback
	}

	rPixels := 2.0 * focalDistPixels * (n - 1.0)

	// Width of ellipse
	halfWidth := (b * b) / rPixels
	lensWidth := int(2.0 * halfWidth)

	fmt.Printf("Calculated Lens Width: %d pixels for Focal Length: %.1f pixels\n", lensWidth, focalDistPixels)

	grid.SetLensObject(lensCenterX, 150, lensWidth, int(lensHeight), simulation.Glass, potentialGlass)

	fmt.Println("Adding Detector Wall with Double Slit...")
	// Center Y is 150
	centerY := 150

	// Top wall segment (from 0 to top of top slit)
	// Top slit starts at: centerY - slitDistance - gapSize/2
	grid.SetRectangularObject(wallX, 0, wallX+wallWidth, centerY-slitDistance-gapSize/2, simulation.Wall, 20.0)

	// Middle wall segment (between slits)
	// Top slit ends at: centerY - slitDistance + gapSize/2
	// Bottom slit starts at: centerY + slitDistance - gapSize/2
	grid.SetRectangularObject(wallX, centerY-slitDistance+gapSize/2, wallX+wallWidth, centerY+slitDistance-gapSize/2, simulation.Wall, 20.0)

	// Bottom wall segment (from bottom of bottom slit to end)
	// Bottom slit ends at: centerY + slitDistance + gapSize/2
	grid.SetRectangularObject(wallX, centerY+slitDistance+gapSize/2, wallX+wallWidth, height, simulation.Wall, 20.0)

	// Initialize State
	state := simulation.NewState(grid)

	// Initial Wave Packet parameters
	//x0, y0 := 80.0, float64(height/2.0) // Centered vertically (y=100 for height=200)
	sigma := 5.0
	kx, _ := 2.0, 0.0 // Moving RIGHT towards lens

	fmt.Println("Initializing Wave Packet...")
	//simulation.InitializeGaussian(state, grid, x0, y0, sigma, kx, ky)

	// Time evolution settings
	dt := 0.005
	steps := 60000        // Increased for larger grid
	saveInterval := 50    // Save every 100 steps
	photonInterval := 500 // Generate new photon every 1000 steps

	// Create output directory
	timestamp := time.Now().Format("20060102_150405")
	outDir := fmt.Sprintf("out/%s", timestamp)
	os.MkdirAll(outDir, 0755)

	fmt.Printf("Starting simulation (%d steps, dt=%f)...\n", steps, dt)
	fmt.Printf("Output directory: %s\n", outDir)

	for i := 0; i < steps; i++ {
		// Generate new photon periodically
		if i > 0 && i%photonInterval == 0 {
			// x=60 (right of mirror x=10), y centered at 150.
			// Moving RIGHT (kx).

			for j := 30.0; j <= 60.0; j += 10.0 {
				simulation.AddGaussianPulse(state, grid, 300.0/2.0, 75.0-j, sigma, -kx, 0.0, 1.0)
				simulation.AddGaussianPulse(state, grid, 300.0/2.0, 75.0+j, sigma, -kx, 0.0, 1.0)
			}
		}

		if i%saveInterval == 0 {
			filename := fmt.Sprintf("%s/frame_%06d.png", outDir, i)
			// Pass -1 for sensor coords to disable drawing it in old 2D mode
			err := simulation.SaveFrame(state, grid, filename, -1, -1, -1)
			if err != nil {
				fmt.Printf("Error saving frame: %v\n", err)
			} else {
				fmt.Printf("Saved %s\n", filename)
			}
		}

		simulation.EvolveRK4(state, grid, dt)

		// Optional: Normalize every step or so to prevent drift (though RK4 is fairly stable, it's not symplectic/unitary)
		// NOTE: We disable normalization when adding multiple photons as we want energy to accumulate/pass through
		// if i%100 == 0 {
		// 	simulation.Normalize(state)
		// }
	}

	fmt.Println("Simulation complete.")

	// Generate GIF
	fmt.Println("Generating GIF...")
	err := simulation.GenerateGIF(outDir, "simulation.gif")
	if err != nil {
		fmt.Printf("Error generating GIF: %v\n", err)
	}
}

// run2DPinhole creates a 2D version of the 3D pinhole camera scene
func run2DPinhole() {
	// ============================================================
	// PARAMETERS
	// ============================================================
	sizeFactor := 15
	dt := 0.1
	steps := 10000
	saveInterval := 100
	photonVelocity := true
	averagingPhotons := 50
	lens := false // Activate lens in pinhole

	width := 150 * sizeFactor
	height := 120 * sizeFactor
	resolution := 0.5

	W := float64(width)
	H := float64(height)

	grid := simulation.NewGrid(width, height, resolution)

	fmt.Println("Setting up 2D Pinhole Camera Scene...")

	// ============================================================
	// CIRCLE (Object to photograph) - 2D equivalent of sphere
	// ============================================================
	circleX := int(0.5 * W)
	circleY := int(0.50 * H)
	circleRadius := 0.12 * H

	fmt.Println("Creating Mirror Circle...")
	grid.SetCircleObject(circleX, circleY, circleRadius, simulation.Mirror, 10.0)

	// ============================================================
	// PINHOLE CAMERA BOX (2D cross-section)
	// ============================================================
	camFrontX := int(0.21 * W) // Front face (with pinhole/slit)
	camBackX := int(0.044 * W) // Back face (sensor line)
	camBoxHalfSize := 0.19 * H // Half the box size in Y

	camY1 := int(0.5*H - camBoxHalfSize)
	camY2 := int(0.5*H + camBoxHalfSize)

	// Pinhole/Slit center
	pinholeY := int(0.50 * H)

	// Slit width
	slitHalfWidth := int(0.0075 * H)
	if lens {
		// If using a lens, open up the aperture to let more light in (Geometric Camera)
		// Reduced diffraction, lens handles focus.
		slitHalfWidth = int(0.04 * H)
	}

	// Wall Thickness
	wallThickness := 5

	// Inner boundaries
	innerBackX := camBackX + 1
	innerFrontX := camFrontX
	innerY1 := camY1 + 1
	innerY2 := camY2 - 1

	// Outer boundaries
	outerBackX := innerBackX - wallThickness
	outerFrontX := innerFrontX + wallThickness
	outerY1 := innerY1 - wallThickness
	outerY2 := innerY2 + wallThickness

	// Front wall (with slit)
	grid.SetRectangularObject(innerFrontX, outerY1, outerFrontX, pinholeY-slitHalfWidth, simulation.AbsorbingWall, 10.0)
	grid.SetRectangularObject(innerFrontX, pinholeY+slitHalfWidth, outerFrontX, outerY2, simulation.AbsorbingWall, 10.0)

	// Back wall (sensor)
	grid.SetRectangularObject(outerBackX, outerY1, innerBackX, outerY2, simulation.AbsorbingWall, 10.0)

	// Top & Bottom walls
	grid.SetRectangularObject(outerBackX, outerY1, outerFrontX, innerY1, simulation.AbsorbingWall, 10.0)
	grid.SetRectangularObject(outerBackX, innerY2, outerFrontX, outerY2, simulation.AbsorbingWall, 10.0)

	// Tunneling Test Wall (1px thick) at Bottom Right of Scene
	// Placed far right, lower section
	tunWallX := int(float64(width) * 0.9)
	grid.SetRectangularObject(tunWallX, height-500, tunWallX+1, height, simulation.Wall, 20.0)
	fmt.Printf("Added Tunneling Wall at x=%d\n", tunWallX)

	// Optional Lens in Pinhole
	if lens {
		// Place Lens INSIDE the camera (behind pinhole/source)
		// Source is at ~0.95 * FrontWall. We put lens at ~0.90 * FrontWall?
		// Ensure it's between source and sensor.
		// FrontWall ~ 0.21W. Sensor ~ 0.04W. Source ~ 0.20W.
		// Let's place Lens at 0.15W.
		lensCenterX := int(0.15 * W)

		// Calculate Focal Length
		// u = Object Distance (Circle to Lens)
		u := float64(circleX - lensCenterX)
		// v = Image Distance (Lens to Sensor)
		v := float64(lensCenterX - (camBackX + 1))

		f := (u * v) / (u + v)

		// Lens Params (Targeting Frequency ~3.0)
		freqLens := 3.0
		kLens := freqLens
		energyLens := kLens * kLens / 2.0
		potentialGlass := -1.5

		n := math.Sqrt(1.0 - potentialGlass/energyLens)

		// R = 2 * f * (n - 1) (Symmetric Biconvex approximation)
		rPixels := 2.0 * f * (n - 1.0)

		// Lens Height - Adjusted to be thinner while keeping aperture
		lensHeight := float64(height) * 0.30
		b := lensHeight / 2.0

		// Lens Thickness (Sag)
		// If thickness is too high, it means Radius is too small (Lens too powerful).
		// We are constrained by u and v.
		// To make it thinner, we can artificially increase n (refractive index) to make it "stronger" per unit curvature.
		// This flattens the lens.
		// Standard Glass ~1.5. If we set potential deeper, effectively n increases.

		// Let's force a thinner lens by clamping thickness and adjusting curvature or just accepting geometric error for visual thinness.
		// Or, reducing aperture (height).
		// Let's reduce height slightly:
		lensHeight = float64(height) * 0.20
		b = lensHeight / 2.0

		halfWidth := (b * b) / rPixels
		lensWidth := int(2.0 * halfWidth)

		// Safety clamp: if still too thick, cap at 15% of width
		maxLensWidth := int(0.15 * W)
		if lensWidth > maxLensWidth {
			lensWidth = maxLensWidth
		}
		if lensWidth < 1 {
			lensWidth = 1
		}

		fmt.Printf("Adding Lens at x=%d: f=%.1f, R=%.1f, Width=%d, Height=%.1f\n", lensCenterX, f, rPixels, lensWidth, lensHeight)
		grid.SetLensObject(lensCenterX, pinholeY, lensWidth, int(lensHeight), simulation.Glass, potentialGlass)
	}

	// ============================================================
	// LIGHT SOURCE
	// ============================================================
	sourceX := float64(outerFrontX) * 0.95
	sourceY := 0.875 * H

	// Convert source coordinates to physical units if needed
	// AddGaussianPulse expects physical coordinates
	// BUT current logic in main sets up grid in pixels.
	// If resolution = 0.5, W=2500 (pixels), Physical Width = 1250.
	// sourceX above is calculated from pixel index outerFrontX.
	// So sourceX is a PIXEL coordinate.
	// AddGaussianPulse compares (x*res - x0).
	// So x0 MUST be physical coordinate.
	sourceXPhys := sourceX * resolution
	sourceYPhys := sourceY * resolution
	sigmaPhys := 0.025 * H * resolution

	state := simulation.NewState(grid)

	// ============================================================
	// GEOMETRIC CALCULATIONS
	// ============================================================
	sensorSize := 2.0 * camBoxHalfSize * 0.87

	u := float64(circleX - camFrontX)
	v := float64(camFrontX - (camBackX + 1))
	magnification := v / u

	circleDiameter := 2.0 * circleRadius
	projectedDiameter := circleDiameter * magnification

	fmt.Printf("\nCamera Setup Check:\n")
	fmt.Printf("  Back Wall: x=%d\n", camBackX)
	fmt.Printf("  Front Wall (Slit): x=%d\n", camFrontX)
	fmt.Printf("  Light Source: x=%.1f, y=%.1f\n", sourceX, sourceY)

	fmt.Printf("\nGeometric Calculation:\n")
	fmt.Printf("  Object Dist (u): %.1f\n", u)
	fmt.Printf("  Image Dist (v): %.1f\n", v)
	fmt.Printf("  Magnification: %.3f\n", magnification)
	fmt.Printf("  Projected Size: %.1f pixels (Diameter)\n", projectedDiameter)
	fmt.Printf("  Sensor Size: %.1f pixels\n\n", sensorSize)

	// ============================================================
	// OUTPUT DIRECTORIES
	// ============================================================
	timestamp := time.Now().Format("20060102_150405")
	baseOutDir := fmt.Sprintf("out/%s_2d_pinhole", timestamp)
	overviewDir := fmt.Sprintf("%s/overview", baseOutDir)
	sensorDir := fmt.Sprintf("%s/sensor", baseOutDir)

	os.MkdirAll(overviewDir, 0755)
	os.MkdirAll(sensorDir, 0755)

	fmt.Printf("Starting 2D Pinhole simulation (%d steps)...\n", steps)
	fmt.Printf("Grid: %dx%d\n", width, height)

	startTime := time.Now()

	for i := 0; i < steps; i++ {
		// Inject Incoherent Source Energy
		// sigma := 0.025 * H // Moved to setup for physical conversion

		for j := 0; j < averagingPhotons; j++ {
			// Higher frequency for better sharpness (requires finer grid resolution)
			freq := rand.Float64()*1.0 + 2.5 // Range: 2.5 to 3.5
			intensity := 20.0

			if photonVelocity {
				// Random 2D Direction
				theta := rand.Float64() * 2.0 * math.Pi

				// |k| = freq
				kx := freq * math.Cos(theta)
				ky := freq * math.Sin(theta)

				simulation.AddGaussianPulse(state, grid, sourceXPhys, sourceYPhys, sigmaPhys, kx, ky, intensity)
			} else {
				simulation.AddIncoherentRadialSource2D(state, grid, sourceXPhys, sourceYPhys, sigmaPhys, freq, intensity)
			}
		}

		// Accumulate Intensity
		simulation.AccumulateIntensity(state)

		// Update progress in console (using \r to overwrite line)
		if i%10 == 0 && i > 0 {
			elapsed := time.Since(startTime)
			avgStepDuration := elapsed / time.Duration(i)
			remainingSteps := steps - i
			eta := avgStepDuration * time.Duration(remainingSteps)
			fmt.Printf("\rStep: %d / %d | ETA: %s   ", i, steps, formatDuration(eta))
		}

		if i%saveInterval == 0 {

			// Let's pass the sensor geometry
			sensorX := innerBackX + 1 // Use vacuum pixel adjacent to wall
			sensorYStart := innerY1
			sensorYEnd := innerY2

			// Save Overview Frame
			filenameOverview := fmt.Sprintf("%s/frame_%06d.png", overviewDir, i)
			err := simulation.SaveFrame(state, grid, filenameOverview, sensorX, sensorYStart, sensorYEnd)
			if err != nil {
				fmt.Printf("Error saving overview frame: %v\n", err)
			}

			// Save Sensor Frame (1D expanded to 2D band)
			filenameSensor := fmt.Sprintf("%s/frame_%06d.png", sensorDir, i)

			err = simulation.SaveSensorFrame(state, sensorX, sensorYStart, sensorYEnd, 50, filenameSensor)
			if err != nil {
				fmt.Printf("Error saving sensor frame: %v\n", err)
			}
		}

		simulation.EvolveRK4(state, grid, dt)
	}

	fmt.Println("Simulation complete.")
	fmt.Println("Generating GIFs...")
	err := simulation.GenerateGIF(overviewDir, fmt.Sprintf("%s/simulation_overview.gif", baseOutDir))
	if err != nil {
		fmt.Printf("Error generating Overview GIF: %v\n", err)
	}
	err = simulation.GenerateGIF(sensorDir, fmt.Sprintf("%s/simulation_sensor.gif", baseOutDir))
	if err != nil {
		fmt.Printf("Error generating Sensor GIF: %v\n", err)
	}
}
