package simulation

import (
	"fmt"
	"image"
	"image/color/palette"
	"image/draw"
	"image/gif"
	"image/png"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// GenerateGIF creates a GIF from all PNG files in the specified directory.
// It sorts the files numerically by frame number.
func GenerateGIF(dir string, filename string) error {
	files, err := os.ReadDir(dir)
	if err != nil {
		return err
	}

	var framePaths []string
	for _, f := range files {
		if strings.HasSuffix(f.Name(), ".png") {
			framePaths = append(framePaths, filepath.Join(dir, f.Name()))
		}
	}

	// Sort numerically
	sort.Slice(framePaths, func(i, j int) bool {
		return getFrameNum(framePaths[i]) < getFrameNum(framePaths[j])
	})

	if len(framePaths) == 0 {
		return fmt.Errorf("no PNG files found in %s", dir)
	}

	fmt.Printf("Found %d frames. Creating GIF...\n", len(framePaths))

	outGif := &gif.GIF{}

	for i, path := range framePaths {
		f, err := os.Open(path)
		if err != nil {
			fmt.Printf("Warning: Could not open %s: %v\n", path, err)
			continue
		}

		img, err := png.Decode(f)
		f.Close()
		if err != nil {
			fmt.Printf("Warning: Could not decode %s: %v\n", path, err)
			continue
		}

		bounds := img.Bounds()
		// Use Plan9 palette
		paletted := image.NewPaletted(bounds, palette.Plan9)
		draw.Draw(paletted, bounds, img, image.Point{}, draw.Src)

		outGif.Image = append(outGif.Image, paletted)
		outGif.Delay = append(outGif.Delay, 1) // 10ms = 100fps

		if i%10 == 0 {
			fmt.Printf("\rProcessing frame %d/%d", i, len(framePaths))
		}
	}
	fmt.Println("\nWriting GIF...")

	var outPath string
	if filepath.IsAbs(filename) || strings.Contains(filename, string(os.PathSeparator)) || strings.Contains(filename, "/") {
		outPath = filename
	} else {
		outPath = filepath.Join(dir, filename)
	}

	outFile, err := os.Create(outPath)
	if err != nil {
		return err
	}
	defer outFile.Close()

	err = gif.EncodeAll(outFile, outGif)
	if err != nil {
		return err
	}

	fmt.Printf("GIF saved to: %s\n", outPath)
	return nil
}

func getFrameNum(path string) int {
	base := filepath.Base(path)
	parts := strings.Split(base, "_")
	if len(parts) < 2 {
		return 0
	}
	lastPart := parts[len(parts)-1]
	numStr := strings.TrimSuffix(lastPart, ".png")
	n, _ := strconv.Atoi(numStr)
	return n
}
