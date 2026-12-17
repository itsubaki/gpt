package checkpoint

import (
	"fmt"
	"os"
	"path/filepath"
)

// Validate checks that the checkpoint path is separate from the supplied
// input and output paths. The files may be new, but their directories must exist.
func Validate(checkpoint string, paths ...string) error {
	info, name, err := fileIdentity(checkpoint)
	if err != nil {
		return err
	}

	for _, path := range paths {
		other, base, err := fileIdentity(path)
		if err != nil {
			return err
		}

		if name == base && os.SameFile(info, other) {
			return fmt.Errorf("checkpoint path %q conflicts with %q", checkpoint, path)
		}
	}

	return nil
}

// For a new output, identify the parent directory and the name to create.
func fileIdentity(path string) (os.FileInfo, string, error) {
	info, err := os.Stat(path)
	if !os.IsNotExist(err) {
		return info, "", err
	}

	// A dangling symlink could point to another output once it is created.
	if _, err := os.Lstat(path); err == nil {
		return nil, "", fmt.Errorf("broken symlink: %s", path)
	}

	dir, name := filepath.Split(path)
	if dir == "" {
		dir = "."
	}

	parent, err := os.Stat(dir)
	return parent, name, err
}
