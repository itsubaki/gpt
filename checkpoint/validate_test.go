package checkpoint_test

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/itsubaki/gpt/checkpoint"
)

func ExampleValidate() {
	err := checkpoint.Validate("model.gob.checkpoint", "model.gob", "tokens.bin", "loss.csv")
	fmt.Println(err)

	// Output:
	// <nil>
}

func TestValidate_invalid(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)

	if err := os.WriteFile("tokens", []byte("data"), 0600); err != nil {
		t.Fatal(err)
	}

	if err := os.Link("tokens", "hardlink"); err != nil {
		t.Fatal(err)
	}

	if err := os.Symlink("tokens", "symlink"); err != nil {
		t.Fatal(err)
	}

	if err := os.Symlink(dir, "alias"); err != nil {
		t.Fatal(err)
	}

	if err := os.Symlink("model", "dangling"); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name string
		path string
	}{
		{
			name: "relativeTokens",
			path: "./tokens",
		},
		{
			name: "absoluteTokens",
			path: filepath.Join(dir, "tokens"),
		},
		{
			name: "hardLink",
			path: "hardlink",
		},
		{
			name: "symbolicLink",
			path: "symlink",
		},
		{
			name: "missingModel",
			path: "./model",
		},
		{
			name: "missingMinimum",
			path: filepath.Join(dir, "model.min"),
		},
		{
			name: "linkedDirectory",
			path: "alias/loss.csv",
		},
		{
			name: "danglingLink",
			path: "dangling",
		},
	}

	for _, c := range cases {
		if err := checkpoint.Validate(c.path, "tokens", "model", "model.min", "loss.csv"); err == nil {
			t.Errorf("%s: expected a path conflict", c.name)
		}
	}
}

func TestValidate(t *testing.T) {
	t.Chdir(t.TempDir())
	if err := os.Mkdir("runs", 0700); err != nil {
		t.Fatal(err)
	}

	if err := os.WriteFile("existing", nil, 0600); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name string
		path string
	}{
		{
			name: "default",
			path: "model.checkpoint",
		},
		{
			name: "sameNameDifferentDirectory",
			path: "runs/model",
		},
		{
			name: "resume",
			path: "existing",
		},
	}

	for _, c := range cases {
		if err := checkpoint.Validate(c.path, "tokens", "model", "model.min", "loss.csv"); err != nil {
			t.Errorf("%s: %v", c.name, err)
		}
	}
}
