package checkpoint_test

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/itsubaki/autograd/optimizer"
	"github.com/itsubaki/gpt/checkpoint"
	"github.com/itsubaki/gpt/dataloader"
	"github.com/itsubaki/gpt/model"
)

func ExampleCheckpoint_Save() {
	dir, err := os.MkdirTemp("", "checkpoint")
	if err != nil {
		panic(err)
	}
	defer func() { _ = os.RemoveAll(dir) }()

	path := filepath.Join(dir, "run.gob")
	tokens := []int{0, 1, 2, 3, 4, 5}
	run := &checkpoint.Checkpoint{
		Model: model.NewGPT(6, 2, 8, 2, 1, 10000),
		Optimizer: &optimizer.AdamW{
			Alpha: 0.001,
			Beta1: 0.9,
			Beta2: 0.999,
		},
		Loader: &dataloader.DataLoader{
			BatchSize: 2,
			Dataset:   dataloader.NewTokenDataset(tokens, 2),
			Shuffle:   true,
		},
		Clip:    1,
		MinLoss: 1,
	}

	if err := run.Save(path); err != nil {
		panic(err)
	}

	resumed, err := checkpoint.Load(path, tokens)
	if err != nil {
		panic(err)
	}

	fmt.Println(resumed.Model.VocabSize, resumed.Optimizer.Alpha, resumed.Loader.BatchSize)

	// Output:
	// 6 0.001 2
}

func TestLoad_invalid(t *testing.T) {
	tokens := []int{0, 1, 2, 3, 4, 5}
	run := &checkpoint.Checkpoint{
		Model:     model.NewGPT(6, 2, 8, 2, 1, 10000),
		Optimizer: new(optimizer.AdamW),
		Loader: &dataloader.DataLoader{
			BatchSize: 2,
			Dataset:   dataloader.NewTokenDataset(tokens, 2),
		},
	}

	path := filepath.Join(t.TempDir(), "run.gob")
	if err := run.Save(path); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name   string
		tokens []int
		want   string
	}{
		{
			name:   "shorterDataset",
			tokens: tokens[1:],
			want:   "dataset dimensions differ from checkpoint",
		},
		{
			name:   "longerDataset",
			tokens: append(tokens, 0),
			want:   "dataset dimensions differ from checkpoint",
		},
	}

	for _, c := range cases {
		if _, err := checkpoint.Load(path, c.tokens); err == nil || err.Error() != c.want {
			t.Errorf("%s: got %v, want %s", c.name, err, c.want)
		}
	}
}
