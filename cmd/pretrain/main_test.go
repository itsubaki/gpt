package main_test

import (
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/itsubaki/autograd/optimizer"
	"github.com/itsubaki/gpt/checkpoint"
	pretrain "github.com/itsubaki/gpt/cmd/pretrain"
	"github.com/itsubaki/gpt/dataloader"
	"github.com/itsubaki/gpt/model"
)

func TestTrainStep_resume(t *testing.T) {
	type reference struct {
		path   string
		tokens []int
		steps  int
		run    *checkpoint.Checkpoint
	}

	continuous := func(steps int, tokens []int) reference {
		path := filepath.Join(t.TempDir(), "run.gob")
		run := &checkpoint.Checkpoint{
			Model: model.NewGPT(9, 4, 8, 2, 1, 10000),
			Optimizer: &optimizer.AdamW{
				Alpha:       0.001,
				Beta1:       0.9,
				Beta2:       0.999,
				WeightDecay: 0.01,
			},
			Loader: &dataloader.DataLoader{
				Dataset:   dataloader.NewTokenDataset(tokens, 4),
				BatchSize: 2,
				Shuffle:   true,
			},
			Clip:    100, // Avoid rounding differences from gradient norm accumulation order.
			MinLoss: 0.8,
		}

		for range steps {
			pretrain.TrainStep(run)
		}

		if err := run.Save(path); err != nil {
			t.Fatal(err)
		}

		for range 7 - steps {
			pretrain.TrainStep(run)
		}

		return reference{
			path:   path,
			tokens: tokens,
			steps:  steps,
			run:    run,
		}
	}

	cases := []struct {
		name string
		want reference
	}{
		{
			name: "midEpoch",
			want: continuous(1, []int{0, 1, 2, 3, 4, 5, 6, 7, 8}),
		},
		{
			name: "nextBatchCrossesEpoch",
			want: continuous(2, []int{0, 1, 2, 3, 4, 5, 6, 7, 8}),
		},
	}

	for _, c := range cases {
		got, err := checkpoint.Load(c.want.path, c.want.tokens)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}

		if got.Optimizer.Iter != c.want.steps {
			t.Fatalf("%s: resumed at step %d, want %d", c.name, got.Optimizer.Iter, c.want.steps)
		}

		for range c.want.run.Optimizer.Iter - c.want.steps {
			pretrain.TrainStep(got)
		}

		if got.Clip != c.want.run.Clip || got.MinLoss != c.want.run.MinLoss {
			t.Errorf("%s: clip or minimum loss changed", c.name)
		}

		if got.Loader.State() != c.want.run.Loader.State() {
			t.Errorf("%s: loader state differs", c.name)
		}

		if !slices.Equal(got.Losses, c.want.run.Losses) {
			t.Errorf("%s: losses = %v, want %v", c.name, got.Losses, c.want.run.Losses)
		}

		if !reflect.DeepEqual(got.Model.State(), c.want.run.Model.State()) {
			t.Errorf("%s: model parameters differ", c.name)
		}

		if !reflect.DeepEqual(got.Optimizer, c.want.run.Optimizer) {
			t.Errorf("%s: AdamW state differs", c.name)
		}
	}
}
