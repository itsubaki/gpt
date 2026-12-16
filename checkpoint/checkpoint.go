// Package checkpoint saves and restores pre-training runs.
package checkpoint

import (
	"encoding/gob"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"github.com/itsubaki/autograd/optimizer"
	"github.com/itsubaki/gpt/dataloader"
	"github.com/itsubaki/gpt/model"
)

type Checkpoint struct {
	Model     *model.GPT
	Optimizer *optimizer.AdamW
	Loader    *dataloader.DataLoader
	Clip      float32
	MinLoss   float32
	Losses    []float32
}

type state struct {
	Model     *model.GPTState
	Optimizer *optimizer.AdamW
	Loader    dataloader.DataLoaderState
	Clip      float32
	MinLoss   float32
	Losses    []float32
}

// Save replaces the previous checkpoint only after the new file is complete.
func (c *Checkpoint) Save(path string) error {
	f, err := os.CreateTemp(filepath.Dir(path), ".checkpoint-*")
	if err != nil {
		return err
	}
	defer func() { _ = os.Remove(f.Name()) }()

	s := state{
		Model:     c.Model.State(),
		Optimizer: c.Optimizer,
		Loader:    c.Loader.State(),
		Clip:      c.Clip,
		MinLoss:   c.MinLoss,
		Losses:    c.Losses,
	}

	if err := gob.NewEncoder(f).Encode(s); err != nil {
		_ = f.Close()
		return fmt.Errorf("encode checkpoint: %w", err)
	}

	if err := f.Close(); err != nil {
		return err
	}

	return os.Rename(f.Name(), path)
}

func Load(path string, tokens []int) (*Checkpoint, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()

	var s state
	if err := gob.NewDecoder(f).Decode(&s); err != nil {
		return nil, fmt.Errorf("decode checkpoint: %w", err)
	}

	if s.Model == nil || s.Optimizer == nil || s.Model.NumOfHeads <= 0 ||
		s.Model.MaxContextLen <= 0 || s.Model.MaxContextLen != s.Loader.ContextLen ||
		s.Optimizer.Iter != len(s.Losses) {
		return nil, fmt.Errorf("invalid pre-training checkpoint")
	}

	dataset := dataloader.NewTokenDataset(tokens, s.Model.MaxContextLen)
	loader, err := dataloader.NewDataLoaderFromState(dataset, s.Loader)
	if err != nil {
		return nil, err
	}

	m, err := model.NewGPTFromState(s.Model)
	if err != nil {
		return nil, err
	}

	for name := range m.Params() {
		p := s.Model.Params[name]
		if p == nil {
			return nil, fmt.Errorf("missing parameter %s", name)
		}

		if s.Optimizer.Iter > 0 {
			first, second := s.Optimizer.Ms[name], s.Optimizer.Vs[name]
			if first == nil || second == nil || !slices.Equal(first.Shape, p.Shape) || !slices.Equal(second.Shape, p.Shape) {
				return nil, fmt.Errorf("invalid AdamW moments for %s", name)
			}
		}
	}

	return &Checkpoint{
		Model:     m,
		Optimizer: s.Optimizer,
		Loader:    loader,
		Clip:      s.Clip,
		MinLoss:   s.MinLoss,
		Losses:    s.Losses,
	}, nil
}
