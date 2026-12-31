package dataloader

import (
	"fmt"
	"math/rand/v2"

	"github.com/itsubaki/autograd/tensor"
	"github.com/itsubaki/autograd/variable"
)

var (
	_ Dataset = (*TokenDataset)(nil)
	_ Dataset = (*AlpacaDataset)(nil)
)

type Dataset interface {
	Len() int
	ContextLen() int
	GetItem(i int) ([]int, []int)
}

type DataLoader struct {
	BatchSize int
	Dataset   Dataset
	Shuffle   bool
	indices   []int
	idx       int
	seed      uint64
	epoch     uint64
}

// DataLoaderState reproduces the permutation without storing every index.
type DataLoaderState struct {
	BatchSize  int
	Shuffle    bool
	Length     int
	ContextLen int
	Seed       uint64
	Epoch      uint64
	Index      int
}

func (l *DataLoader) Reset() {
	if l.epoch == 0 && l.Shuffle {
		l.seed = rand.Uint64()
	}

	l.epoch++
	l.resetIndices()
	l.idx = 0
}

func (l *DataLoader) resetIndices() {
	l.indices = make([]int, l.Dataset.Len())
	for i := range l.indices {
		l.indices[i] = i
	}

	if l.Shuffle {
		r := rand.New(rand.NewPCG(l.seed, l.epoch))
		r.Shuffle(len(l.indices), func(i, j int) {
			l.indices[i], l.indices[j] = l.indices[j], l.indices[i]
		})
	}

}

func (l *DataLoader) State() DataLoaderState {
	if l.epoch == 0 {
		l.Reset()
	}

	return DataLoaderState{
		BatchSize:  l.BatchSize,
		Shuffle:    l.Shuffle,
		Length:     l.Dataset.Len(),
		ContextLen: l.Dataset.ContextLen(),
		Seed:       l.seed,
		Epoch:      l.epoch,
		Index:      l.idx,
	}
}

func (l *DataLoader) Batch() (*variable.Variable, *variable.Variable) {
	if len(l.indices) == 0 {
		l.Reset()
	}

	size := l.BatchSize * l.Dataset.ContextLen()
	xs := make([]int, 0, size)
	ys := make([]int, 0, size)

	for range l.BatchSize {
		if l.idx >= l.Dataset.Len() {
			l.Reset()
		}

		i := l.indices[l.idx]
		x, y := l.Dataset.GetItem(i)
		l.idx++

		xs = append(xs, x...)
		ys = append(ys, y...)
	}

	shape := []int{l.BatchSize, l.Dataset.ContextLen()} // (B, C)
	tx := tensor.Float32(tensor.New(shape, xs))
	ty := tensor.Float32(tensor.New(shape, ys))
	return variable.From(tx), variable.From(ty)
}

func NewDataLoaderFromState(dataset Dataset, s DataLoaderState) (*DataLoader, error) {
	if dataset.Len() != s.Length || dataset.ContextLen() != s.ContextLen {
		return nil, fmt.Errorf("dataset dimensions differ from checkpoint")
	}

	if s.Length <= 0 || s.BatchSize <= 0 || s.Epoch == 0 || s.Index < 0 || s.Index > s.Length {
		return nil, fmt.Errorf("invalid data loader state")
	}

	l := &DataLoader{
		Dataset: dataset, BatchSize: s.BatchSize, Shuffle: s.Shuffle,
		seed: s.Seed, epoch: s.Epoch, idx: s.Index,
	}

	l.resetIndices()
	return l, nil
}
