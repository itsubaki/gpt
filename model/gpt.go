package model

import (
	"fmt"
	"io"
	"iter"
	"slices"

	"github.com/itsubaki/autograd/layer"
	M "github.com/itsubaki/autograd/model"
	O "github.com/itsubaki/autograd/optimizer"
	"github.com/itsubaki/autograd/tensor"
	"github.com/itsubaki/autograd/variable"
	"github.com/itsubaki/gpt/function"
	L "github.com/itsubaki/gpt/layer"
)

var _ O.Model = (*GPT)(nil)

var (
	_ M.Layer = (*L.MultiHeadAttentionT)(nil)
	_ M.Layer = (*L.GroupedQueryAttentionT)(nil)
	_ M.Layer = (*L.BlockT)(nil)
	_ M.Layer = (*L.EmbeddingsT)(nil)
	_ M.Layer = (*L.FFNT)(nil)
	_ M.Layer = (*L.LayerNormT)(nil)
	_ M.Layer = (*L.LinearT)(nil)
	_ M.Layer = (*L.RMSNormT)(nil)
	_ M.Layer = (*L.SwiGLUT)(nil)
)

type GPT struct {
	VocabSize     int
	MaxContextLen int
	EmbedDim      int
	NumOfHeads    int
	NumOfKVHeads  int
	NumOfBlocks   int
	Theta         float32
	M.Model
}

type GPTOption func(*GPT)

// WithKVHeads sets the number of KV heads. It must be positive and divide
// NumOfHeads. These conditions are not checked. By default, NumOfHeads KV
// heads are used (multi-head attention).
func WithKVHeads(n int) GPTOption {
	return func(m *GPT) {
		m.NumOfKVHeads = n
	}
}

func NewGPT(
	vocabSize int,
	maxContextLen int,
	embedDim int,
	numOfHeads int,
	numOfBlocks int,
	theta float32,
	options ...GPTOption,
) *GPT {
	gpt := &GPT{
		VocabSize:     vocabSize,
		MaxContextLen: maxContextLen,
		EmbedDim:      embedDim,
		NumOfHeads:    numOfHeads,
		NumOfKVHeads:  numOfHeads,
		NumOfBlocks:   numOfBlocks,
		Theta:         theta,
	}

	for _, option := range options {
		option(gpt)
	}

	// Layers
	gpt.Add("embed", L.Embeddings(vocabSize, embedDim)) //
	gpt.Add("norm", L.RMSNorm(embedDim))                // instead of LayerNorm(embedDim)
	gpt.Add("unembed", L.Linear(embedDim, vocabSize))   // no bias in unembedding layer

	// Transformer blocks with RoPE
	headDim := int(embedDim / numOfHeads)
	rope := function.RoPE(theta, headDim, maxContextLen)
	for i := range numOfBlocks {
		gpt.Add(newBlock(i, embedDim, numOfHeads, gpt.NumOfKVHeads, rope))
	}

	return gpt
}

func (m *GPT) Forward(ids *variable.Variable) *variable.Variable {
	x := m.L["embed"].First(ids)
	for b := range m.Blocks() {
		x = b.First(x)
	}

	x = m.L["norm"].First(x)
	logits := m.L["unembed"].First(x) // (B, C, V)
	return logits
}

func (m *GPT) Load(params layer.Parameters) error {
	for k, v := range params {
		if p, ok := m.Params()[k]; ok {
			p.Data = tensor.Clone(v.Data)
			continue
		}

		return fmt.Errorf("parameter %s not found", k)
	}

	m.ClearCache()
	return nil
}

func (m *GPT) ClearCache() {
	for b := range m.Blocks() {
		b.ClearCache()
	}
}

func (m *GPT) Eval() {
	for b := range m.Blocks() {
		b.Eval()
	}
}

func (m *GPT) Train() {
	for b := range m.Blocks() {
		b.Train()
	}
}

func (m *GPT) Blocks() iter.Seq[*L.BlockT] {
	return func(yield func(*L.BlockT) bool) {
		for i := range m.NumOfBlocks {
			block := m.L[fmt.Sprintf("block[%d]", i)].(*L.BlockT)
			if !yield(block) {
				return
			}
		}
	}
}

func newBlock(i int, embedDim, numOfHeads, numOfKVHeads int, rope function.RoPEFunc) (string, *L.BlockT) {
	return fmt.Sprintf("block[%d]", i), L.Block(embedDim, numOfHeads, numOfKVHeads, rope)
}

func NewGPTFrom(r io.Reader) (*GPT, error) {
	s, err := NewGPTStateFrom(r)
	if err != nil {
		return nil, fmt.Errorf("load state: %v", err)
	}

	return NewGPTFromState(s)
}

func NewGPTFromState(s *GPTState) (*GPT, error) {
	// States saved before KV head configuration use multi-head attention.
	numOfKVHeads := s.NumOfKVHeads
	if numOfKVHeads == 0 {
		numOfKVHeads = s.NumOfHeads
	}

	m := NewGPT(
		s.VocabSize,
		s.MaxContextLen,
		s.EmbedDim,
		s.NumOfHeads,
		s.NumOfBlocks,
		s.Theta,
		WithKVHeads(numOfKVHeads),
	)

	params := m.Params()
	for k, p := range params {
		v := s.Params[k]
		if v == nil {
			return nil, fmt.Errorf("missing parameter %s", k)
		}

		if !slices.Equal(v.Shape, p.Shape()) {
			return nil, fmt.Errorf("parameter %s has shape %v, want %v", k, v.Shape, p.Shape())
		}

		p.Data = v
	}

	for k := range s.Params {
		if _, ok := params[k]; !ok {
			return nil, fmt.Errorf("parameter %s not found", k)
		}
	}

	return m, nil
}

func (m *GPT) Save(w io.Writer) error {
	if err := m.State().Save(w); err != nil {
		return fmt.Errorf("save state: %v", err)
	}

	return nil
}

func (m *GPT) State() *GPTState {
	params := make(map[string]*tensor.Tensor[float32])
	for k, v := range m.Params() {
		params[k] = tensor.Clone(v.Data)
	}

	return &GPTState{
		VocabSize:     m.VocabSize,
		MaxContextLen: m.MaxContextLen,
		EmbedDim:      m.EmbedDim,
		NumOfHeads:    m.NumOfHeads,
		NumOfKVHeads:  m.NumOfKVHeads,
		NumOfBlocks:   m.NumOfBlocks,
		Theta:         m.Theta,
		Params:        params,
	}
}
