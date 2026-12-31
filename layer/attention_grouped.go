package layer

import (
	F "github.com/itsubaki/autograd/function"
	L "github.com/itsubaki/autograd/layer"
	"github.com/itsubaki/autograd/math"
	"github.com/itsubaki/autograd/tensor"
	"github.com/itsubaki/autograd/variable"
	"github.com/itsubaki/gpt/function"
)

var _ L.Layer = (*GroupedQueryAttentionT)(nil)

// GroupedQueryAttention shares each KV head among consecutive query heads.
// embedDim, numOfHeads, numOfKVHeads, and headDim must be positive,
// and numOfHeads must be a multiple of numOfKVHeads.
func GroupedQueryAttention(embedDim, numOfHeads, numOfKVHeads, headDim int, rope function.RoPEFunc) *GroupedQueryAttentionT {
	E, H, KV, D := embedDim, numOfHeads, numOfKVHeads, headDim
	return &GroupedQueryAttentionT{
		numOfHeads:   numOfHeads,
		numOfKVHeads: numOfKVHeads,
		headDim:      headDim,
		rope:         rope,
		useCache:     false,
		Layers: L.Layers{
			"Wq": Linear(E, H*D),
			"Wk": Linear(E, KV*D),
			"Wv": Linear(E, KV*D),
			"Wo": Linear(H*D, E),
		},
	}
}

type GroupedQueryAttentionT struct {
	numOfHeads   int
	numOfKVHeads int
	headDim      int
	rope         function.RoPEFunc
	offset       int
	useCache     bool
	kCache       *variable.Variable
	vCache       *variable.Variable
	L.Layers
}

func (l *GroupedQueryAttentionT) First(x ...*variable.Variable) *variable.Variable {
	return l.Forward(x...)[0]
}

func (l *GroupedQueryAttentionT) Forward(x ...*variable.Variable) []*variable.Variable {
	v, shape := x[0], x[0].Shape()
	B, C, H, KV, D := shape[0], shape[1], l.numOfHeads, l.numOfKVHeads, l.headDim
	G := H / KV

	Q := l.Layers["Wq"].First(v)
	K := l.Layers["Wk"].First(v)
	V := l.Layers["Wv"].First(v)

	Q = F.Transpose(0, 2, 1, 3)(F.Reshape(B, C, H, D)(Q))  // (B, H, C, D)
	K = F.Transpose(0, 2, 1, 3)(F.Reshape(B, C, KV, D)(K)) // (B, KV, C, D)
	V = F.Transpose(0, 2, 1, 3)(F.Reshape(B, C, KV, D)(V)) // (B, KV, C, D)

	// RoPE
	Q = l.rope(l.offset)(Q)
	K = l.rope(l.offset)(K)

	// cache
	isFirstCall := l.kCache == nil
	if l.useCache {
		if isFirstCall {
			// first call, initialize cache
			l.kCache = K
			l.vCache = V
		} else {
			// subsequent calls, append to cache
			l.kCache = F.Concat(2)(l.kCache, K) // (B, KV, C+cache, D)
			l.vCache = F.Concat(2)(l.vCache, V) // (B, KV, C+cache, D)
		}

		// use cache
		K = l.kCache
		V = l.vCache

		// update offset
		l.offset += C
	}

	// group query heads and broadcast KV heads
	T := K.Shape()[2]
	Q = F.Reshape(B, KV, G, C, D)(Q) // (B, KV, G, C, D)
	K = F.Reshape(B, KV, 1, T, D)(K) // (B, KV, 1, T, D)
	V = F.Reshape(B, KV, 1, T, D)(V) // (B, KV, 1, T, D)

	// QK^t/sqrt(d)
	Kt := F.Transpose(0, 1, 2, 4, 3)(K)                // (B, KV, 1, D, T)
	scores := F.MatMul(Q, Kt)                          // (B, KV, G, C, D) @ (B, KV, 1, D, T) -> (B, KV, G, C, T)
	scores = F.MulC(1.0/math.Sqrt(float32(D)), scores) // (B, KV, G, C, T)

	// attention mask
	// Include all cached tokens and only the preceding tokens in this chunk.
	mask := tensor.Zeros[float32](C, T)
	for i := range C {
		for j := 0; j <= T-C+i; j++ {
			mask.Set([]int{i, j}, 1)
		}
	}
	cond := func(m float32) bool { return m == 0 }
	scores = F.MaskFill(mask, cond, math.Inf(-1))(scores) // (B, KV, G, C, T)

	// (softmax(QK^t/sqrt(d))V)Wo
	weights := F.Softmax(-1)(scores)         // (B, KV, G, C, T)
	hidden := F.MatMul(weights, V)           // (B, KV, G, C, T) @ (B, KV, 1, T, D) -> (B, KV, G, C, D)
	hidden = F.Reshape(B, H, C, D)(hidden)   // (B, H, C, D)
	hidden = F.Transpose(0, 2, 1, 3)(hidden) // (B, H, C, D) -> (B, C, H, D)
	hidden = F.Reshape(B, C, H*D)(hidden)    // (B, C, H*D)
	output := l.Layers["Wo"].First(hidden)   // (B, C, E)

	return []*variable.Variable{
		output,
	}
}

func (l *GroupedQueryAttentionT) ClearCache() {
	l.kCache = nil
	l.vCache = nil
	l.offset = 0
}

func (l *GroupedQueryAttentionT) Eval() {
	l.useCache = true
	l.ClearCache()
}

func (l *GroupedQueryAttentionT) Train() {
	l.useCache = false
	l.ClearCache()
}

func (l *GroupedQueryAttentionT) CacheState() (*variable.Variable, *variable.Variable, int, bool) {
	return l.kCache, l.vCache, l.offset, l.useCache
}
