package layer_test

import (
	"fmt"
	"slices"
	"testing"

	F "github.com/itsubaki/autograd/function"
	"github.com/itsubaki/autograd/tensor"
	"github.com/itsubaki/autograd/variable"
	"github.com/itsubaki/gpt/function"
	L "github.com/itsubaki/gpt/layer"
)

func ExampleGroupedQueryAttention() {
	embedDim, numOfHeads, numOfKVHeads, headDim := 16, 4, 2, 4
	rope := function.RoPE(10000, headDim, 8)
	gqa := L.GroupedQueryAttention(embedDim, numOfHeads, numOfKVHeads, headDim, rope)
	x := variable.Randn([]int{2, 8, embedDim})

	output := gqa.First(x)
	fmt.Println(output.Shape())

	output.Backward()
	fmt.Println(x.Grad.Shape())

	// Output:
	// [2 8 16]
	// [2 8 16]
}

func TestGroupedQueryAttention(t *testing.T) {
	const E, H, D, B, C = 6, 4, 2, 2, 3
	x := variable.Ones(B, C, E)
	// Repeat KV projection columns in an MHA to obtain independent reference
	// outputs and gradients, summing the gradients of shared columns.
	reference := func(k int) map[string]*variable.Variable {
		mha := L.MultiHeadAttention(E, H, D, function.RoPE(10000, D, C))
		for _, name := range []string{"Wq", "Wk", "Wv", "Wo"} {
			w := mha.Layers[name].(*L.LinearT).Parameters["w"]
			for i := range w.Shape()[0] {
				for j := range w.Shape()[1] {
					col := j
					if name == "Wk" || name == "Wv" {
						col = (j/D/(H/k))*D + j%D
					}
					w.Data.Set([]int{i, j}, float32(i+col+1)/100)
				}
			}
		}

		input := variable.From(x.Data)
		output := mha.First(input)
		output.Backward()
		result := map[string]*variable.Variable{
			"output": output,
			"input":  input.Grad,
		}

		for _, name := range []string{"Wq", "Wk", "Wv", "Wo"} {
			grad := mha.Layers[name].(*L.LinearT).Parameters["w"].Grad
			if name == "Wk" || name == "Wv" {
				sum := variable.Zeros(E, k*D)
				for i := range E {
					for h := range H {
						for d := range D {
							col := (h/(H/k))*D + d
							sum.Data.Set([]int{i, col}, sum.At(i, col)+grad.At(i, h*D+d))
						}
					}
				}

				grad = sum
			}

			result[name] = grad
		}

		return result
	}

	cases := []struct {
		name    string
		kvHeads int
		want    map[string]*variable.Variable
	}{
		{
			name:    "multiQuery",
			kvHeads: 1,
			want:    reference(1),
		},
		{
			name:    "groupedQuery",
			kvHeads: 2,
			want:    reference(2),
		},
		{
			name:    "multiHead",
			kvHeads: H,
			want:    reference(H),
		},
	}
	for _, c := range cases {
		gqa := L.GroupedQueryAttention(E, H, c.kvHeads, D, function.RoPE(10000, D, C))
		for _, name := range []string{"Wq", "Wk", "Wv", "Wo"} {
			w := gqa.Layers[name].(*L.LinearT).Parameters["w"]
			for i := range w.Shape()[0] {
				for j := range w.Shape()[1] {
					w.Data.Set([]int{i, j}, float32(i+j+1)/100)
				}
			}
		}

		input := variable.From(x.Data)
		output := gqa.First(input)
		output.Backward()

		if !tensor.IsCloseAll(output.Data, c.want["output"].Data, 1e-6, 1e-4) {
			t.Errorf("%s: output mismatch", c.name)
		}

		if input.Grad == nil || !tensor.IsCloseAll(input.Grad.Data, c.want["input"].Data, 1e-6, 1e-4) {
			t.Errorf("%s: input gradient mismatch", c.name)
		}

		for _, name := range []string{"Wq", "Wk", "Wv", "Wo"} {
			if grad := gqa.Layers[name].(*L.LinearT).Parameters["w"].Grad; grad == nil || !tensor.IsCloseAll(grad.Data, c.want[name].Data, 1e-6, 1e-4) {
				t.Errorf("%s: %s gradient mismatch", c.name, name)
			}
		}
	}
}

func TestGroupedQueryAttention_cache(t *testing.T) {
	const E, H, K, D, B, C = 6, 4, 2, 2, 2, 6
	l := L.GroupedQueryAttention(E, H, K, D, function.RoPE(10000, D, C))
	x := variable.Randn([]int{B, C, E})

	cases := []struct {
		name      string
		chunks    []int
		want      *variable.Variable
		wantShape []int
	}{
		{
			name:      "singleToken",
			chunks:    []int{1, 1, 1, 1, 1, 1},
			want:      l.First(x),
			wantShape: []int{B, K, C, D},
		},
		{
			name:      "multipleTokens",
			chunks:    []int{2, 3, 1},
			want:      l.First(x),
			wantShape: []int{B, K, C, D},
		},
	}

	for _, c := range cases {
		l.Eval()
		var offset int
		var outputs []*variable.Variable

		for _, n := range c.chunks {
			chunk := variable.Zeros(B, n, E)
			for b := range B {
				for pos := range n {
					for e := range E {
						chunk.Data.Set([]int{b, pos, e}, x.At(b, offset+pos, e))
					}
				}
			}

			outputs = append(outputs, l.First(chunk))
			offset += n
		}

		got := F.Concat(1)(outputs...)
		if !tensor.IsCloseAll(got.Data, c.want.Data, 1e-6, 1e-4) {
			t.Errorf("%s: cached output mismatch", c.name)
		}

		key, value, offset, enabled := l.CacheState()
		if !slices.Equal(key.Shape(), c.wantShape) || !slices.Equal(value.Shape(), c.wantShape) {
			t.Errorf("%s: cache shapes = %v, %v, want %v", c.name, key.Shape(), value.Shape(), c.wantShape)
		}

		if offset != C || !enabled {
			t.Errorf("%s: offset = %d, enabled = %v", c.name, offset, enabled)
		}
	}
}

func TestGroupedQueryAttention_resetCache(t *testing.T) {
	l := L.GroupedQueryAttention(6, 4, 2, 2, function.RoPE(10000, 2, 6))
	x := variable.Randn([]int{2, 3, 6})

	cases := []struct {
		name        string
		reset       func()
		want        *variable.Variable
		wantEnabled bool
	}{
		{
			name:        "clearCache",
			reset:       l.ClearCache,
			want:        l.First(x),
			wantEnabled: true,
		},
		{
			name:        "eval",
			reset:       l.Eval,
			want:        l.First(x),
			wantEnabled: true,
		},
		{
			name:        "train",
			reset:       l.Train,
			want:        l.First(x),
			wantEnabled: false,
		},
	}
	for _, c := range cases {
		l.Eval()
		l.First(x)
		c.reset()

		if key, value, offset, enabled := l.CacheState(); key != nil || value != nil || offset != 0 || enabled != c.wantEnabled {
			t.Errorf("%s: cache was not reset", c.name)
		}

		if got := l.First(x); !tensor.IsCloseAll(got.Data, c.want.Data, 1e-6, 1e-4) {
			t.Errorf("%s: output after reset mismatch", c.name)
		}

		if key, value, offset, enabled := l.CacheState(); !c.wantEnabled && (key != nil || value != nil || offset != 0 || enabled) {
			t.Errorf("%s: training populated cache", c.name)
		}
	}
}
