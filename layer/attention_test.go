package layer_test

import (
	"fmt"
	"testing"

	"github.com/itsubaki/autograd/tensor"
	"github.com/itsubaki/autograd/variable"
	"github.com/itsubaki/gpt/function"
	L "github.com/itsubaki/gpt/layer"
)

func ExampleMultiHeadAttention() {
	// p100
	embedDim := 512
	numOfhead := 8
	headDim := 64
	batchSize := 2
	contextLen := 10
	theta := float32(1000.0)

	rope := function.RoPE(theta, headDim, contextLen)
	mha := L.MultiHeadAttention(embedDim, numOfhead, headDim, rope)

	x := variable.Randn([]int{batchSize, contextLen, embedDim})
	output := mha.First(x)
	fmt.Println(x.Shape())
	fmt.Println(output.Shape())

	output.Backward()
	fmt.Println(x.Grad.Shape())

	// Output:
	// [2 10 512]
	// [2 10 512]
	// [2 10 512]
}

func ExampleMultiHeadAttention_rope() {
	// p215
	embedDim := 512
	numOfhead := 8
	headDim := 64
	batchSize := 2
	contextLen := 10
	theta := float32(1000.0)

	rope := function.RoPE(theta, headDim, contextLen)
	mha := L.MultiHeadAttention(embedDim, numOfhead, headDim, rope)

	x := variable.Randn([]int{batchSize, contextLen, embedDim})
	output := mha.First(x)
	fmt.Println(x.Shape())
	fmt.Println(output.Shape())

	output.Backward()
	fmt.Println(x.Grad.Shape())

	// Output:
	// [2 10 512]
	// [2 10 512]
	// [2 10 512]
}

func ExampleMultiHeadAttention_cache() {
	rope := function.RoPE(10000, 4, 6)
	mha := L.MultiHeadAttention(8, 2, 4, rope)
	x := variable.Randn([]int{1, 6, 8})
	chunks := variable.Split([]int{2, 3, 1}, 1)(x)

	mha.Eval()
	for _, chunk := range chunks {
		output := mha.First(chunk)
		fmt.Println(output.Shape())
	}

	// Output:
	// [1 2 8]
	// [1 3 8]
	// [1 1 8]
}

func TestMultiHeadAttention_cache(t *testing.T) {
	const E, H, D, B, C = 8, 2, 4, 2, 6
	l := L.MultiHeadAttention(E, H, D, function.RoPE(10000, D, C))
	x := variable.Randn([]int{B, C, E})
	full := l.First(x)

	cases := []struct {
		name   string
		chunks []int
		want   *variable.Variable
	}{
		{
			name:   "singleToken",
			chunks: []int{1, 1, 1, 1, 1, 1},
			want:   full,
		},
		{
			name:   "promptThenSingleTokens",
			chunks: []int{4, 1, 1},
			want:   full,
		},
		{
			name:   "multipleTokens",
			chunks: []int{2, 3, 1},
			want:   full,
		},
		{
			name:   "multipleChunks",
			chunks: []int{1, 2, 3},
			want:   full,
		},
	}

	for _, c := range cases {
		l.Eval()
		var outputs []*variable.Variable

		for _, chunk := range variable.Split(c.chunks, 1)(x) {
			outputs = append(outputs, l.First(chunk))
		}

		if got := variable.Concat(1)(outputs...); !tensor.IsCloseAll(got.Data, c.want.Data, 1e-6, 1e-4) {
			t.Errorf("%s: cached output differs from full sequence", c.name)
		}
	}
}
