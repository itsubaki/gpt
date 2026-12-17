package model_test

import (
	"bytes"
	"fmt"
	"reflect"
	"slices"
	"testing"

	F "github.com/itsubaki/autograd/function"
	"github.com/itsubaki/autograd/tensor"
	"github.com/itsubaki/autograd/variable"
	L "github.com/itsubaki/gpt/layer"

	"github.com/itsubaki/gpt/model"
)

func ExampleGPT_Params() {
	m := model.NewGPT(1000, 256, 384, 6, 6, 10000)

	keys := make([]string, 0, len(m.Params()))
	for k := range m.Params() {
		keys = append(keys, k)
	}

	slices.Sort(keys)
	for _, k := range keys {
		fmt.Println(k)
	}

	// Output:
	// block[0].attn.Wk.w
	// block[0].attn.Wo.w
	// block[0].attn.Wq.w
	// block[0].attn.Wv.w
	// block[0].ffn.O.w
	// block[0].ffn.V.w
	// block[0].ffn.W.w
	// block[0].norm1.gamma
	// block[0].norm2.gamma
	// block[1].attn.Wk.w
	// block[1].attn.Wo.w
	// block[1].attn.Wq.w
	// block[1].attn.Wv.w
	// block[1].ffn.O.w
	// block[1].ffn.V.w
	// block[1].ffn.W.w
	// block[1].norm1.gamma
	// block[1].norm2.gamma
	// block[2].attn.Wk.w
	// block[2].attn.Wo.w
	// block[2].attn.Wq.w
	// block[2].attn.Wv.w
	// block[2].ffn.O.w
	// block[2].ffn.V.w
	// block[2].ffn.W.w
	// block[2].norm1.gamma
	// block[2].norm2.gamma
	// block[3].attn.Wk.w
	// block[3].attn.Wo.w
	// block[3].attn.Wq.w
	// block[3].attn.Wv.w
	// block[3].ffn.O.w
	// block[3].ffn.V.w
	// block[3].ffn.W.w
	// block[3].norm1.gamma
	// block[3].norm2.gamma
	// block[4].attn.Wk.w
	// block[4].attn.Wo.w
	// block[4].attn.Wq.w
	// block[4].attn.Wv.w
	// block[4].ffn.O.w
	// block[4].ffn.V.w
	// block[4].ffn.W.w
	// block[4].norm1.gamma
	// block[4].norm2.gamma
	// block[5].attn.Wk.w
	// block[5].attn.Wo.w
	// block[5].attn.Wq.w
	// block[5].attn.Wv.w
	// block[5].ffn.O.w
	// block[5].ffn.V.w
	// block[5].ffn.W.w
	// block[5].norm1.gamma
	// block[5].norm2.gamma
	// embed.w
	// norm.gamma
	// unembed.w
}

func ExampleGPT_Save() {
	var buf bytes.Buffer
	m0 := model.NewGPT(1000, 256, 384, 6, 6, 10000)
	if err := m0.Save(&buf); err != nil {
		panic(err)
	}

	m1, err := model.NewGPTFrom(&buf)
	if err != nil {
		panic(err)
	}

	fmt.Println(m0.VocabSize, m0.MaxContextLen, m0.EmbedDim, m0.NumOfHeads, m0.NumOfBlocks, m0.Theta)
	fmt.Println(m1.VocabSize, m1.MaxContextLen, m1.EmbedDim, m1.NumOfHeads, m1.NumOfBlocks, m1.Theta)

	keys := make([]string, 0, len(m1.Params()))
	for k := range m1.Params() {
		keys = append(keys, k)
	}

	slices.Sort(keys)
	for _, k := range keys {
		fmt.Println(k, m0.Params()[k].Data.Shape)
		fmt.Println(k, m1.Params()[k].Data.Shape)

		if !reflect.DeepEqual(m0.Params()[k].Data, m1.Params()[k].Data) {
			panic(fmt.Sprintf("parameter %s not equal", k))
		}
	}

	// Output:
	// 1000 256 384 6 6 10000
	// 1000 256 384 6 6 10000
	// block[0].attn.Wk.w [384 384]
	// block[0].attn.Wk.w [384 384]
	// block[0].attn.Wo.w [384 384]
	// block[0].attn.Wo.w [384 384]
	// block[0].attn.Wq.w [384 384]
	// block[0].attn.Wq.w [384 384]
	// block[0].attn.Wv.w [384 384]
	// block[0].attn.Wv.w [384 384]
	// block[0].ffn.O.w [1024 384]
	// block[0].ffn.O.w [1024 384]
	// block[0].ffn.V.w [384 1024]
	// block[0].ffn.V.w [384 1024]
	// block[0].ffn.W.w [384 1024]
	// block[0].ffn.W.w [384 1024]
	// block[0].norm1.gamma [384]
	// block[0].norm1.gamma [384]
	// block[0].norm2.gamma [384]
	// block[0].norm2.gamma [384]
	// block[1].attn.Wk.w [384 384]
	// block[1].attn.Wk.w [384 384]
	// block[1].attn.Wo.w [384 384]
	// block[1].attn.Wo.w [384 384]
	// block[1].attn.Wq.w [384 384]
	// block[1].attn.Wq.w [384 384]
	// block[1].attn.Wv.w [384 384]
	// block[1].attn.Wv.w [384 384]
	// block[1].ffn.O.w [1024 384]
	// block[1].ffn.O.w [1024 384]
	// block[1].ffn.V.w [384 1024]
	// block[1].ffn.V.w [384 1024]
	// block[1].ffn.W.w [384 1024]
	// block[1].ffn.W.w [384 1024]
	// block[1].norm1.gamma [384]
	// block[1].norm1.gamma [384]
	// block[1].norm2.gamma [384]
	// block[1].norm2.gamma [384]
	// block[2].attn.Wk.w [384 384]
	// block[2].attn.Wk.w [384 384]
	// block[2].attn.Wo.w [384 384]
	// block[2].attn.Wo.w [384 384]
	// block[2].attn.Wq.w [384 384]
	// block[2].attn.Wq.w [384 384]
	// block[2].attn.Wv.w [384 384]
	// block[2].attn.Wv.w [384 384]
	// block[2].ffn.O.w [1024 384]
	// block[2].ffn.O.w [1024 384]
	// block[2].ffn.V.w [384 1024]
	// block[2].ffn.V.w [384 1024]
	// block[2].ffn.W.w [384 1024]
	// block[2].ffn.W.w [384 1024]
	// block[2].norm1.gamma [384]
	// block[2].norm1.gamma [384]
	// block[2].norm2.gamma [384]
	// block[2].norm2.gamma [384]
	// block[3].attn.Wk.w [384 384]
	// block[3].attn.Wk.w [384 384]
	// block[3].attn.Wo.w [384 384]
	// block[3].attn.Wo.w [384 384]
	// block[3].attn.Wq.w [384 384]
	// block[3].attn.Wq.w [384 384]
	// block[3].attn.Wv.w [384 384]
	// block[3].attn.Wv.w [384 384]
	// block[3].ffn.O.w [1024 384]
	// block[3].ffn.O.w [1024 384]
	// block[3].ffn.V.w [384 1024]
	// block[3].ffn.V.w [384 1024]
	// block[3].ffn.W.w [384 1024]
	// block[3].ffn.W.w [384 1024]
	// block[3].norm1.gamma [384]
	// block[3].norm1.gamma [384]
	// block[3].norm2.gamma [384]
	// block[3].norm2.gamma [384]
	// block[4].attn.Wk.w [384 384]
	// block[4].attn.Wk.w [384 384]
	// block[4].attn.Wo.w [384 384]
	// block[4].attn.Wo.w [384 384]
	// block[4].attn.Wq.w [384 384]
	// block[4].attn.Wq.w [384 384]
	// block[4].attn.Wv.w [384 384]
	// block[4].attn.Wv.w [384 384]
	// block[4].ffn.O.w [1024 384]
	// block[4].ffn.O.w [1024 384]
	// block[4].ffn.V.w [384 1024]
	// block[4].ffn.V.w [384 1024]
	// block[4].ffn.W.w [384 1024]
	// block[4].ffn.W.w [384 1024]
	// block[4].norm1.gamma [384]
	// block[4].norm1.gamma [384]
	// block[4].norm2.gamma [384]
	// block[4].norm2.gamma [384]
	// block[5].attn.Wk.w [384 384]
	// block[5].attn.Wk.w [384 384]
	// block[5].attn.Wo.w [384 384]
	// block[5].attn.Wo.w [384 384]
	// block[5].attn.Wq.w [384 384]
	// block[5].attn.Wq.w [384 384]
	// block[5].attn.Wv.w [384 384]
	// block[5].attn.Wv.w [384 384]
	// block[5].ffn.O.w [1024 384]
	// block[5].ffn.O.w [1024 384]
	// block[5].ffn.V.w [384 1024]
	// block[5].ffn.V.w [384 1024]
	// block[5].ffn.W.w [384 1024]
	// block[5].ffn.W.w [384 1024]
	// block[5].norm1.gamma [384]
	// block[5].norm1.gamma [384]
	// block[5].norm2.gamma [384]
	// block[5].norm2.gamma [384]
	// embed.w [1000 384]
	// embed.w [1000 384]
	// norm.gamma [384]
	// norm.gamma [384]
	// unembed.w [384 1000]
	// unembed.w [384 1000]
}

func ExampleWithKVHeads() {
	m := model.NewGPT(32, 8, 16, 4, 2, 10000, model.WithKVHeads(2))
	fmt.Println(m.NumOfHeads, m.NumOfKVHeads)
	fmt.Println(m.Params()["block[0].attn.Wk.w"].Shape())

	// Output:
	// 4 2
	// [16 8]
}

func TestGPT_kvHeads(t *testing.T) {
	ids := variable.New(1, 2, 3).Reshape(1, 3)
	mha := model.NewGPT(16, 8, 8, 4, 2, 10000)
	explicitMHA := model.NewGPT(16, 8, 8, 4, 2, 10000, model.WithKVHeads(4))
	gqa := model.NewGPT(16, 8, 8, 4, 2, 10000, model.WithKVHeads(2))
	mqa := model.NewGPT(16, 8, 8, 4, 2, 10000, model.WithKVHeads(1))

	cases := []struct {
		name      string
		model     *model.GPT
		wantHeads int
		wantShape []int
		wantGQA   bool
		want      *variable.Variable
	}{
		{
			name:      "defaultMHA",
			model:     mha,
			wantHeads: 4,
			wantShape: []int{8, 8},
			wantGQA:   false,
			want:      mha.Forward(ids),
		},
		{
			name:      "explicitMHA",
			model:     explicitMHA,
			wantHeads: 4,
			wantShape: []int{8, 8},
			wantGQA:   false,
			want:      explicitMHA.Forward(ids),
		},
		{
			name:      "groupedQuery",
			model:     gqa,
			wantHeads: 2,
			wantShape: []int{8, 4},
			wantGQA:   true,
			want:      gqa.Forward(ids),
		},
		{
			name:      "multiQuery",
			model:     mqa,
			wantHeads: 1,
			wantShape: []int{8, 2},
			wantGQA:   true,
			want:      mqa.Forward(ids),
		},
	}

	for _, c := range cases {
		var buf bytes.Buffer
		if err := c.model.Save(&buf); err != nil {
			t.Fatalf("%s: save: %v", c.name, err)
		}

		m, err := model.NewGPTFrom(&buf)
		if err != nil {
			t.Fatalf("%s: load: %v", c.name, err)
		}

		if m.NumOfKVHeads != c.wantHeads {
			t.Errorf("%s: KV heads = %d, want %d", c.name, m.NumOfKVHeads, c.wantHeads)
		}

		if !reflect.DeepEqual(m.State(), c.model.State()) {
			t.Errorf("%s: state changed after save/load", c.name)
		}

		for b := range m.Blocks() {
			if _, ok := b.Layers["attn"].(*L.GroupedQueryAttentionT); ok != c.wantGQA {
				t.Errorf("%s: unexpected attention type %T", c.name, b.Layers["attn"])
			}

			for _, name := range []string{"Wk", "Wv"} {
				if got := b.Layers["attn"].Params()[name+".w"].Shape(); !slices.Equal(got, c.wantShape) {
					t.Errorf("%s: %s shape = %v, want %v", c.name, name, got, c.wantShape)
				}
			}
		}

		got := m.Forward(ids)
		got.Backward()
		if !tensor.IsCloseAll(got.Data, c.want.Data) {
			t.Errorf("%s: loaded output mismatch", c.name)
		}

		for name, p := range m.Params() {
			if p.Grad == nil || !slices.Equal(p.Grad.Shape(), p.Shape()) {
				t.Errorf("%s: missing or invalid gradient for %s", c.name, name)
			}
		}

		m.Eval()
		var outputs []*variable.Variable
		for _, id := range []float32{1, 2, 3} {
			outputs = append(outputs, m.Forward(variable.New(id).Reshape(1, 1)))
		}

		if got := F.Concat(1)(outputs...); !tensor.IsCloseAll(got.Data, c.want.Data, 1e-6, 1e-4) {
			t.Errorf("%s: cached output mismatch", c.name)
		}

		m.ClearCache()
		if got := m.Forward(ids); !tensor.IsCloseAll(got.Data, c.want.Data) {
			t.Errorf("%s: output after clearing cache mismatch", c.name)
		}

		m.Train()
		if got := m.Forward(ids); !tensor.IsCloseAll(got.Data, c.want.Data) {
			t.Errorf("%s: training output mismatch", c.name)
		}
	}
}

func ExampleNewGPTFromState() {
	m := model.NewGPT(16, 8, 8, 2, 1, 10000)
	state := m.State()

	restored, err := model.NewGPTFromState(state)
	if err != nil {
		panic(err)
	}

	fmt.Println(restored.VocabSize, restored.MaxContextLen)

	// Output:
	// 16 8
}

func TestNewGPTFromState_invalid(t *testing.T) {
	cases := []struct {
		name   string
		change func(*model.GPTState)
		want   string
	}{
		{
			name: "missing",
			change: func(s *model.GPTState) {
				delete(s.Params, "embed.w")
			},
			want: "missing parameter embed.w",
		},
		{
			name: "nil",
			change: func(s *model.GPTState) {
				s.Params["embed.w"] = nil
			},
			want: "missing parameter embed.w",
		},
		{
			name: "wrongShape",
			change: func(s *model.GPTState) {
				s.Params["embed.w"] = tensor.Zeros[float32](8, 16)
			},
			want: "parameter embed.w has shape [8 16], want [16 8]",
		},
		{
			name: "extra",
			change: func(s *model.GPTState) {
				s.Params["extra"] = s.Params["embed.w"]
			},
			want: "parameter extra not found",
		},
		{
			name: "replaced",
			change: func(s *model.GPTState) {
				s.Params["extra"] = s.Params["embed.w"]
				delete(s.Params, "embed.w")
			},
			want: "missing parameter embed.w",
		},
	}

	for _, c := range cases {
		m := model.NewGPT(16, 8, 8, 2, 1, 10000)
		state := m.State()
		c.change(state)

		if _, err := model.NewGPTFromState(state); err == nil || err.Error() != c.want {
			t.Errorf("%s: got %v, want %s", c.name, err, c.want)
		}
	}
}
