package model_test

import (
	"bytes"
	"encoding/gob"
	"reflect"
	"testing"

	"github.com/itsubaki/autograd/tensor"
	"github.com/itsubaki/autograd/variable"
	L "github.com/itsubaki/gpt/layer"
	"github.com/itsubaki/gpt/model"
)

func TestGPTState_legacy(t *testing.T) {
	// Match the saved structure from before NumOfKVHeads was introduced.
	type legacyState struct {
		VocabSize     int
		MaxContextLen int
		EmbedDim      int
		NumOfHeads    int
		NumOfBlocks   int
		Theta         float32
		Params        map[string]*tensor.Tensor[float32]
	}

	m := model.NewGPT(16, 8, 8, 4, 2, 10000)
	state := m.State()
	ids := variable.New(1, 2, 3).Reshape(1, 3)

	cases := []struct {
		name      string
		state     legacyState
		want      *variable.Variable
		wantHeads int
	}{
		{
			name: "missingKVHeads",
			state: legacyState{
				VocabSize:     state.VocabSize,
				MaxContextLen: state.MaxContextLen,
				EmbedDim:      state.EmbedDim,
				NumOfHeads:    state.NumOfHeads,
				NumOfBlocks:   state.NumOfBlocks,
				Theta:         state.Theta,
				Params:        state.Params,
			},
			want:      m.Forward(ids),
			wantHeads: 4,
		},
	}

	for _, c := range cases {
		var buf bytes.Buffer
		if err := gob.NewEncoder(&buf).Encode(c.state); err != nil {
			t.Fatalf("%s: encode legacy state: %v", c.name, err)
		}

		loaded, err := model.NewGPTFrom(&buf)
		if err != nil {
			t.Fatalf("%s: load legacy state: %v", c.name, err)
		}

		if loaded.NumOfKVHeads != c.wantHeads {
			t.Errorf("%s: KV heads = %d, want %d", c.name, loaded.NumOfKVHeads, c.wantHeads)
		}

		if !reflect.DeepEqual(loaded.State().Params, c.state.Params) {
			t.Errorf("%s: legacy weights changed", c.name)
		}

		for b := range loaded.Blocks() {
			if _, ok := b.Layers["attn"].(*L.MultiHeadAttentionT); !ok {
				t.Errorf("%s: legacy attention type = %T", c.name, b.Layers["attn"])
			}
		}

		if got := loaded.Forward(ids); !tensor.IsCloseAll(got.Data, c.want.Data) {
			t.Errorf("%s: legacy output mismatch", c.name)
		}

		loaded.Eval()
		loaded.Forward(variable.New(1).Reshape(1, 1))
		loaded.ClearCache()
		loaded.Train()

		if got := loaded.Forward(ids); !tensor.IsCloseAll(got.Data, c.want.Data) {
			t.Errorf("%s: output after cache reset mismatch", c.name)
		}
	}
}
