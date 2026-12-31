package tokenizer_test

import (
	"fmt"
	"slices"
	"testing"

	"github.com/itsubaki/gpt/tokenizer"
)

func ExamplePreTokenize() {
	// p30
	sample := "Hello! I'm fine."
	preTokens := tokenizer.PreTokenize(sample)
	for _, token := range preTokens {
		fmt.Printf("[%s]", token)
	}

	// Output:
	// [Hello][!][ I]['m][ fine][.]
}

func ExamplePreTokenize_hello() {
	// p28
	sample := "Say hello! Why hello? Just hello."
	preTokens := tokenizer.PreTokenize(sample)
	for _, token := range preTokens {
		fmt.Printf("[%s]", token)
	}

	// Output:
	// [Say][ hello][!][ Why][ hello][?][ Just][ hello][.]
}

func TestPreTokenize(t *testing.T) {
	cases := []struct {
		input string
		want  []string
	}{
		{
			input: "return x",
			want:  []string{"return", " x"},
		},
		{
			input: "    return x",
			want:  []string{"   ", " return", " x"},
		},
		{
			input: "\n    print(x)\n  ",
			want:  []string{"\n   ", " print", "(", "x", ")", "\n  "},
		},
		{
			input: "\t\tfoo",
			want:  []string{"\t", "\t", "foo"},
		},
		{
			input: "\u3000\u3000猫",
			want:  []string{"\u3000", "\u3000", "猫"},
		},
		{
			input: "  's",
			want:  []string{" ", " '", "s"},
		},
	}

	for _, c := range cases {
		got := tokenizer.PreTokenize(c.input)
		if !slices.Equal(got, c.want) {
			t.Errorf("PreTokenize(%q) = %q, want %q", c.input, got, c.want)
		}
	}
}
