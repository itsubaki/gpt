package tokenizer_test

import (
	"fmt"
	"slices"
	"testing"

	"github.com/itsubaki/gpt/tokenizer"
)

func TestPreTokenizeWhitespace(t *testing.T) {
	for input, want := range map[string][]string{
		"    return x":       {"   ", " return", " x"},
		"\n    print(x)\n  ": {"\n   ", " print", "(", "x", ")", "\n  "},
		"\t\tfoo":            {"\t", "\t", "foo"},
		"\u3000\u3000猫":      {"\u3000", "\u3000", "猫"},
		"  's":               {" ", " '", "s"},
	} {
		if got := tokenizer.PreTokenize(input); !slices.Equal(got, want) {
			t.Errorf("%q: got %q, want %q", input, got, want)
		}
	}
}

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
