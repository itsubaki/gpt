package tokenizer

import (
	"regexp"
	"unicode"
	"unicode/utf8"
)

var legacyPattern = regexp.MustCompile(`'(?:[sdmt]|ll|ve|re)| ?\pL+| ?\pN+| ?[^\s\pL\pN]+|\s+`)

// Python's regex module uses Unicode whitespace, including vertical tab and NEL.
const whitespace = `\s\v\x{85}\pZ`

var tokenPattern = regexp.MustCompile(`^(?:'(?:[sdmt]|ll|ve|re)| ?\pL+| ?\pN+| ?[^` + whitespace + `\pL\pN]+|[` + whitespace + `]+)`)

func preTokenize(text string) []string {
	var tokens []string
	for len(text) > 0 {
		token := tokenPattern.FindString(text)
		// Emulate Python's \s+(?!\S): before more text, leave the last
		// whitespace rune of a run for the next match.
		last, size := utf8.DecodeLastRuneInString(token)
		if len(token) < len(text) && len(token) > size && unicode.IsSpace(last) {
			token = token[:len(token)-size]
		}
		tokens = append(tokens, token)
		text = text[len(token):]
	}
	return tokens
}
