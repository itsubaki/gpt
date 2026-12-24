package tokenizer

import (
	"io"
	"math"
	"regexp"
)

type BPETokenizer struct {
	mergeRules *DefaultDict[Pair]
	endToken   string
	endTokenID int
	ID2Bytes   map[int][]byte
	VocabSize  int
}

func NewBPETokenizer(mergeRules *DefaultDict[Pair], endToken ...string) *BPETokenizer {
	if len(endToken) == 0 {
		endToken = []string{"<|endoftext|>"}
	}

	id2Bytes := make(map[int][]byte)
	for i := range 256 {
		id2Bytes[i] = []byte{byte(i)}
	}

	for pair, newID := range mergeRules.Seq2() {
		p0, p1 := id2Bytes[pair[0]], id2Bytes[pair[1]]
		buf := make([]byte, 0, len(p0)+len(p1))
		buf = append(buf, p0...)
		buf = append(buf, p1...)
		id2Bytes[newID] = buf
	}

	endTokenID := 256 + mergeRules.Len()
	id2Bytes[endTokenID] = []byte(endToken[0])

	return &BPETokenizer{
		mergeRules: mergeRules,
		endToken:   endToken[0],
		endTokenID: endTokenID,
		ID2Bytes:   id2Bytes,
		VocabSize:  len(id2Bytes),
	}
}

func NewBPETokenizerFrom(r io.Reader, endToken ...string) (*BPETokenizer, error) {
	mergeRules, err := NewDefaultDictFrom(r)
	if err != nil {
		return nil, err
	}

	return NewBPETokenizer(mergeRules, endToken...), nil
}

func (t *BPETokenizer) EndTokenID() int {
	return t.endTokenID
}

func (t *BPETokenizer) encode(text string) []int {
	ids := text2IDs(text)
	for len(ids) > 1 {
		counts := countPairs(ids, 1)

		bestPriority := math.MaxInt
		var bestPair Pair
		for pair := range counts.Seq2() {
			p := t.mergeRules.Value(pair)
			if p == 0 {
				p = math.MaxInt
			}

			if p < bestPriority {
				bestPriority = p
				bestPair = pair
			}
		}

		newID, ok := t.mergeRules.Get(bestPair)
		if !ok {
			break
		}

		ids = merge(ids, bestPair, newID)
	}

	return ids
}

func (t *BPETokenizer) Encode(inputText string) []int {
	texts := reSplit(inputText, t.endToken)

	var ids []int
	for _, text := range texts {
		if text == t.endToken {
			ids = append(ids, t.endTokenID)
			continue
		}

		var tokens []string
		if t.mergeRules.Version == 0 {
			tokens = legacyPattern.FindAllString(text, -1)
		} else {
			tokens = preTokenize(text)
		}
		for _, preToken := range tokens {
			ids = append(ids, t.encode(preToken)...)
		}
	}

	return ids
}

func (t *BPETokenizer) Decode(ids []int) string {
	var bytes []byte
	for _, id := range ids {
		bytes = append(bytes, t.ID2Bytes[id]...)
	}

	return string(bytes)
}

func reSplit(inputText string, pattern string) []string {
	re := regexp.MustCompile(regexp.QuoteMeta(pattern))
	indices := re.FindAllStringIndex(inputText, -1)

	var last int
	var result []string
	for _, loc := range indices {
		start, end := loc[0], loc[1]
		if start > last {
			result = append(result, inputText[last:start])
		}

		result = append(result, inputText[start:end])
		last = end
	}

	if last < len(inputText) {
		result = append(result, inputText[last:])
	}

	return result
}
