package progress_test

import (
	"bytes"
	"fmt"
	"io"
	"strings"
	"testing"
	"testing/synctest"
	"time"
	"unicode/utf8"

	"github.com/itsubaki/gpt/progress"
)

func ExampleProgressBar() {
	var buf bytes.Buffer
	bar := progress.NewProgressBar("Training", 3, &buf)
	for i := range 4 {
		bar.Update(i)
	}

	for line := range strings.SplitSeq(strings.TrimSpace(buf.String()), "\r") {
		progress, _, _ := strings.Cut(line, " [")
		fmt.Println(progress)
	}

	// Output:
	// Training       0%|------------------------------| 0/3
	// Training      33%|██████████--------------------| 1/3
	// Training      67%|████████████████████----------| 2/3
	// Training     100%|██████████████████████████████| 3/3
}

func ExampleProgressBar_Resume() {
	var buf bytes.Buffer
	bar := progress.NewProgressBar("Training", 4, &buf)
	bar.Resume(2)
	bar.Update(3)

	for line := range strings.SplitSeq(strings.TrimSpace(buf.String()), "\r") {
		progress, _, _ := strings.Cut(line, " [")
		fmt.Println(progress)
	}

	// Output:
	// Training      50%|███████████████---------------| 2/4
	// Training      75%|██████████████████████--------| 3/4
}

func TestProgressBar_Resume(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var buf bytes.Buffer
		bar := progress.NewProgressBar("Pre-Training", 20000, &buf)
		time.Sleep(time.Hour)

		bar.Resume(16700)
		if got, want := buf.String(), "16700/20000 [0.0s<?, 0.0 it/h]"; !strings.Contains(got, want) {
			t.Errorf("Resume(16700) = %q, want output containing %q", got, want)
		}

		buf.Reset()
		time.Sleep(18 * time.Second)
		bar.Update(16701)
		if got, want := buf.String(), "16701/20000 [18.0s<16.5h, 200.0 it/h]"; !strings.Contains(got, want) {
			t.Errorf("Update(16701) after 18s = %q, want output containing %q", got, want)
		}

		buf.Reset()
		time.Sleep(22 * time.Second)
		bar.Update(16702)
		if got, want := buf.String(), "16702/20000 [40.0s<18.3h, 163.6 it/h]"; !strings.Contains(got, want) {
			t.Errorf("Update(16702) after 40s = %q, want output containing %q", got, want)
		}
	})
}

func TestProgressBar_Line(t *testing.T) {
	cases := []struct {
		minColumns int
		maxColumns int
		want       []string
	}{
		{
			minColumns: 1,
			maxColumns: 4,
			want:       nil,
		},
		{
			minColumns: 5,
			maxColumns: 17,
			want:       []string{"84%"},
		},
		{
			minColumns: 18,
			maxColumns: 29,
			want:       []string{"84%", "16718/20000"},
		},
		{
			minColumns: 30,
			maxColumns: 59,
			want:       []string{"84%", "16718/20000", "16.8h"},
		},
		{
			minColumns: 60,
			maxColumns: 79,
			want:       []string{"84%", "16718/20000", "16.8h", "loss=0.1987"},
		},
		{
			minColumns: 80,
			maxColumns: 104,
			want:       []string{"84%", "16718/20000", "16.8h", "200.0 it/h", "loss=0.1987"},
		},
		{
			minColumns: 105,
			maxColumns: 160,
			want:       []string{"Pre-Training", "84%", "█", "16718/20000", "16.8h", "200.0 it/h", "loss=0.1987"},
		},
	}

	for _, c := range cases {
		bar := progress.NewProgressBar("Pre-Training", 20000, io.Discard)
		for columns := c.minColumns; columns <= c.maxColumns; columns++ {
			got := progress.Line(bar, 16718, columns, "331.9s", "16.8h", 200, "loss=0.1987(ppl=1.2198)")
			if width := utf8.RuneCountInString(got); width >= columns {
				t.Errorf("line(16718, %d) = %q (width %d), want width < %d", columns, got, width, columns)
			}

			for _, want := range c.want {
				if !strings.Contains(got, want) {
					t.Errorf("line(16718, %d) = %q, want output containing %q", columns, got, want)
				}
			}
		}
	}
}
