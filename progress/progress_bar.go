package progress

import (
	"fmt"
	"io"
	"os"
	"strings"
	"time"
	"unicode/utf8"

	"golang.org/x/term"
)

type ProgressBar struct {
	total      int
	desc       string
	startTime  time.Time
	startCount int
	lastTime   time.Time
	lastCount  int
	writer     io.Writer
}

func NewProgressBar(desc string, total int, w io.Writer) *ProgressBar {
	now := time.Now()
	return &ProgressBar{
		desc:      desc,
		total:     total,
		startTime: now,
		lastTime:  now,
		writer:    w,
	}
}

// Resume displays the saved progress and starts timing from that count.
func (p *ProgressBar) Resume(current int) {
	p.startTime = time.Now()
	p.lastTime = p.startTime
	p.startCount = current
	p.lastCount = current
	p.Update(current)
}

func (p *ProgressBar) Update(current int, postfix ...string) {
	now := time.Now()
	elapsed := now.Sub(p.startTime).Seconds()

	var speed float64
	if seconds := now.Sub(p.lastTime).Seconds(); seconds > 0 {
		speed = float64(current-p.lastCount) / seconds * 3600
	}

	eta := "?"
	if completed := current - p.startCount; completed > 0 {
		eta = format(elapsed / float64(completed) * float64(p.total-current))
	}

	// Recheck on each update so resizing the terminal takes effect immediately.
	columns := 0
	if f, ok := p.writer.(*os.File); ok {
		columns, _, _ = term.GetSize(int(f.Fd()))
	}

	line := p.line(current, columns, format(elapsed), eta, speed, strings.Join(postfix, " "))
	prefix := "\r"
	if columns > 0 {
		prefix += "\x1b[2K"
	}

	if _, err := fmt.Fprint(p.writer, prefix, line); err != nil {
		fmt.Println(err)
	}

	p.lastTime = now
	p.lastCount = current
	if current >= p.total {
		if _, err := fmt.Fprint(p.writer, "\n"); err != nil {
			fmt.Println(err)
		}
	}
}

func (p *ProgressBar) line(current, columns int, elapsed, eta string, speed float64, postfix string) string {
	fraction := float64(current) / float64(p.total)
	percent := fmt.Sprintf("%3.0f%%", fraction*100)
	count := fmt.Sprintf("%d/%d", current, p.total)
	stats := fmt.Sprintf("[%s<%s, %.1f it/h]", elapsed, eta, speed)

	if postfix != "" {
		stats += " " + postfix
	}

	left := fmt.Sprintf("%-12s %s|", p.desc, percent)
	right := "| " + count + " " + stats
	width := 30

	if columns > 0 {
		// Leave the last column free to avoid automatic wrapping.
		limit := columns - 1
		width = min(width, limit-utf8.RuneCountInString(left+right))
		if width < 1 {
			for _, line := range []string{
				percent + " " + count + " " + stats,
				percent + " " + count + " ETA " + eta + " " + postfix,
				percent + " " + count + " ETA " + eta,
				percent + " " + count,
				percent,
			} {
				if utf8.RuneCountInString(line) <= limit {
					return line
				}
			}

			return ""
		}
	}

	filled := int(fraction * float64(width))
	return left + strings.Repeat("█", filled) + strings.Repeat("-", width-filled) + right
}

func format(sec float64) string {
	if sec >= 600*60 {
		return fmt.Sprintf("%.1fh", sec/3600)
	}

	if sec >= 600 {
		return fmt.Sprintf("%.1fm", sec/60)
	}

	return fmt.Sprintf("%.1fs", sec)
}
