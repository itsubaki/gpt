package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime/pprof"

	F "github.com/itsubaki/autograd/function"
	"github.com/itsubaki/autograd/hook"
	"github.com/itsubaki/autograd/math"
	"github.com/itsubaki/autograd/optimizer"
	"github.com/itsubaki/gpt/checkpoint"
	"github.com/itsubaki/gpt/dataloader"
	"github.com/itsubaki/gpt/model"
	"github.com/itsubaki/gpt/progress"
)

func main() {
	// parameters
	var vocabSize, contextLen, embedDim, numOfHeads, numOfBlocks int
	var theta, learningRate, beta1, beta2, weightDecay, clip float64
	var maxIters, batchSize int
	var tokensPath, modelPath string
	var usePProf, resume bool
	var checkpointPath string
	flag.IntVar(&vocabSize, "vocab-size", 1000, "vocabulary size")
	flag.IntVar(&contextLen, "context-len", 256, "maximum context length")
	flag.IntVar(&embedDim, "embed-dim", 384, "embedding dimension")
	flag.IntVar(&numOfHeads, "num-of-heads", 6, "number of heads")
	flag.IntVar(&numOfBlocks, "num-of-blocks", 6, "number of blocks")
	flag.Float64Var(&theta, "theta", 10000, "theta for RoPE")
	flag.Float64Var(&learningRate, "learning-rate", 3e-4, "learning rate")
	flag.Float64Var(&beta1, "beta1", 0.9, "beta1 for AdamW optimizer")
	flag.Float64Var(&beta2, "beta2", 0.999, "beta2 for AdamW optimizer")
	flag.Float64Var(&weightDecay, "weight-decay", 0.01, "weight decay for AdamW optimizer")
	flag.Float64Var(&clip, "clip", 1.0, "gradient clipping value")
	flag.IntVar(&maxIters, "max-iters", 20000, "number of maximum iterations")
	flag.IntVar(&batchSize, "batch-size", 32, "batch size")
	flag.StringVar(&tokensPath, "tokens-path", "testdata/tiny_codes.bin", "path to the tokens gob file")
	flag.StringVar(&modelPath, "model-path", "testdata/model_gpt.gob", "path to the model gob file")
	flag.BoolVar(&usePProf, "pprof", false, "enable pprof")
	flag.StringVar(&checkpointPath, "checkpoint-path", "", "training checkpoint (default <model-path>.checkpoint)")
	flag.BoolVar(&resume, "resume", false, "resume from the training checkpoint")
	flag.Parse()

	if checkpointPath == "" {
		checkpointPath = modelPath + ".checkpoint"
	}

	paths := []string{tokensPath, modelPath, modelPath + ".min", "loss.csv"}
	if usePProf {
		paths = append(paths, "cpu.prof")
	}
	if err := validateCheckpointPath(checkpointPath, paths...); err != nil {
		panic(err)
	}

	if usePProf {
		fmt.Println("Starting CPU profiling...")
		f, err := os.Create("cpu.prof")
		if err != nil {
			panic(err)
		}
		defer func() {
			if err := f.Close(); err != nil {
				fmt.Println(err)
			}
		}()

		if err := pprof.StartCPUProfile(f); err != nil {
			panic(err)
		}
		defer pprof.StopCPUProfile()
	}

	tokens := dataloader.MustLoadTokens(tokensPath)

	run, done := func() (*checkpoint.Checkpoint, bool) {
		if resume {
			cp, err := checkpoint.Load(checkpointPath, tokens)
			if err != nil {
				panic(err)
			}

			if cp.Optimizer.Iter >= maxIters {
				return nil, true
			}

			return cp, false
		}

		return &checkpoint.Checkpoint{
			Model: model.NewGPT(
				vocabSize,
				contextLen,
				embedDim,
				numOfHeads,
				numOfBlocks,
				float32(theta),
			),
			Optimizer: &optimizer.AdamW{
				Alpha:       float32(learningRate),
				Beta1:       float32(beta1),
				Beta2:       float32(beta2),
				WeightDecay: float32(weightDecay),
			},
			Loader: &dataloader.DataLoader{
				BatchSize: batchSize,
				Shuffle:   true,
				Dataset:   dataloader.NewTokenDataset(tokens, contextLen),
			},
			Clip:    float32(clip),
			MinLoss: 1.0,
		}, false
	}()

	if done {
		fmt.Printf("Already completed %d iterations.\n", maxIters)
		return
	}

	m := run.Model
	fmt.Println("model parameters:")
	fmt.Println(" VocabSize    :", m.VocabSize)
	fmt.Println(" MaxContextLen:", m.MaxContextLen)
	fmt.Println(" EmbedDim     :", m.EmbedDim)
	fmt.Println(" NumOfHeads   :", m.NumOfHeads)
	fmt.Println(" NumOfBlocks  :", m.NumOfBlocks)
	fmt.Println(" Params.Size  :", m.Params().Size())

	// save loss to csv
	f, err := os.Create("loss.csv")
	if err != nil {
		panic(err)
	}
	defer func() { _ = f.Close() }()

	w := csv.NewWriter(f)
	defer w.Flush()
	// Discard rows from iterations after the last successful checkpoint.
	for i, loss := range run.Losses {
		if err := write(w, i, loss); err != nil {
			panic(err)
		}
	}

	// progress bar
	bar := progress.NewProgressBar("Pre-Training", maxIters, os.Stdout)
	bar.Update(run.Optimizer.Iter)

	// training loop
	for i := run.Optimizer.Iter; i < maxIters; i++ {
		loss := TrainStep(run)

		// flush loss
		if err := write(w, i, loss); err != nil {
			panic(err)
		}

		if loss < run.MinLoss {
			if err := save(modelPath+".min", m); err != nil {
				panic(err)
			}

			run.MinLoss = loss
		}

		if (i+1)%100 == 0 || i+1 == maxIters {
			if err := run.Save(checkpointPath); err != nil {
				panic(err)
			}
			if err := save(modelPath, m); err != nil {
				panic(err)
			}
		}

		// update progress bar
		bar.Update(i+1, fmt.Sprintf("loss=%.4f(ppl=%.4f)", loss, math.Exp(loss)))
	}

	fmt.Println()
}

func validateCheckpointPath(checkpoint string, paths ...string) error {
	info, name, err := fileIdentity(checkpoint)
	if err != nil {
		return err
	}

	for _, path := range paths {
		other, base, err := fileIdentity(path)
		if err != nil {
			return err
		}

		if name == base && os.SameFile(info, other) {
			return fmt.Errorf("checkpoint path %q conflicts with %q", checkpoint, path)
		}
	}

	return nil
}

// For a new output, identify the parent directory and the name to create.
func fileIdentity(path string) (os.FileInfo, string, error) {
	info, err := os.Stat(path)
	if !os.IsNotExist(err) {
		return info, "", err
	}

	// A dangling symlink could point to another output once it is created.
	if _, err := os.Lstat(path); err == nil {
		return nil, "", fmt.Errorf("broken symlink: %s", path)
	}

	dir, name := filepath.Split(path)
	if dir == "" {
		dir = "."
	}

	parent, err := os.Stat(dir)
	return parent, name, err
}

// TrainStep trains on the next batch and records and returns its loss.
func TrainStep(run *checkpoint.Checkpoint) float32 {
	// batch
	x, y := run.Loader.Batch()

	// forward
	logits := run.Model.Forward(x)
	loss := F.CrossEntropy(
		F.Reshape(-1, logits.Size(-1))(logits), // (B, C, V) -> (B*C, V)
		F.Reshape(-1)(y),                       // (B, C) -> (B*C)
	)

	// backward and update
	run.Model.Cleargrads()
	loss.Backward()
	hook.ClipGrad(run.Clip)(run.Model.Params())
	run.Optimizer.Update(run.Model.Params())
	run.Losses = append(run.Losses, loss.At())
	return loss.At()
}

func write(w *csv.Writer, iter int, loss float32) error {
	if err := w.Write([]string{
		fmt.Sprintf("%d", iter),
		fmt.Sprintf("%.4f", loss),
	}); err != nil {
		return err
	}

	w.Flush()
	if err := w.Error(); err != nil {
		return err
	}

	return nil
}

func save(path string, m *model.GPT) error {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("create: %w", err)
	}
	defer func() { _ = f.Close() }()

	if err := m.Save(f); err != nil {
		return fmt.Errorf("save: %w", err)
	}

	return nil
}
