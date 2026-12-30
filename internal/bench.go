package internal

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"strings"
	"sync"
	"time"
)

// Generator is the per-backend request interface both clients satisfy.
type Generator interface {
	Generate(ctx context.Context, model, prompt string) (string, string, map[string]any, error)
	Convert(final map[string]any) *Stats
}

// Target is one backend-qualified benchmark target.
type Target struct {
	Backend string // ollama or llamacpp
	Name    string // model name without the backend prefix
	Arg     string // raw argument as given
}

// ParseTarget splits a "backend:name" argument into a target.
// An argument without a known prefix targets ollama.
func ParseTarget(arg string) Target {
	if name, ok := strings.CutPrefix(arg, "ollama:"); ok {
		return Target{Backend: "ollama", Name: name, Arg: arg}
	}
	if name, ok := strings.CutPrefix(arg, "llamacpp:"); ok {
		return Target{Backend: "llamacpp", Name: name, Arg: arg}
	}
	return Target{Backend: "ollama", Name: arg, Arg: arg}
}

// Result holds one model's benchmark result.
// TimedOut marks a timeout error and is excluded from JSON.
type Result struct {
	Model        string `json:"model"`
	Output       string `json:"output"`
	Intermediate string `json:"intermediate"`
	Error        string `json:"error"`
	Stats        *Stats `json:"stats,omitempty"`
	TimedOut     bool   `json:"-"`
}

// ReadPrompt reads the prompt from r until EOF.
func ReadPrompt(r io.Reader) ([]byte, error) {
	return io.ReadAll(r)
}

// WriteResults writes one JSON array of results to w.
func WriteResults(w io.Writer, results []Result) error {
	data, err := json.MarshalIndent(results, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	_, err = w.Write(data)
	return err
}

// Run benchmarks prompt against targets in argument order.
// It limits concurrent requests to concurrency and continues past per-target errors.
func Run(targets []Target, prompt string, concurrency int, timeout time.Duration, clients map[string]Generator) []Result {
	results := make([]Result, len(targets))
	if concurrency < 1 {
		concurrency = 1
	}
	jobs := make(chan struct{}, concurrency)
	var wg sync.WaitGroup
	for i, target := range targets {
		wg.Add(1)
		go func(i int, target Target) {
			defer wg.Done()
			jobs <- struct{}{}
			defer func() { <-jobs }()
			gen := clients[target.Backend]
			if gen == nil {
				results[i] = Result{Model: target.Arg, Error: "unknown backend " + target.Backend}
				return
			}
			ctx, cancel := context.WithTimeout(context.Background(), timeout)
			defer cancel()
			output, intermediate, final, err := gen.Generate(ctx, target.Name, prompt)
			r := Result{Model: target.Arg, Output: output, Intermediate: intermediate}
			if err != nil {
				r.Error = err.Error()
				r.TimedOut = IsTimeout(err) || errors.Is(ctx.Err(), context.DeadlineExceeded)
			}
			if final != nil {
				r.Stats = gen.Convert(final)
			}
			results[i] = r
		}(i, target)
	}
	wg.Wait()
	return results
}
