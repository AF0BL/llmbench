package main

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	"llmbench/internal"
)

const (
	defaultConcurrency    = 3
	defaultTimeoutSeconds = 600
	defaultBaseURL        = "http://127.0.0.1:11434"
	defaultLlamaBaseURL   = "http://127.0.0.1:8080"
	exitSuccess           = 0
	exitModelError        = 1
	exitUsage             = 2
	exitTimeout           = 3
	exitDuplicate         = 4
)

type config struct {
	concurrency    int
	timeoutSeconds int
	help           bool
	models         []string
}

const usage = `Usage: llmbench [flags] model [model ...]

llmbench benchmarks one prompt from stdin against one or more models
served by Ollama or llama.cpp. A bare name and an "ollama:" prefix
target Ollama; a "llamacpp:" prefix targets a llama.cpp server, which
serves the model loaded at startup and ignores the name. Mixed targets
are allowed in one run. It writes one JSON array with one result object
per model to stdout. It writes errors to stderr.

Flags:
  -n, --number N       Limit concurrent requests to N. Default 3.
  --timeoutseconds S   Set the per request timeout to S seconds. Default 600.
  --help               Write this usage and the exit codes, then exit.

Environment:
  OLLAMA_BASE          Set the Ollama base URL. Default http://127.0.0.1:11434.
  LLAMACPP_BASE        Set the llama.cpp base URL. Default http://127.0.0.1:8080.

Exit codes:
  0  Every model succeeded.
  1  One or more models failed with non-timeout errors.
  2  No model arguments or an empty prompt on stdin.
  3  One or more models timed out and no other error occurred.
  4  Duplicate model names.
`

func main() {
	cfg, err := parseConfig(os.Args[1:])
	if err != nil {
		fmt.Fprintf(os.Stderr, "llmbench: %v\n", err)
		os.Exit(exitUsage)
	}
	if cfg.help {
		fmt.Print(usage)
		os.Exit(exitSuccess)
	}
	if len(cfg.models) == 0 {
		fmt.Fprintln(os.Stderr, "llmbench: no model arguments")
		os.Exit(exitUsage)
	}
	if dup := firstDuplicate(cfg.models); dup != "" {
		fmt.Fprintf(os.Stderr, "llmbench: duplicate model name %q\n", dup)
		os.Exit(exitDuplicate)
	}
	prompt, err := internal.ReadPrompt(os.Stdin)
	if err != nil {
		fmt.Fprintf(os.Stderr, "llmbench: reading stdin: %v\n", err)
		os.Exit(exitUsage)
	}
	if strings.TrimSpace(string(prompt)) == "" {
		fmt.Fprintln(os.Stderr, "llmbench: empty prompt on stdin")
		os.Exit(exitUsage)
	}
	targets := make([]internal.Target, len(cfg.models))
	needOllama, needLlama := false, false
	for i, arg := range cfg.models {
		targets[i] = internal.ParseTarget(arg)
		if targets[i].Backend == "llamacpp" {
			needLlama = true
		} else {
			needOllama = true
		}
	}
	clients := make(map[string]internal.Generator, 2)
	if needOllama {
		base := os.Getenv("OLLAMA_BASE")
		if base == "" {
			base = defaultBaseURL
		}
		clients["ollama"] = internal.NewOllamaClient(base)
	}
	if needLlama {
		base := os.Getenv("LLAMACPP_BASE")
		if base == "" {
			base = defaultLlamaBaseURL
		}
		clients["llamacpp"] = internal.NewLlamaClient(base)
	}
	timeout := time.Duration(cfg.timeoutSeconds) * time.Second
	results := internal.Run(targets, string(prompt), cfg.concurrency, timeout, clients)
	if err := internal.WriteResults(os.Stdout, results); err != nil {
		fmt.Fprintf(os.Stderr, "llmbench: writing results: %v\n", err)
		os.Exit(exitModelError)
	}
	os.Exit(exitCode(results))
}

// parseConfig parses flags and collects the model arguments.
func parseConfig(args []string) (config, error) {
	cfg := config{concurrency: defaultConcurrency, timeoutSeconds: defaultTimeoutSeconds}
	for i := 0; i < len(args); i++ {
		arg := args[i]
		var name, value string
		switch {
		case arg == "-n" || arg == "--number" || arg == "--timeoutseconds":
			if i+1 >= len(args) {
				return cfg, fmt.Errorf("flag %s requires a value", arg)
			}
			i++
			name, value = arg, args[i]
		case strings.HasPrefix(arg, "-n="):
			name, value = "-n", strings.TrimPrefix(arg, "-n=")
		case strings.HasPrefix(arg, "--number="):
			name, value = "--number", strings.TrimPrefix(arg, "--number=")
		case strings.HasPrefix(arg, "--timeoutseconds="):
			name, value = "--timeoutseconds", strings.TrimPrefix(arg, "--timeoutseconds=")
		case arg == "--help":
			cfg.help = true
			continue
		case strings.HasPrefix(arg, "-"):
			return cfg, fmt.Errorf("unknown flag %s", arg)
		default:
			cfg.models = append(cfg.models, arg)
			continue
		}
		if name == "-n" || name == "--number" {
			n, err := strconv.Atoi(value)
			if err != nil || n < 1 {
				return cfg, fmt.Errorf("invalid concurrency value %q", value)
			}
			cfg.concurrency = n
			continue
		}
		t, err := strconv.Atoi(value)
		if err != nil || t < 1 {
			return cfg, fmt.Errorf("invalid timeout value %q", value)
		}
		cfg.timeoutSeconds = t
	}
	return cfg, nil
}

// firstDuplicate returns the first repeated model name or an empty string.
func firstDuplicate(models []string) string {
	seen := make(map[string]bool, len(models))
	for _, m := range models {
		if seen[m] {
			return m
		}
		seen[m] = true
	}
	return ""
}

// exitCode selects the process exit code for the results.
func exitCode(results []internal.Result) int {
	errCount := 0
	timeoutCount := 0
	for _, r := range results {
		if r.Error != "" {
			errCount++
			if r.TimedOut {
				timeoutCount++
			}
		}
	}
	switch {
	case errCount == 0:
		return exitSuccess
	case errCount == timeoutCount:
		return exitTimeout
	default:
		return exitModelError
	}
}
