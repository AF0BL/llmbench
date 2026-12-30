# AGENTS.md

## Objective

Build `llmbench`, a Linux command line application in Go. `llmbench` benchmarks one prompt against one or more models served by Ollama or llama.cpp and writes one JSON document to stdout.

## End state

`go build ./...` and `go test ./...` pass clean. The binary reads one prompt from stdin until EOF. It invokes each named model concurrently and writes one JSON array to stdout. Each array element holds one model's result. All errors go to stderr.

## Interface

Model names come from non-flag arguments. The prompt comes from stdin until EOF. Missing models or an empty prompt exit 2. Duplicate model names exit 4 before any request starts.

Declare flags:

- `-n`, `--number`: concurrent request limit. Default 3.
- `--timeoutseconds`: per request timeout in seconds. Default 600.
- `--help`: write usage and exit codes 0, 1, 2, 3, and 4, then exit 0.

Read environment: `OLLAMA_BASE` sets the Ollama base URL. Default `http://127.0.0.1:11434`.

## Wire protocol

Invoke `POST {OLLAMA_BASE}/api/generate` with streaming enabled. Decode the newline delimited JSON stream. Accumulate `response` fields into the model output. Mine the final stream object for stats.

## Backends

Model arguments may carry a backend prefix. A bare name and an `ollama:` prefix target Ollama. A `llamacpp:` prefix targets a llama.cpp server, which serves the model loaded at startup and ignores the name. Mixed targets are allowed in one run; the JSON array preserves argument order.

Read environment: `LLAMACPP_BASE` sets the llama.cpp base URL. Default `http://127.0.0.1:8080`.

## llama.cpp wire protocol

Invoke `POST {LLAMACPP_BASE}/v1/chat/completions` with streaming enabled. The prompt goes into one user message; the server applies the chat template. Decode the `data: {json}` server-sent-event stream; `data: [DONE]` terminates it. Accumulate `choices[0].delta.content` into the model output and `choices[0].delta.reasoning_content` into intermediate thinking text. Inline think tags inside content deltas count as intermediate thinking text. Keep the last `timings` object.

Map the timings object to stats: `prompt_n` to `prompt_eval_count`, `cache_n` to `prompt_eval_cached_count`, `prompt_ms` to `prompt_eval_duration_ms`, `predicted_n` to `eval_count`, `predicted_ms` to `eval_duration_ms`, `predicted_per_second` to `tokens_per_second`, `prompt_per_second` to `prompt_tokens_per_second`, `draft_n` to `draft_n`, `draft_n_accepted` to `draft_n_accepted`. Millisecond floats round up to the nearest integer. Total duration is measured client side. When the stream omits `timings`, derive decode stats from wall clock chunk arrival times.

## Per-model object

Each JSON array element holds these keys: `model`, `output`, `error`, `stats`.

`output` holds the accumulated response text, empty or truncated on error. `error` holds an empty string on success or a message string on failure. Omit `stats` when an error precedes the stats.

`stats` holds `total_duration_ms`, `load_duration_ms`, `prompt_eval_count`, `prompt_eval_cached_count`, `prompt_eval_duration_ms`, `eval_count`, `eval_duration_ms`, `tokens_per_second`. Omit any stat the final stream object omits. Ollama runs omit `draft_n`, `draft_n_accepted`, and `prompt_tokens_per_second`; llama.cpp runs fill them when the timings object provides them. Exclude `done`, `response`, and `context`.

Convert every Ollama nanosecond duration to milliseconds. Round up to the nearest integer and append the `_ms` suffix. Compute `tokens_per_second` as `eval_count / eval_duration * 1e9` from raw nanoseconds before conversion.

## Concurrency and ordering

Limit concurrent requests with `-n`. The JSON array preserves the model argument order regardless of completion order. Continue executing after a per-model error.

## Exit codes

- 0: every model succeeded.
- 1: one or more models failed with non-timeout errors.
- 2: no model arguments or empty prompt on stdin.
- 3: one or more models timed out and no other error occurred.
- 4: duplicate model names.

## Repository rules

Declare module path `llmbench` in `go.mod`, a bare local name, never fetched remotely. Target Go 1.24 with stdlib only. Both internal files declare `package internal`.

- `cmd/llmbench/main.go`: entry point, flag parsing, usage, exit code selection.
- `internal/ollama.go`: Ollama HTTP client, stream decoding, stats conversion.
- `internal/llamacpp.go`: llama.cpp HTTP client, SSE decoding, timings conversion.
- `internal/bench.go`: backend parsing, request scheduling, stdin and stdout processing, result assembly.

Write the actual output only to stdout. Write errors to stderr. Follow Linux standards.
