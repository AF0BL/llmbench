package internal

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// LlamaClient posts chat requests to one llama.cpp server base URL.
// The server applies the chat template server side, so the prompt is sent as one user message.
type LlamaClient struct {
	BaseURL string
	HTTP    *http.Client
}

// NewLlamaClient returns a client for baseURL.
func NewLlamaClient(baseURL string) *LlamaClient {
	return &LlamaClient{
		BaseURL: strings.TrimRight(baseURL, "/"),
		HTTP:    &http.Client{},
	}
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatRequest struct {
	Model    string        `json:"model"`
	Messages []chatMessage `json:"messages"`
	Stream   bool          `json:"stream"`
}

// Generate posts one streaming chat completion request.
// It returns the accumulated output text, the accumulated intermediate thinking text, and the final timings object.
// On error it returns the partial text accumulated so far.
func (c *LlamaClient) Generate(ctx context.Context, model, prompt string) (string, string, map[string]any, error) {
	payload, err := json.Marshal(chatRequest{
		Model:    model,
		Messages: []chatMessage{{Role: "user", Content: prompt}},
		Stream:   true,
	})
	if err != nil {
		return "", "", nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+"/v1/chat/completions", bytes.NewReader(payload))
	if err != nil {
		return "", "", nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	start := time.Now()
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return "", "", nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", "", nil, statusError(resp)
	}
	output, intermediate, final, err := decodeLlamaStream(resp.Body)
	if err == nil && final == nil {
		err = errors.New("empty response stream")
	}
	if err == nil && final != nil {
		ms := int64(math.Ceil(time.Since(start).Seconds() * 1000))
		if _, exists := final["total_ms"]; !exists {
			final["total_ms"] = json.Number(strconv.FormatInt(ms, 10))
		}
	}
	return output, intermediate, final, err
}

// Convert converts the final llama.cpp timings object to Stats.
func (c *LlamaClient) Convert(final map[string]any) *Stats {
	return ConvertLlamaTimings(final)
}

// decodeLlamaStream decodes one OpenAI compatible SSE stream from llama.cpp.
// It accumulates content deltas into output text, reasoning_content deltas and
// inline think tags into intermediate thinking text, and keeps the last timings object.
// When the stream carries no timings, it derives decode stats from wall clock chunk arrival.
func decodeLlamaStream(r io.Reader) (string, string, map[string]any, error) {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 0, 64*1024), 1<<20)
	var split thinkSplitter
	var intermediate strings.Builder
	var firstDelta time.Time
	var deltas int
	var final map[string]any
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(line[len("data:"):])
		if data == "[DONE]" {
			break
		}
		dec := json.NewDecoder(strings.NewReader(data))
		dec.UseNumber()
		var obj map[string]any
		if err := dec.Decode(&obj); err != nil {
			out, inter := split.result()
			return out, intermediate.String() + inter, final, err
		}
		if msg, ok := errorField(obj); ok {
			out, inter := split.result()
			return out, intermediate.String() + inter, final, errors.New(msg)
		}
		if tim, ok := obj["timings"].(map[string]any); ok {
			final = tim
		}
		if delta := deltaText(obj, "reasoning_content"); delta != "" {
			deltas++
			if firstDelta.IsZero() {
				firstDelta = time.Now()
			}
			intermediate.WriteString(delta)
		}
		if delta := deltaText(obj, "content"); delta != "" {
			deltas++
			if firstDelta.IsZero() {
				firstDelta = time.Now()
			}
			split.feed(delta)
		}
	}
	if err := scanner.Err(); err != nil {
		out, inter := split.result()
		return out, intermediate.String() + inter, final, err
	}
	if final == nil && deltas > 1 && !firstDelta.IsZero() {
		elapsed := time.Since(firstDelta)
		if elapsed > 0 {
			final = wallTimings(deltas, elapsed)
		}
	}
	out, inter := split.result()
	return out, intermediate.String() + inter, final, nil
}

// errorField extracts an error message from a stream object, if present.
func errorField(obj map[string]any) (string, bool) {
	switch e := obj["error"].(type) {
	case string:
		if e != "" {
			return e, true
		}
	case map[string]any:
		if m, ok := e["message"].(string); ok && m != "" {
			return m, true
		}
	}
	return "", false
}

// deltaText extracts one text field from the first choice delta of a chunk.
func deltaText(obj map[string]any, field string) string {
	choices, ok := obj["choices"].([]any)
	if !ok || len(choices) == 0 {
		return ""
	}
	choice, ok := choices[0].(map[string]any)
	if !ok {
		return ""
	}
	delta, ok := choice["delta"].(map[string]any)
	if !ok {
		return ""
	}
	text, _ := delta[field].(string)
	return text
}

// wallTimings derives fallback decode stats from chunk count and elapsed wall time.
func wallTimings(deltas int, elapsed time.Duration) map[string]any {
	return map[string]any{
		"predicted_n":          json.Number(strconv.Itoa(deltas)),
		"predicted_ms":         json.Number(strconv.FormatFloat(elapsed.Seconds()*1000, 'f', -1, 64)),
		"predicted_per_second": json.Number(strconv.FormatFloat(float64(deltas-1)/elapsed.Seconds(), 'f', -1, 64)),
	}
}

// ConvertLlamaTimings converts a llama.cpp timings object to Stats.
// Millisecond floats round up and per second rates pass through.
// It returns nil when the object omits every stat.
func ConvertLlamaTimings(tim map[string]any) *Stats {
	if tim == nil {
		return nil
	}
	s := &Stats{
		PromptEvalCount:       countField(tim, "prompt_n"),
		PromptEvalCachedCount: countField(tim, "cache_n"),
		PromptEvalDurationMs:  ceilMs(tim, "prompt_ms"),
		EvalCount:             countField(tim, "predicted_n"),
		EvalDurationMs:        ceilMs(tim, "predicted_ms"),
		TokensPerSecond:       rate(tim, "predicted_per_second"),
		PromptTokensPerSecond: rate(tim, "prompt_per_second"),
		DraftCount:            countField(tim, "draft_n"),
		DraftAccepted:         countField(tim, "draft_n_accepted"),
	}
	if i, ok := int64Field(tim, "total_ms"); ok {
		s.TotalDurationMs = &i
	}
	if *s == (Stats{}) {
		return nil
	}
	return s
}

// ceilMs converts one millisecond float field to an integer rounded up.
func ceilMs(tim map[string]any, key string) *int64 {
	n, ok := tim[key].(json.Number)
	if !ok {
		return nil
	}
	f, err := n.Float64()
	if err != nil {
		return nil
	}
	ms := int64(math.Ceil(f))
	return &ms
}

// rate converts one per second float field to a pointer or nil.
func rate(tim map[string]any, key string) *float64 {
	n, ok := tim[key].(json.Number)
	if !ok {
		return nil
	}
	f, err := n.Float64()
	if err != nil {
		return nil
	}
	return &f
}
