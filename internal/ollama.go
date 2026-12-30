package internal

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
)

// Stats holds the per-model statistics converted from the final stream object.
// Nil fields mark stats the final stream object omits.
type Stats struct {
	TotalDurationMs       *int64   `json:"total_duration_ms,omitempty"`
	LoadDurationMs        *int64   `json:"load_duration_ms,omitempty"`
	PromptEvalCount       *int     `json:"prompt_eval_count,omitempty"`
	PromptEvalCachedCount *int     `json:"prompt_eval_cached_count,omitempty"`
	PromptEvalDurationMs  *int64   `json:"prompt_eval_duration_ms,omitempty"`
	EvalCount             *int     `json:"eval_count,omitempty"`
	EvalDurationMs        *int64   `json:"eval_duration_ms,omitempty"`
	TokensPerSecond       *float64 `json:"tokens_per_second,omitempty"`
	DraftCount            *int     `json:"draft_n,omitempty"`
	DraftAccepted         *int     `json:"draft_n_accepted,omitempty"`
	PromptTokensPerSecond *float64 `json:"prompt_tokens_per_second,omitempty"`
}

// Client posts generate requests to one Ollama base URL.
type Client struct {
	BaseURL string
	HTTP    *http.Client
}

// NewOllamaClient returns a client for baseURL.
func NewOllamaClient(baseURL string) *Client {
	return &Client{
		BaseURL: strings.TrimRight(baseURL, "/"),
		HTTP:    &http.Client{},
	}
}

type generateRequest struct {
	Model  string `json:"model"`
	Prompt string `json:"prompt"`
	Stream bool   `json:"stream"`
}

// Generate posts one streaming generate request.
// It returns the accumulated output text, the accumulated intermediate thinking text, and the final stream object.
// On error it returns the partial text accumulated so far.
func (c *Client) Generate(ctx context.Context, model, prompt string) (string, string, map[string]any, error) {
	payload, err := json.Marshal(generateRequest{Model: model, Prompt: prompt, Stream: true})
	if err != nil {
		return "", "", nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+"/api/generate", bytes.NewReader(payload))
	if err != nil {
		return "", "", nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return "", "", nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", "", nil, statusError(resp)
	}
	output, intermediate, final, err := decodeStream(resp.Body)
	if err == nil && final == nil {
		err = errors.New("empty response stream")
	}
	return output, intermediate, final, err
}

// statusError extracts the error message from a non-200 response body.
// The error field may be a plain string or an object with a message field.
func statusError(resp *http.Response) error {
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
	var obj struct {
		Error json.RawMessage `json:"error"`
	}
	if json.Unmarshal(body, &obj) == nil && len(obj.Error) > 0 {
		var msg string
		if json.Unmarshal(obj.Error, &msg) == nil && msg != "" {
			return errors.New(msg)
		}
		var detailed struct {
			Message string `json:"message"`
		}
		if json.Unmarshal(obj.Error, &detailed) == nil && detailed.Message != "" {
			return errors.New(detailed.Message)
		}
	}
	return fmt.Errorf("http status %d", resp.StatusCode)
}

const (
	thinkOpen  = "<think>"
	thinkClose = "</think>"
)

// splitState tracks how response text splits into intermediate and output text.
type splitState int

const (
	splitUndecided splitState = iota
	splitIntermediate
	splitOutput
)

// thinkSplitter separates thinking tokens from output tokens in the response text.
// It buffers text until a think tag is complete, so tags split across chunks are handled.
type thinkSplitter struct {
	state        splitState
	raw          strings.Builder
	intermediate strings.Builder
	output       strings.Builder
}

// trimLeadingOpenTag deletes one leading thinkOpen tag from text.
func trimLeadingOpenTag(text string) string {
	return strings.TrimPrefix(text, thinkOpen)
}

// feed appends one response chunk and advances the split state.
func (s *thinkSplitter) feed(text string) {
	switch s.state {
	case splitUndecided:
		s.raw.WriteString(text)
		r := s.raw.String()
		if strings.HasPrefix(r, thinkOpen) {
			s.state = splitIntermediate
			s.raw.Reset()
			s.intermediate.WriteString(r[len(thinkOpen):])
			s.moveCloseTag()
			return
		}
		if i := strings.Index(r, thinkClose); i >= 0 {
			s.state = splitOutput
			s.raw.Reset()
			s.intermediate.WriteString(trimLeadingOpenTag(r[:i]))
			s.output.WriteString(r[i+len(thinkClose):])
		}
	case splitIntermediate:
		s.intermediate.WriteString(text)
		s.moveCloseTag()
	case splitOutput:
		s.output.WriteString(text)
	}
}

// moveCloseTag moves text after the first thinkClose tag from intermediate to output.
func (s *thinkSplitter) moveCloseTag() {
	b := s.intermediate.String()
	i := strings.Index(b, thinkClose)
	if i < 0 {
		return
	}
	s.state = splitOutput
	s.intermediate.Reset()
	s.intermediate.WriteString(trimLeadingOpenTag(b[:i]))
	s.output.WriteString(b[i+len(thinkClose):])
}

// result returns the accumulated intermediate text and output text.
// Undecided text becomes output because the stream showed no closing tag.
func (s *thinkSplitter) result() (string, string) {
	if s.state == splitUndecided {
		return "", s.raw.String()
	}
	return s.intermediate.String(), s.output.String()
}

// decodeStream decodes the newline delimited JSON stream.
// It accumulates output text, intermediate thinking text, and the final stream object.
// The thinking field and response text before a closing think tag both count as intermediate text.
func decodeStream(r io.Reader) (string, string, map[string]any, error) {
	dec := json.NewDecoder(r)
	dec.UseNumber()
	var thinking strings.Builder
	var split thinkSplitter
	var final map[string]any
	for {
		var obj map[string]any
		if err := dec.Decode(&obj); err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			intermediate, output := split.result()
			return output, thinking.String() + intermediate, final, err
		}
		if obj == nil {
			continue
		}
		if msg, ok := obj["error"].(string); ok && msg != "" {
			intermediate, output := split.result()
			return output, thinking.String() + intermediate, final, errors.New(msg)
		}
		if text, ok := obj["thinking"].(string); ok && text != "" {
			thinking.WriteString(text)
		}
		if text, ok := obj["response"].(string); ok && text != "" {
			split.feed(text)
		}
		final = obj
	}
	intermediate, output := split.result()
	return output, thinking.String() + intermediate, final, nil
}

// IsTimeout reports whether err is a timeout error.
func IsTimeout(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	var ne net.Error
	if errors.As(err, &ne) {
		return ne.Timeout()
	}
	return false
}

// ConvertStats converts the final stream object to Stats.
// It returns nil when the final stream object omits every stat.
func ConvertStats(final map[string]any) *Stats {
	if final == nil {
		return nil
	}
	s := &Stats{
		TotalDurationMs:       msField(final, "total_duration"),
		LoadDurationMs:        msField(final, "load_duration"),
		PromptEvalCount:       countField(final, "prompt_eval_count"),
		PromptEvalCachedCount: countField(final, "prompt_eval_cached_count"),
		PromptEvalDurationMs:  msField(final, "prompt_eval_duration"),
		EvalCount:             countField(final, "eval_count"),
		EvalDurationMs:        msField(final, "eval_duration"),
		TokensPerSecond:       tpsField(final),
	}
	if *s == (Stats{}) {
		return nil
	}
	return s
}

func number(final map[string]any, key string) (json.Number, bool) {
	n, ok := final[key].(json.Number)
	if !ok {
		return "", false
	}
	return n, true
}

func int64Field(final map[string]any, key string) (int64, bool) {
	n, ok := number(final, key)
	if !ok {
		return 0, false
	}
	if i, err := n.Int64(); err == nil {
		return i, true
	}
	f, err := n.Float64()
	if err != nil {
		return 0, false
	}
	return int64(f), true
}

// msField converts one nanosecond duration to milliseconds rounded up.
func msField(final map[string]any, key string) *int64 {
	i, ok := int64Field(final, key)
	if !ok {
		return nil
	}
	ms := (i + 999999) / 1000000
	return &ms
}

func countField(final map[string]any, key string) *int {
	i, ok := int64Field(final, key)
	if !ok {
		return nil
	}
	v := int(i)
	return &v
}

// tpsField computes eval_count / eval_duration * 1e9 from raw nanoseconds.
func tpsField(final map[string]any) *float64 {
	ec, okc := int64Field(final, "eval_count")
	ed, okd := int64Field(final, "eval_duration")
	if !okc || !okd || ed <= 0 {
		return nil
	}
	tps := float64(ec) / float64(ed) * 1e9
	return &tps
}

// Convert converts the final stream object of an ollama run to Stats.
func (c *Client) Convert(final map[string]any) *Stats {
	return ConvertStats(final)
}

var _ Generator = (*Client)(nil)
