package internal

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func intPtr(v int) *int       { return &v }
func int64Ptr(v int64) *int64 { return &v }

func TestReadPromptRoundTrip(t *testing.T) {
	want := "line one\nline two\nunicode: héllo wörld\ntab\tinside\n"
	got, err := ReadPrompt(strings.NewReader(want))
	if err != nil {
		t.Fatalf("ReadPrompt returned error %v", err)
	}
	if string(got) != want {
		t.Errorf("prompt = %q, want %q", string(got), want)
	}
}

func TestWriteResultsRoundTrip(t *testing.T) {
	results := []Result{
		{
			Model:        "glm-5.3-flash",
			Output:       "**2**\n\n1 + 1 = 2",
			Intermediate: "The answer is 2.",
			Error:        "",
			Stats: &Stats{
				TotalDurationMs: int64Ptr(726),
				EvalCount:       intPtr(84),
			},
		},
		{
			Model:  "missing",
			Output: "",
			Error:  "model not found",
		},
	}
	var buf bytes.Buffer
	if err := WriteResults(&buf, results); err != nil {
		t.Fatalf("WriteResults returned error %v", err)
	}
	var back []Result
	if err := json.Unmarshal(buf.Bytes(), &back); err != nil {
		t.Fatalf("round trip decode failed: %v", err)
	}
	if len(back) != 2 {
		t.Fatalf("round trip length = %d, want 2", len(back))
	}
	b0 := back[0]
	if b0.Model != results[0].Model {
		t.Errorf("model = %q, want %q", b0.Model, results[0].Model)
	}
	if b0.Output != results[0].Output {
		t.Errorf("output = %q, want %q", b0.Output, results[0].Output)
	}
	if b0.Intermediate != results[0].Intermediate {
		t.Errorf("intermediate = %q, want %q", b0.Intermediate, results[0].Intermediate)
	}
	if b0.Error != results[0].Error {
		t.Errorf("error = %q, want %q", b0.Error, results[0].Error)
	}
	if b0.Stats == nil {
		t.Fatal("stats lost in round trip")
	}
	if b0.Stats.TotalDurationMs == nil || *b0.Stats.TotalDurationMs != 726 {
		t.Errorf("total_duration_ms = %v, want 726", b0.Stats.TotalDurationMs)
	}
	if b0.Stats.EvalCount == nil || *b0.Stats.EvalCount != 84 {
		t.Errorf("eval_count = %v, want 84", b0.Stats.EvalCount)
	}
	if back[1].Stats != nil {
		t.Error("stats present for error result, want omitted")
	}
	if n := strings.Count(buf.String(), "\"stats\""); n != 1 {
		t.Errorf("stats key count = %d, want 1", n)
	}
}

// writeStream writes one newline delimited JSON line per entry.
func writeStream(w http.ResponseWriter, lines ...string) {
	for _, line := range lines {
		fmt.Fprintf(w, "%s\n", line)
	}
}

// runOllama benchmarks model names against one ollama client.
func runOllama(client *Client, models []string, prompt string, concurrency int, timeout time.Duration) []Result {
	targets := make([]Target, len(models))
	for i, m := range models {
		targets[i] = ParseTarget(m)
	}
	return Run(targets, prompt, concurrency, timeout, map[string]Generator{"ollama": client})
}

func TestRunSplitsIntermediateAndOutputAndPreservesOrder(t *testing.T) {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/generate", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model  string `json:"model"`
			Prompt string `json:"prompt"`
			Stream bool   `json:"stream"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		switch req.Model {
		case "ornith":
			writeStream(w,
				`{"model":"ornith","response":"The user is asking a simple arithmetic question: 1+1.","done":false}`,
				`{"model":"ornith","response":"\n","done":false}`,
				`{"model":"ornith","response":"</think>","done":false}`,
				`{"model":"ornith","response":"\n\n1 + 1 = 2","done":false}`,
				`{"model":"ornith","response":"","done":true,"total_duration":15160241568,"load_duration":14368734531,"prompt_eval_count":13,"prompt_eval_duration":155426000,"eval_count":50,"eval_duration":627322000}`,
			)
		case "glm":
			time.Sleep(80 * time.Millisecond)
			writeStream(w,
				`{"model":"glm","response":"","thinking":"The user just typed \"1+1\". This is a simple arithmetic question.","done":false}`,
				`{"model":"glm","response":"**2**","done":false}`,
				`{"model":"glm","response":"\n\n1 + 1 = 2","done":false}`,
				`{"model":"glm","response":"","done":true,"total_duration":725818837,"prompt_eval_count":15,"prompt_eval_cached_count":0,"eval_count":84}`,
			)
		default:
			http.Error(w, `{"error":"model not found"}`, http.StatusNotFound)
		}
	})
	ts := httptest.NewServer(mux)
	defer ts.Close()
	client := NewOllamaClient(ts.URL)
	results := runOllama(client, []string{"ornith", "glm"}, "1+1", 2, 10*time.Second)
	if len(results) != 2 {
		t.Fatalf("result count = %d, want 2", len(results))
	}
	r0 := results[0]
	if r0.Model != "ornith" {
		t.Errorf("results[0].Model = %q, want %q", r0.Model, "ornith")
	}
	if r0.Error != "" {
		t.Errorf("results[0].Error = %q, want empty", r0.Error)
	}
	wantIntermediate := "The user is asking a simple arithmetic question: 1+1.\n"
	if r0.Intermediate != wantIntermediate {
		t.Errorf("results[0].Intermediate = %q, want %q", r0.Intermediate, wantIntermediate)
	}
	if r0.Output != "\n\n1 + 1 = 2" {
		t.Errorf("results[0].Output = %q, want %q", r0.Output, "\n\n1 + 1 = 2")
	}
	if r0.Stats == nil || r0.Stats.TotalDurationMs == nil || *r0.Stats.TotalDurationMs != 15161 {
		t.Errorf("results[0].Stats mangled: %+v", r0.Stats)
	}
	r1 := results[1]
	if r1.Model != "glm" {
		t.Errorf("results[1].Model = %q, want %q", r1.Model, "glm")
	}
	if r1.Error != "" {
		t.Errorf("results[1].Error = %q, want empty", r1.Error)
	}
	if r1.Intermediate != "The user just typed \"1+1\". This is a simple arithmetic question." {
		t.Errorf("results[1].Intermediate = %q, want thinking tokens", r1.Intermediate)
	}
	if r1.Output != "**2**\n\n1 + 1 = 2" {
		t.Errorf("results[1].Output = %q, want %q", r1.Output, "**2**\n\n1 + 1 = 2")
	}
	if r1.Stats == nil || r1.Stats.PromptEvalCachedCount == nil || *r1.Stats.PromptEvalCachedCount != 0 {
		t.Errorf("results[1].Stats mangled: %+v", r1.Stats)
	}
}

func TestRunTimeoutMarksTimedOut(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(300 * time.Millisecond)
		fmt.Fprint(w, `{"response":"too late","done":true}`+"\n")
	}))
	defer ts.Close()
	client := NewOllamaClient(ts.URL)
	results := runOllama(client, []string{"slow"}, "1+1", 1, 50*time.Millisecond)
	if len(results) != 1 {
		t.Fatalf("result count = %d, want 1", len(results))
	}
	r := results[0]
	if r.Error == "" {
		t.Error("Error is empty, want timeout message")
	}
	if !r.TimedOut {
		t.Error("TimedOut is false, want true")
	}
	if r.Output != "" {
		t.Errorf("Output = %q, want empty", r.Output)
	}
	if r.Intermediate != "" {
		t.Errorf("Intermediate = %q, want empty", r.Intermediate)
	}
	if r.Stats != nil {
		t.Error("Stats present on timeout, want nil")
	}
}

func TestRunContinuesPastError(t *testing.T) {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/generate", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model string `json:"model"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		switch req.Model {
		case "ok":
			time.Sleep(60 * time.Millisecond)
			fmt.Fprint(w, `{"response":"2","done":true,"eval_count":1,"eval_duration":500000000}`+"\n")
		default:
			w.WriteHeader(http.StatusNotFound)
			fmt.Fprint(w, `{"error":"model not found"}`+"\n")
		}
	})
	ts := httptest.NewServer(mux)
	defer ts.Close()
	client := NewOllamaClient(ts.URL)
	results := runOllama(client, []string{"ok", "missing"}, "1+1", 2, 5*time.Second)
	if len(results) != 2 {
		t.Fatalf("result count = %d, want 2", len(results))
	}
	if results[0].Model != "ok" {
		t.Errorf("results[0].Model = %q, want %q", results[0].Model, "ok")
	}
	if results[0].Error != "" {
		t.Errorf("results[0].Error = %q, want empty", results[0].Error)
	}
	if results[0].Output != "2" {
		t.Errorf("results[0].Output = %q, want %q", results[0].Output, "2")
	}
	if results[1].Model != "missing" {
		t.Errorf("results[1].Model = %q, want %q", results[1].Model, "missing")
	}
	if results[1].Error != "model not found" {
		t.Errorf("results[1].Error = %q, want %q", results[1].Error, "model not found")
	}
	if results[1].Stats != nil {
		t.Error("results[1].Stats present, want nil")
	}
}

func TestRunConcurrencyLimit(t *testing.T) {
	var active, maxActive int64
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cur := atomic.AddInt64(&active, 1)
		for {
			m := atomic.LoadInt64(&maxActive)
			if cur <= m || atomic.CompareAndSwapInt64(&maxActive, m, cur) {
				break
			}
		}
		time.Sleep(80 * time.Millisecond)
		atomic.AddInt64(&active, -1)
		fmt.Fprint(w, `{"response":"2","done":true,"eval_count":1,"eval_duration":1000000000}`+"\n")
	}))
	defer ts.Close()
	client := NewOllamaClient(ts.URL)
	models := []string{"a", "b", "c", "d", "e"}
	results := runOllama(client, models, "1+1", 2, 10*time.Second)
	if len(results) != len(models) {
		t.Fatalf("result count = %d, want %d", len(results), len(models))
	}
	for i, r := range results {
		if r.Model != models[i] {
			t.Errorf("results[%d].Model = %q, want %q", i, r.Model, models[i])
		}
		if r.Error != "" {
			t.Errorf("results[%d].Error = %q, want empty", i, r.Error)
		}
	}
	if got := atomic.LoadInt64(&maxActive); got > 2 {
		t.Errorf("max concurrent requests = %d, want <= 2", got)
	}
}
