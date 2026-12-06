package serve

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/netstar-labs/grove"
)

// sendHdr sends body (JSON-encoded) with extra headers and no Content-Type, as
// curl -d does.
func sendHdr(t *testing.T, h http.Handler, method, path, host string, hdr map[string]string, body any) *httptest.ResponseRecorder {
	t.Helper()
	var buf bytes.Buffer
	if body != nil {
		_ = json.NewEncoder(&buf).Encode(body)
	}
	r := httptest.NewRequest(method, path, &buf)
	if host != "" {
		r.Host = host
	}
	for k, v := range hdr {
		r.Header.Set(k, v)
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	return w
}

// A browser page on another site must not be able to drive the server: a
// non-safe request marked cross-site, or with a foreign Origin, is refused.
// Requests with neither header (curl, the CLI) pass.
func TestCrossOriginRefused(t *testing.T) {
	X, y := trainData(100)
	req := TrainRequest{Params: grove.Params{Objective: grove.Multiclass, NumClass: 3, Rounds: 3}, Features: X, Labels: y}
	h := New(t.TempDir()).Handler()

	if w := sendHdr(t, h, "POST", "/train", "localhost:8080", map[string]string{"Sec-Fetch-Site": "cross-site"}, req); w.Code != http.StatusForbidden {
		t.Errorf("Sec-Fetch-Site cross-site: %d %s, want 403", w.Code, w.Body)
	}
	if w := sendHdr(t, h, "POST", "/train", "localhost:8080", map[string]string{"Origin": "http://evil.example"}, req); w.Code != http.StatusForbidden {
		t.Errorf("foreign Origin: %d %s, want 403", w.Code, w.Body)
	}
	if w := sendHdr(t, h, "GET", "/model", "localhost:8080", nil, nil); w.Code != http.StatusConflict {
		t.Fatalf("a refused request still trained a model: GET /model = %d, want 409 (no model)", w.Code)
	}
	if w := sendHdr(t, h, "POST", "/train", "localhost:8080", nil, req); w.Code != http.StatusOK {
		t.Errorf("no browser headers: %d %s, want 200", w.Code, w.Body)
	}
	if w := sendHdr(t, h, "POST", "/predict", "localhost:8080", map[string]string{"Origin": "http://localhost:8080", "Sec-Fetch-Site": "same-origin"}, PredictRequest{Features: [][]float64{{0.5, 0.5, 0.5}}}); w.Code != http.StatusOK {
		t.Errorf("same-origin: %d %s, want 200", w.Code, w.Body)
	}
	if w := sendHdr(t, h, "GET", "/model", "localhost:8080", map[string]string{"Origin": "http://evil.example", "Sec-Fetch-Site": "cross-site"}, nil); w.Code != http.StatusOK {
		t.Errorf("GET /model with a foreign Origin: %d, want 200 (a safe method)", w.Code)
	}
}
