package main

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestGuardHost(t *testing.T) {
	ok := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusNoContent) })
	for _, c := range []struct {
		addr, host string
		want       int
	}{
		// a loopback bind refuses any other Host: a page that rebinds its own
		// name to 127.0.0.1 would otherwise reach the server
		{"127.0.0.1:8080", "evil.example", http.StatusForbidden},
		{"127.0.0.1:8080", "evil.example:8080", http.StatusForbidden},
		{"127.0.0.1:8080", "", http.StatusForbidden},
		{"127.0.0.1:8080", "localhost.evil.example", http.StatusForbidden},
		{"127.0.0.1:8080", "127.0.0.1.evil.example", http.StatusForbidden},
		{"127.0.0.1:8080", "10.0.0.5:8080", http.StatusForbidden},
		{"127.0.0.1:8080", "localhost:8080", http.StatusNoContent},
		{"127.0.0.1:8080", "LOCALHOST:8080", http.StatusNoContent},
		{"127.0.0.1:8080", "localhost", http.StatusNoContent},
		{"127.0.0.1:8080", "127.0.0.1:9999", http.StatusNoContent},
		{"127.0.0.1:8080", "127.0.0.1", http.StatusNoContent},
		{"127.0.0.1:8080", "[::1]:8080", http.StatusNoContent},
		{"127.0.0.1:8080", "[::1]", http.StatusNoContent},
		{"[::1]:8080", "evil.example", http.StatusForbidden},
		{"[::1]:8080", "[::1]:8080", http.StatusNoContent},
		{"localhost:8080", "evil.example", http.StatusForbidden},
		{"localhost:8080", "127.0.0.1:8080", http.StatusNoContent},
		{"127.0.0.2:8080", "127.0.0.2:8080", http.StatusNoContent}, // the literal listen host
		{"127.0.0.2:8080", "evil.example", http.StatusForbidden},
		// anything else is not loopback: no check
		{":8080", "evil.example", http.StatusNoContent},
		{"0.0.0.0:8080", "evil.example", http.StatusNoContent},
		{"[::]:8080", "evil.example", http.StatusNoContent},
		{"192.168.1.5:8080", "evil.example", http.StatusNoContent},
		{"myhost.lan:8080", "evil.example", http.StatusNoContent},
	} {
		r := httptest.NewRequest("GET", "/model", nil)
		r.Host = c.host
		w := httptest.NewRecorder()
		guardHost(c.addr, ok).ServeHTTP(w, r)
		if w.Code != c.want {
			t.Errorf("bind %q, Host %q: %d, want %d", c.addr, c.host, w.Code, c.want)
		}
	}
}
