package main

import (
	"net/http"
	"testing"
)

func TestHTTPServerTimeouts(t *testing.T) {
	s := newHTTPServer("127.0.0.1:0", http.NotFoundHandler())
	if s.ReadHeaderTimeout <= 0 {
		t.Errorf("ReadHeaderTimeout = %v, want > 0: a client that never finishes its headers holds a connection forever", s.ReadHeaderTimeout)
	}
	if s.IdleTimeout <= 0 {
		t.Errorf("IdleTimeout = %v, want > 0: a kept-alive connection with no next request is held forever", s.IdleTimeout)
	}
	// /train and /tune run for minutes: no deadline on the body or the reply
	if s.ReadTimeout != 0 || s.WriteTimeout != 0 {
		t.Errorf("ReadTimeout %v, WriteTimeout %v, want both 0", s.ReadTimeout, s.WriteTimeout)
	}
}
