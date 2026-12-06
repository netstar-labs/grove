package main

import (
	"net/http"
	"time"
)

// newHTTPServer returns the server both listeners use. A client gets 10 s to
// send its request headers, so a stalled connection cannot be held open. There
// is deliberately no ReadTimeout or WriteTimeout: /train and /tune can run for
// minutes, and either would cut the body read or the reply short.
func newHTTPServer(addr string, h http.Handler) *http.Server {
	return &http.Server{Addr: addr, Handler: h, ReadHeaderTimeout: 10 * time.Second}
}
