package main

import (
	"net/http"
	"time"
)

// bodyDrainTimeout is how long a handler has to read the request body before
// net/http gives up on the rest of it. A variable only so a test can lower it.
var bodyDrainTimeout = 10 * time.Second

// newHTTPServer returns the server both listeners use. A client gets 10 s to
// send its request headers, and a kept-alive connection is closed after 2 min
// with no next request, so neither can be held open. There is deliberately no
// ReadTimeout or WriteTimeout: /train and /tune can run for minutes, and
// either would cut the body read or the reply short.
//
// net/http reads the unread rest of a small body (up to 256 KB) before it
// replies or reuses the connection, and with no read deadline a client that
// sends part of a body and stops holds the connection open. So every request
// starts with a read deadline of bodyDrainTimeout. serve's decode sets its own,
// longer one for a body it reads.
func newHTTPServer(addr string, h http.Handler) *http.Server {
	bounded := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = http.NewResponseController(w).SetReadDeadline(time.Now().Add(bodyDrainTimeout))
		h.ServeHTTP(w, r)
	})
	return &http.Server{Addr: addr, Handler: bounded, ReadHeaderTimeout: 10 * time.Second, IdleTimeout: 2 * time.Minute}
}
