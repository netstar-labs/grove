package main

import (
	"bufio"
	"fmt"
	"io"
	"net"
	"net/http"
	"path/filepath"
	"testing"
	"time"

	"github.com/netstar-labs/grove/pkg/serve"
)

// A request whose body the route never reads (a 404, /load, /save, GET /model,
// a refused Host) is answered, and then the connection is closed once
// bodyDrainTimeout passes: a client that declares a body, sends part and
// stops cannot hold the socket. The same server runs on TCP and on a unix
// socket, as serveCmd runs it.
func TestUnreadBodyReleasesTheConnection(t *testing.T) {
	old := bodyDrainTimeout
	bodyDrainTimeout = 200 * time.Millisecond
	defer func() { bodyDrainTimeout = old }()

	h := serve.New(t.TempDir()).Handler()
	for _, network := range []string{"tcp", "unix"} {
		addr := "127.0.0.1:0"
		if network == "unix" {
			addr = filepath.Join(sockDir(t), "g.sock")
		}
		ln, err := net.Listen(network, addr)
		if err != nil {
			t.Fatal(err)
		}
		srv := newHTTPServer("", guardHost("127.0.0.1:8080", h))
		go srv.Serve(ln)
		for _, req := range []struct{ line, host string }{
			{"POST /load?name=x", "localhost:8080"},
			{"POST /save?name=x", "localhost:8080"},
			{"GET /model", "localhost:8080"},
			{"POST /nowhere", "localhost:8080"},
			{"POST /predict", "evil.example"}, // refused by the Host guard before any route
		} {
			t.Run(network+" "+req.line+" "+req.host, func(t *testing.T) {
				c, err := net.Dial(network, ln.Addr().String())
				if err != nil {
					t.Fatal(err)
				}
				defer c.Close()
				fmt.Fprintf(c, "%s HTTP/1.1\r\nHost: %s\r\nContent-Length: 100000\r\n\r\nx", req.line, req.host)
				_ = c.SetReadDeadline(time.Now().Add(3 * time.Second))
				rd := bufio.NewReader(c)
				resp, err := http.ReadResponse(rd, nil)
				if err != nil {
					t.Fatalf("no reply within 3 s: %v", err)
				}
				_, _ = io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
				if _, err := rd.ReadByte(); err != io.EOF {
					t.Fatalf("the connection was not closed within 3 s after a %d (read: %v)", resp.StatusCode, err)
				}
			})
		}
		srv.Close()
	}
}
