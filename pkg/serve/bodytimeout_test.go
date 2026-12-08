package serve

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/netstar-labs/grove"
)

// A client that sends its headers and then stalls in the body gets a 408 once
// bodyReadTimeout passes, and the connection is closed: it cannot hold the
// connection open by trickling the body.
func TestBodyReadTimeout(t *testing.T) {
	old := bodyReadTimeout
	bodyReadTimeout = 300 * time.Millisecond
	defer func() { bodyReadTimeout = old }()
	srv := httptest.NewServer(New(t.TempDir()).Handler())
	defer srv.Close()

	c, err := net.Dial("tcp", srv.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	fmt.Fprintf(c, "POST /predict HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\nContent-Length: 100000\r\n\r\n{", srv.Listener.Addr())
	_ = c.SetReadDeadline(time.Now().Add(5 * time.Second))
	resp, err := http.ReadResponse(bufio.NewReader(c), nil)
	if err != nil {
		t.Fatalf("no reply to a stalled body within 5 s: %v", err)
	}
	if resp.StatusCode != http.StatusRequestTimeout {
		t.Errorf("a stalled body: %d, want 408", resp.StatusCode)
	}
}

// The deadline covers only the body: a request whose body arrives in time is
// answered in full however long the work takes, and the connection then serves
// the next request.
func TestBodyReadTimeoutSparesTheWork(t *testing.T) {
	old := bodyReadTimeout
	bodyReadTimeout = 50 * time.Millisecond
	defer func() { bodyReadTimeout = old }()
	srv := httptest.NewServer(New(t.TempDir()).Handler())
	defer srv.Close()

	X, y := trainData(3000)
	for i := range y {
		y[i] = min(y[i], 1)
	}
	body, _ := json.Marshal(TrainRequest{Params: grove.Params{Rounds: 3000, MaxDepth: 6}, Features: X, Labels: y})
	c, err := net.Dial("tcp", srv.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	rd := bufio.NewReader(c)
	send := func(path string, b []byte) *http.Response {
		t.Helper()
		fmt.Fprintf(c, "POST %s HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n", path, srv.Listener.Addr(), len(b))
		_, _ = c.Write(b)
		_ = c.SetReadDeadline(time.Now().Add(60 * time.Second))
		resp, err := http.ReadResponse(rd, nil)
		if err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		var buf bytes.Buffer
		_, _ = buf.ReadFrom(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("%s: %d %s", path, resp.StatusCode, strings.TrimSpace(buf.String()))
		}
		return resp
	}
	t0 := time.Now()
	send("/train", body)
	if el := time.Since(t0); el < 3*bodyReadTimeout {
		t.Fatalf("the fit took only %v; the test needs it well past the body deadline", el)
	}
	row, _ := json.Marshal(PredictRequest{Features: X[:1]})
	send("/predict", row) // the same connection, still open
}

// A refused body is not drained: a client that sends a bad first byte and then
// stalls gets its 400 at once, not after sending the rest.
func TestRefusedBodyIsNotDrained(t *testing.T) {
	srv := httptest.NewServer(New(t.TempDir()).Handler())
	defer srv.Close()
	c, err := net.Dial("tcp", srv.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	fmt.Fprintf(c, "POST /predict HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\nContent-Length: 100000\r\n\r\nx", srv.Listener.Addr())
	_ = c.SetReadDeadline(time.Now().Add(3 * time.Second))
	resp, err := http.ReadResponse(bufio.NewReader(c), nil)
	if err != nil {
		t.Fatalf("no reply to a bad body within 3 s: %v", err)
	}
	if resp.StatusCode != http.StatusBadRequest || !resp.Close {
		t.Errorf("a bad body: %d, close %v; want 400 and Connection: close", resp.StatusCode, resp.Close)
	}
}

// expectReplyThenClose reads the server's reply on c and then requires the
// server to close the connection within d: a read to EOF, not a timeout.
func expectReplyThenClose(t *testing.T, c net.Conn, d time.Duration) *http.Response {
	t.Helper()
	_ = c.SetReadDeadline(time.Now().Add(d))
	rd := bufio.NewReader(c)
	resp, err := http.ReadResponse(rd, nil)
	if err != nil {
		t.Fatalf("no reply within %v: %v", d, err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	if _, err := rd.ReadByte(); err != io.EOF {
		t.Fatalf("the server did not close the connection within %v after a %d (read: %v)", d, resp.StatusCode, err)
	}
	return resp
}

// A refused body is not only answered but released: the server closes the
// connection at once, even though the client has sent a fraction of the body
// it declared (or no end to a chunked one) and has stopped. net/http would
// otherwise read the rest of a small body with no deadline and hold the
// socket until the client closed it.
func TestRefusedBodyClosesTheConnection(t *testing.T) {
	srv := httptest.NewServer(New(t.TempDir()).Handler())
	defer srv.Close()
	for _, c := range []struct{ name, head, body string }{
		{"bad first byte, Content-Length", "Content-Length: 100000\r\n", "x"},
		{"bad chunked body", "Transfer-Encoding: chunked\r\n", "10\r\nxxxxxxxxxxxxxxxx\r\n"},
	} {
		t.Run(c.name, func(t *testing.T) {
			conn, err := net.Dial("tcp", srv.Listener.Addr().String())
			if err != nil {
				t.Fatal(err)
			}
			defer conn.Close()
			fmt.Fprintf(conn, "POST /predict HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\n%s\r\n%s", srv.Listener.Addr(), c.head, c.body)
			if resp := expectReplyThenClose(t, conn, 2*time.Second); resp.StatusCode != http.StatusBadRequest {
				t.Errorf("%d, want 400", resp.StatusCode)
			}
		})
	}
}

// A body that is too slow (408) is released too.
func TestStalledBodyClosesTheConnection(t *testing.T) {
	old := bodyReadTimeout
	bodyReadTimeout = 200 * time.Millisecond
	defer func() { bodyReadTimeout = old }()
	srv := httptest.NewServer(New(t.TempDir()).Handler())
	defer srv.Close()
	conn, err := net.Dial("tcp", srv.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	fmt.Fprintf(conn, "POST /predict HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\nContent-Length: 100000\r\n\r\n{", srv.Listener.Addr())
	if resp := expectReplyThenClose(t, conn, 3*time.Second); resp.StatusCode != http.StatusRequestTimeout {
		t.Errorf("%d, want 408", resp.StatusCode)
	}
}

// waitInFlight waits until the weight of the requests being handled is n.
func waitInFlight(t *testing.T, n int64) {
	t.Helper()
	for end := time.Now().Add(3 * time.Second); inFlight.Load() != n; time.Sleep(5 * time.Millisecond) {
		if time.Now().After(end) {
			t.Fatalf("in-flight weight is %d, want %d", inFlight.Load(), n)
		}
	}
}

// Requests are admitted by the bytes their bodies declare: while one holds
// most of the budget, one that would pass it is a 503 with Retry-After (and
// its connection closes), a small one still fits, and once the first is gone
// the same large request is served.
func TestInFlightBodyBudget(t *testing.T) {
	oldMax, oldIn, oldFree := maxBody, maxInFlight, admitFree
	maxBody, maxInFlight, admitFree = 900, 1000, 150
	defer func() { maxBody, maxInFlight, admitFree = oldMax, oldIn, oldFree }()
	srv := httptest.NewServer(New(t.TempDir()).Handler())
	defer srv.Close()
	addr := srv.Listener.Addr().String()
	open := func(head string, body string) net.Conn {
		t.Helper()
		c, err := net.Dial("tcp", addr)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { c.Close() })
		fmt.Fprintf(c, "POST /predict HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\n%s\r\n%s", addr, head, body)
		return c
	}
	pad := func(n int) string { // a valid /predict body of n bytes
		const a, b = `{"features":`, `[[1,2]]}`
		return a + strings.Repeat(" ", n-len(a)-len(b)) + b
	}

	first := open("Content-Length: 800\r\n", "{") // holds 800 of 1000 while its body is unfinished
	waitInFlight(t, 800)

	for _, head := range []string{"Content-Length: 800\r\n", "Transfer-Encoding: chunked\r\n"} { // 800, and maxBody (900), would pass 1000
		resp := expectReplyThenClose(t, open(head, "1\r\n{\r\n"), 2*time.Second)
		if resp.StatusCode != http.StatusServiceUnavailable || resp.Header.Get("Retry-After") != "1" {
			t.Errorf("%q over the budget: %d, Retry-After %q; want 503 and 1", head, resp.StatusCode, resp.Header.Get("Retry-After"))
		}
	}
	second := open("Content-Length: 200\r\n", "{") // the budget is now full: 800 + 200
	waitInFlight(t, 1000)
	small := pad(100) // at most admitFree: admitted even with the budget full, so slow senders cannot lock out small requests
	c100 := open(fmt.Sprintf("Content-Length: %d\r\n", len(small)), small)
	_ = c100.SetReadDeadline(time.Now().Add(2 * time.Second))
	if resp, err := http.ReadResponse(bufio.NewReader(c100), nil); err != nil || resp.StatusCode != http.StatusConflict {
		t.Errorf("a small body with the budget full: %v %v, want 409 (no model: past the decoder)", resp, err)
	}
	waitInFlight(t, 1000)

	second.Close()
	first.Close()
	waitInFlight(t, 0)
	big := pad(800)
	c := open(fmt.Sprintf("Content-Length: %d\r\n", len(big)), big)
	_ = c.SetReadDeadline(time.Now().Add(2 * time.Second))
	if resp, err := http.ReadResponse(bufio.NewReader(c), nil); err != nil || resp.StatusCode != http.StatusConflict {
		t.Errorf("the large body after the first was released: %v %v, want 409", resp, err)
	}
	waitInFlight(t, 0)
}
