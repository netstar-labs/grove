package main

import (
	"net"
	"net/http"
	"net/netip"
	"strings"
)

// guardHost returns h behind a Host check when addr binds only loopback: a
// host of 127.0.0.0/8, ::1 or localhost. The request's Host header, port
// ignored, must then be localhost, 127.0.0.1, ::1 or the literal listen host,
// or the reply is a 403. That stops a web page from reaching the server through
// a name it has rebound to 127.0.0.1. Any other bind (":8080", "0.0.0.0", a
// named host) is left unchecked: it is meant to be reached by other names.
func guardHost(addr string, h http.Handler) http.Handler {
	listen, _, err := net.SplitHostPort(addr)
	if err != nil || !isLoopbackHost(listen) {
		return h
	}
	listen = strings.ToLower(listen)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		host := hostName(r.Host)
		switch host {
		case "localhost", "127.0.0.1", "::1", listen:
			h.ServeHTTP(w, r)
		default:
			http.Error(w, "grove: Host "+host+" is not this server's loopback address", http.StatusForbidden)
		}
	})
}

// isLoopbackHost reports whether a listen host is localhost or a loopback IP.
func isLoopbackHost(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip, err := netip.ParseAddr(host)
	return err == nil && ip.IsLoopback()
}

// hostName is a Host header's hostname, lower-cased, without port or the
// brackets around an IPv6 literal.
func hostName(hostport string) string {
	host := hostport
	if h, _, err := net.SplitHostPort(hostport); err == nil {
		host = h
	} else {
		host = strings.TrimSuffix(strings.TrimPrefix(host, "["), "]")
	}
	return strings.ToLower(host)
}
