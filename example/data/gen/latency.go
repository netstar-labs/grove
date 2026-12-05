package main

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"strings"
)

// ---- latency: regression, JSON for the HTTP server --------------------------

// latencyMs is the truth before noise: a base cost, payload work that a cache
// hit mostly removes, queueing above 50 concurrent requests, a per-region
// network cost (region codes are categories, not amounts), and a busy-hours
// bump.
func latencyMs(payload, conc float64, cache, region, hour int) float64 {
	regionCost := []float64{0, 80, 35, 140}[region]
	q := math.Max(0, conc-50)
	busy := 0.0
	if hour >= 9 && hour < 18 {
		busy = 15
	}
	return 20 + 0.8*payload*(1-0.8*float64(cache)) + 0.03*q*q + regionCost + busy
}

type latencyRow struct {
	x []any // payload_kb (or nil), concurrency, cache_hit, region, hour
	y float64
}

func latencyRows(r *rand.Rand, n int, missing float64) []latencyRow {
	rows := make([]latencyRow, n)
	for i := range rows {
		payload := math.Round(math.Exp(r.Float64()*math.Log(500))*10) / 10 // 1-500 KB, mostly small
		conc := float64(1 + r.Intn(120))
		cache := 0
		if r.Float64() < 0.4 {
			cache = 1
		}
		region, hour := r.Intn(4), r.Intn(24)
		y := latencyMs(payload, conc, cache, region, hour) * math.Exp(r.NormFloat64()*0.15) // noise grows with the latency
		var p any = payload
		if r.Float64() < missing { // the client did not report its payload size
			p = nil
		}
		rows[i] = latencyRow{x: []any{p, conc, cache, region, hour}, y: math.Round(y*10) / 10}
	}
	return rows
}

// body renders one request as indented-enough JSON: one row per line, so a
// reader can see the shape and a diff stays readable.
func body(fields []string, values []any, rows []latencyRow, withLabels bool) string {
	var b strings.Builder
	b.WriteString("{\n")
	for i, f := range fields {
		v, _ := json.Marshal(values[i])
		fmt.Fprintf(&b, "  %q: %s,\n", f, v)
	}
	b.WriteString("  \"features\": [\n")
	for i, row := range rows {
		v, _ := json.Marshal(row.x)
		sep := ","
		if i == len(rows)-1 {
			sep = ""
		}
		fmt.Fprintf(&b, "    %s%s\n", v, sep)
	}
	if !withLabels {
		b.WriteString("  ]\n}\n")
		return b.String()
	}
	b.WriteString("  ],\n  \"labels\": [")
	for i, row := range rows {
		if i > 0 {
			b.WriteString(",")
		}
		if i%20 == 0 {
			b.WriteString("\n    ")
		}
		fmt.Fprintf(&b, "%g", row.y)
	}
	b.WriteString("\n  ]\n}\n")
	return b.String()
}

func latency(files map[string]string) {
	r := rand.New(rand.NewSource(42))
	names := []string{"payload_kb", "concurrency", "cache_hit", "region", "hour"}
	params := map[string]any{"Objective": "regression", "Rounds": 200, "MaxDepth": 5, "LearningRate": 0.1}
	files["latency/train.json"] = body([]string{"params", "feature_names"}, []any{params, names}, latencyRows(r, 3000, 0.05), true)
	files["latency/calib.json"] = body([]string{"alpha"}, []any{0.1}, latencyRows(r, 1000, 0.05), true)
	files["latency/test.json"] = body(nil, nil, latencyRows(r, 1000, 0.05), true)
	rows := []latencyRow{
		{x: []any{4.0, 10.0, 1, 0, 3}},    // small cached request, quiet hour, nearest region
		{x: []any{400.0, 10.0, 0, 3, 3}},  // big uncached request to the farthest region
		{x: []any{50.0, 110.0, 0, 0, 12}}, // heavy queueing at midday
		{x: []any{nil, 30.0, 0, 1, 14}},   // payload size not reported
	}
	files["latency/rows.json"] = body([]string{"set", "assess"}, []any{true, true}, rows, false)
}
