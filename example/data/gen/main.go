// Command gen writes the example datasets in example/data: synthetic data whose
// labels follow known rules, so what grove reports can be checked against the
// truth. The output is deterministic; rerun it after changing a rule and commit
// the files it writes.
//
//	GOWORK=off go run ./example/data/gen            # from the repository root
//	GOWORK=off go run ./example/data/gen -dir /tmp/d
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"maps"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

func main() {
	dir := flag.String("dir", filepath.Join("example", "data"), "directory to write the datasets into")
	flag.Parse()
	if err := generate(*dir); err != nil {
		fmt.Fprintln(os.Stderr, "gen:", err)
		os.Exit(1)
	}
}

// generate writes every file; the test compares its output with the committed
// files byte for byte.
func generate(dir string) error {
	files := map[string]string{}
	phishing(files)
	sensors(files)
	latency(files)
	trading(files)
	for name, body := range files {
		path := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			return err
		}
	}
	return nil
}

// ---- phishing: binary, CSV --------------------------------------------------

// phishRule is the truth the phishing labels follow, before label noise:
//
//	A (new domain on many addresses): domain_age_days < 60 and ip_count >= 6
//	B (long URL with many subdomains): num_subdomains >= 3 and url_length >= 90
//	phish = A or B
func phishRule(age, ips, subs, length int) bool {
	return (age < 60 && ips >= 6) || (subs >= 3 && length >= 90)
}

var (
	words  = []string{"shop", "mail", "news", "cloud", "files", "media", "travel", "garden", "books", "music", "photo", "craft"}
	subs   = []string{"www", "secure", "login", "account", "verify", "update", "portal", "my", "auth", "service"}
	tlds   = []string{"example", "test"}
	pathch = "abcdefghijklmnopqrstuvwxyz0123456789-_/"
)

// phishRow draws one site. The url is the raw record; url_length,
// num_subdomains and has_https are computed from it, as a real pipeline would.
func phishRow(r *rand.Rand) (url string, age, certAge, ips, length, nsub, https int, entropy float64) {
	// subdomain count: mostly 0-2, sometimes more
	nsub = []int{0, 0, 1, 1, 1, 2, 2, 3, 4, 5}[r.Intn(10)]
	if r.Float64() < 0.15 {
		nsub = 3 + r.Intn(3)
	}
	var host []string
	for i := 0; i < nsub; i++ {
		host = append(host, subs[r.Intn(len(subs))])
	}
	host = append(host, fmt.Sprintf("%s%d", words[r.Intn(len(words))], r.Intn(1000)), tlds[r.Intn(len(tlds))])
	scheme := "https://"
	https = 1
	if r.Float64() < 0.12 {
		scheme, https = "http://", 0
	}
	plen := int(math.Exp(r.Float64()*4.6)) - 1 // 0 to ~100, mostly short
	var p strings.Builder
	p.WriteByte('/')
	for i := 0; i < plen; i++ {
		p.WriteByte(pathch[r.Intn(len(pathch))])
	}
	url = scheme + strings.Join(host, ".") + p.String()
	length = len(url)
	entropy = shannon(p.String())

	// domain age: a fifth registered in the last 90 days, the rest up to ~19 years
	if r.Float64() < 0.2 {
		age = 1 + r.Intn(90)
	} else {
		age = int(90 * math.Exp(r.Float64()*math.Log(7000.0/90)))
	}
	// certificates last at most 398 days and are never older than the domain
	certAge = r.Intn(min(age, 398) + 1)
	// address records: usually 1-3; a third of sites sit behind many
	ips = 1 + r.Intn(3)
	if r.Float64() < 0.35 {
		ips = 1 + r.Intn(20)
	}
	return
}

// shannon is the entropy in bits per character of s.
func shannon(s string) float64 {
	if s == "" {
		return 0
	}
	n := map[rune]float64{}
	for _, c := range s {
		n[c]++
	}
	counts := slices.Sorted(maps.Values(n)) // a fixed order, so the sum's rounding is too
	h := 0.0
	for _, k := range counts {
		q := k / float64(len(s))
		h -= q * math.Log2(q)
	}
	return h
}

func phishing(files map[string]string) {
	r := rand.New(rand.NewSource(20261205))
	const header = "source,url,domain_age_days,cert_age_days,ip_count,url_length,num_subdomains,has_https,path_entropy,label\n"
	split := func(name string, n int) {
		var b strings.Builder
		b.WriteString(header)
		for i := 0; i < n; i++ {
			url, age, cert, ips, length, nsub, https, ent := phishRow(r)
			phish := phishRule(age, ips, nsub, length)
			if r.Float64() < 0.02 { // label noise: 2% of labels are wrong, both ways
				phish = !phish
			}
			label := "legit"
			if phish {
				label = "phish"
			}
			fmt.Fprintf(&b, "%s-%05d,%s,%d,%d,%d,%d,%d,%d,%.3f,%s\n", name, i+1, url, age, cert, ips, length, nsub, https, ent, label)
		}
		files["phishing/"+name+".csv"] = b.String()
	}
	split("train", 3000)
	split("calib", 1500)
	split("test", 1500)

	// review.csv: hand-made rows, each showing one thing (see phishing/README.md).
	// The URL-derived columns are computed from the url, as for the generated
	// rows. The label is the truth by the rule, and empty where the rule
	// cannot tell; why and counterfactual ignore it.
	review := func(source, url string, age, cert int, ips string) string {
		rest := strings.TrimPrefix(strings.TrimPrefix(url, "http://"), "https://")
		host, path, _ := strings.Cut(rest, "/")
		nsub := strings.Count(host, ".") - 1
		https := 0
		if strings.HasPrefix(url, "https://") {
			https = 1
		}
		label := ""
		if k, err := strconv.Atoi(ips); err == nil {
			label = "legit"
			if phishRule(age, k, nsub, len(url)) {
				label = "phish"
			}
		}
		return fmt.Sprintf("%s,%s,%d,%d,%s,%d,%d,%d,%.3f,%s\n", source, url, age, cert, ips, len(url), nsub, https, shannon("/"+path), label)
	}
	files["phishing/review.csv"] = header +
		review("fastflux", "https://login.files311.example/a1", 12, 5, "14") + // rule A only
		review("lookalike", "https://secure.account.verify.mail42.test/"+strings.Repeat("x7", 27)+"q", 2400, 200, "2") + // rule B only
		review("both", "https://secure.login.verify.shop7.example/"+strings.Repeat("ab", 30)+"zz", 20, 9, "12") + // A and B
		review("nearmiss", "https://my.books5.example/p", 80, 40, "4") + // two changes away from A
		review("oldsite", "https://www.garden88.example/plants/roses", 3650, 120, "2") + // ordinary
		review("ancient", "https://www.news1.test/archive", 12000, 300, "2") + // age beyond the training range
		review("noips", "https://www.photo9.example/gallery", 25, 10, "") + // ip_count missing
		review("borderline", "https://portal.craft19.test/x", 58, 20, "6") // at rule A's corner
}

// ---- sensors: multiclass, CSV ----------------------------------------------

// sensorClass draws the label from soft rules, so rows near a boundary are
// genuinely ambiguous:
//
//	overheat     grows with temperature_c above 85 (scale 3 degrees)
//	bearing_wear grows with vibration_rms above 4.5 (scale 0.5)
//	normal       otherwise
//
// The class is drawn from the softmax of (0, (t-85)/3, (v-4.5)/0.5): near a
// boundary either label is plausible, far from it one dominates.
func sensorClass(r *rand.Rand, temp, vib float64) string {
	s := []float64{0, (temp - 85) / 3, (vib - 4.5) / 0.5}
	mx := math.Max(s[0], math.Max(s[1], s[2]))
	tot := 0.0
	for i := range s {
		s[i] = math.Exp(s[i] - mx)
		tot += s[i]
	}
	u := r.Float64() * tot
	switch {
	case u < s[0]:
		return "normal"
	case u < s[0]+s[1]:
		return "overheat"
	}
	return "bearing_wear"
}

func sensorRow(r *rand.Rand) (ambient, current, rpm, hours, temp, vib float64) {
	ambient = 15 + r.Float64()*20
	current = 20 + r.Float64()*45
	rpm = 900 + r.Float64()*2700
	hours = r.Float64() * 4000
	// temperature follows load and ambient; worn bearings add friction heat
	temp = ambient + 0.95*current + r.NormFloat64()*3
	// vibration grows with time since service, and with speed
	vib = 1 + hours/1000*0.8 + rpm/3600*0.8 + r.NormFloat64()*0.5
	if vib < 0.2 {
		vib = 0.2
	}
	temp += math.Max(0, vib-4) * 2.5
	return
}

func sensors(files map[string]string) {
	r := rand.New(rand.NewSource(7))
	const header = "source,ambient_c,current_amps,rpm,hours_since_service,temperature_c,vibration_rms,state\n"
	split := func(name string, n int) {
		var b strings.Builder
		b.WriteString(header)
		for i := 0; i < n; i++ {
			amb, cur, rpm, hrs, temp, vib := sensorRow(r)
			fmt.Fprintf(&b, "%s-%05d,%.1f,%.1f,%.0f,%.0f,%.1f,%.2f,%s\n", name, i+1, amb, cur, rpm, hrs, temp, vib, sensorClass(r, temp, vib))
		}
		files["sensors/"+name+".csv"] = b.String()
	}
	split("train", 3000)
	split("calib", 1500)
	split("test", 1500)
	files["sensors/review.csv"] = header + strings.Join([]string{
		"steady,22.0,35.0,1800,400,56.0,2.10,normal",      // far from both boundaries
		"hot,33.0,64.0,2000,500,97.0,2.50,overheat",       // temperature well past 85
		"worn,20.0,30.0,3400,3900,54.0,5.80,bearing_wear", // vibration well past 4.5
		"unclear,25.0,58.0,2400,3400,86.0,4.70,",          // near both boundaries: label unknown
		"dropout,24.0,40.0,2000,1500,63.0,,",              // vibration sensor dropped out: label unknown
		"furnace,35.0,60.0,2000,800,140.0,2.80,overheat",  // temperature beyond the training range
	}, "\n") + "\n"
}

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
