package main

import (
	"fmt"
	"maps"
	"math"
	"math/rand"
	"slices"
	"strconv"
	"strings"
)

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
