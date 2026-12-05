package main

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
	"time"
)

// ---- trading: time-ordered, multiclass and binary, CSV ----------------------
//
// Eight synthetic instruments (SYN-A to SYN-H, not real tickers) trade every
// weekday from 2021 to 2025. Each day's return is a market factor shared by all
// eight plus the instrument's own noise, a steady drift, and one weak planted
// signal:
//
//	mean reversion at the edges: the day after RSI(14) < 35 within 3% of the
//	60-day low, expect +tradeEdge; after RSI(14) > 65 within 3% of the 60-day
//	high, expect -tradeEdge.
//
// The market is calm from 2021 to 2024 and half again as volatile in 2025.
// Labels look ten trading days ahead: signal is buy when the close ten days
// later is more than 3% higher, sell when more than 3% lower, hold otherwise;
// buy is yes when signal is buy. A row's source names it: SYN-C/2025-08-14.

const (
	tradeEdge    = 0.012 // the planted daily drift after a signal day
	tradeHorizon = 10    // trading days the label looks ahead
	tradeBand    = 0.03  // the move that makes buy or sell
	tradeWarmup  = 60    // days of history before the first row
	tradeStorm   = 1.5   // how many times more volatile 2025 is
)

// tradeScale is the volatility multiplier on day d.
func tradeScale(d time.Time) float64 {
	if d.Year() == 2025 {
		return tradeStorm
	}
	return 1
}

// tradeSignal is the planted rule, from the features of one day.
func tradeSignal(rsi, supportGap, resistanceGap float64) float64 {
	switch {
	case rsi < 35 && supportGap < 3:
		return 1
	case rsi > 65 && resistanceGap < 3:
		return -1
	}
	return 0
}

type tradeRow struct {
	date                         time.Time
	inst                         string
	ret5, ret20, rsi, vol, sup   float64
	res, volRatio, close, fwdRet float64
	labelled                     bool
}

func (r tradeRow) signal() string {
	switch {
	case r.fwdRet > tradeBand:
		return "buy"
	case r.fwdRet < -tradeBand:
		return "sell"
	}
	return "hold"
}

func (r tradeRow) csv() string {
	buy := "no"
	if r.signal() == "buy" {
		buy = "yes"
	}
	return fmt.Sprintf("%s/%s,%.2f,%.2f,%.1f,%.2f,%.2f,%.2f,%.2f,%.2f,%s,%s\n",
		r.inst, r.date.Format("2006-01-02"), r.ret5, r.ret20, r.rsi, r.vol, r.sup, r.res, r.volRatio, r.close, r.signal(), buy)
}

const tradeHeader = "source,ret_5d,ret_20d,rsi_14,volatility_20d,support_gap_pct,resistance_gap_pct,volume_ratio,close,signal,buy\n"

// weekdays returns every Monday to Friday from the first to the last date.
func weekdays(from, to time.Time) []time.Time {
	var d []time.Time
	for t := from; !t.After(to); t = t.AddDate(0, 0, 1) {
		if wd := t.Weekday(); wd != time.Saturday && wd != time.Sunday {
			d = append(d, t)
		}
	}
	return d
}

// tradeSeries simulates every instrument and returns its rows in date order.
func tradeSeries(r *rand.Rand) [][]tradeRow {
	start := time.Date(2021, 1, 4, 0, 0, 0, 0, time.UTC)
	days := weekdays(start.AddDate(0, 0, -tradeWarmup*7/5-7), time.Date(2025, 12, 31, 0, 0, 0, 0, time.UTC))
	n := len(days)
	market := make([]float64, n)
	for t := range market {
		market[t] = r.NormFloat64() * 0.007 * tradeScale(days[t])
	}
	var all [][]tradeRow
	for k := 0; k < 8; k++ {
		inst := fmt.Sprintf("SYN-%c", 'A'+k)
		drift := (0.04 + 0.04*float64(k)) / 252 // 4% to 32% a year
		closes, vols := make([]float64, n), make([]float64, n)
		closes[0], vols[0] = 100, 1e6
		sig := 0.0
		for t := 1; t < n; t++ {
			ret := drift + market[t] + r.NormFloat64()*0.008*tradeScale(days[t]) + tradeEdge*sig
			closes[t] = closes[t-1] * math.Exp(ret)
			vols[t] = math.Round(1e6 * math.Exp(r.NormFloat64()*0.3) * (1 + 25*math.Abs(ret)))
			if t >= tradeWarmup {
				rsi, sup, res := rsi14(closes, t), gap(closes, t, false), gap(closes, t, true)
				sig = tradeSignal(rsi, sup, res)
			}
		}
		var rows []tradeRow
		for t := tradeWarmup; t < n; t++ {
			if days[t].Before(start) {
				continue
			}
			row := tradeRow{
				date: days[t], inst: inst,
				ret5:  (closes[t]/closes[t-5] - 1) * 100,
				ret20: (closes[t]/closes[t-20] - 1) * 100,
				rsi:   rsi14(closes, t), vol: stdev20(closes, t),
				sup: gap(closes, t, false), res: gap(closes, t, true),
				volRatio: vols[t] / mean(vols[t-19:t+1]), close: closes[t],
			}
			if t+tradeHorizon < n {
				row.fwdRet, row.labelled = closes[t+tradeHorizon]/closes[t]-1, true
			}
			rows = append(rows, row)
		}
		all = append(all, rows)
	}
	return all
}

// rsi14 is the 14-day relative strength index from simple averages of the
// day-to-day gains and losses.
func rsi14(c []float64, t int) float64 {
	var up, down float64
	for i := t - 13; i <= t; i++ {
		if d := c[i] - c[i-1]; d > 0 {
			up += d
		} else {
			down -= d
		}
	}
	if down == 0 {
		return 100
	}
	return 100 - 100/(1+up/down)
}

// stdev20 is the standard deviation of the last 20 daily log returns, in %.
func stdev20(c []float64, t int) float64 {
	rs := make([]float64, 20)
	for i := range rs {
		rs[i] = math.Log(c[t-i] / c[t-i-1])
	}
	m := mean(rs)
	s := 0.0
	for _, x := range rs {
		s += (x - m) * (x - m)
	}
	return math.Sqrt(s/19) * 100
}

// gap is how far the close is above the 60-day low (resistance false) or
// below the 60-day high (resistance true), in % of the level.
func gap(c []float64, t int, resistance bool) float64 {
	lo, hi := c[t], c[t]
	for i := t - 59; i <= t; i++ {
		lo, hi = min(lo, c[i]), max(hi, c[i])
	}
	if resistance {
		return (hi/c[t] - 1) * 100
	}
	return (c[t]/lo - 1) * 100
}

func mean(x []float64) float64 {
	s := 0.0
	for _, v := range x {
		s += v
	}
	return s / float64(len(x))
}

func trading(files map[string]string) {
	r := rand.New(rand.NewSource(2025))
	series := tradeSeries(r)
	// Splits by date. A row whose ten-day label window reaches into the next
	// split is dropped (purged), or its label would carry that split's prices.
	cut := []struct {
		name     string
		from, to time.Time
	}{
		{"train", time.Date(2021, 1, 1, 0, 0, 0, 0, time.UTC), time.Date(2024, 1, 1, 0, 0, 0, 0, time.UTC)},
		{"calib", time.Date(2024, 1, 1, 0, 0, 0, 0, time.UTC), time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)},
		{"recent", time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC), time.Date(2025, 7, 1, 0, 0, 0, 0, time.UTC)},
		{"test", time.Date(2025, 7, 1, 0, 0, 0, 0, time.UTC), time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)},
	}
	out := map[string]*strings.Builder{}
	var early []tradeRow // 2021 to 2024, for the shuffled split
	for _, c := range cut {
		out[c.name] = &strings.Builder{}
		out[c.name].WriteString(tradeHeader)
	}
	for _, rows := range series {
		for i, row := range rows {
			for _, c := range cut {
				if row.date.Before(c.from) || !row.date.Before(c.to) {
					continue
				}
				if !row.labelled || i+tradeHorizon >= len(rows) || !rows[i+tradeHorizon].date.Before(c.to) {
					break // purged: the label looks past the end of the split
				}
				out[c.name].WriteString(row.csv())
				if c.name == "train" || c.name == "calib" {
					early = append(early, row)
				}
			}
		}
	}
	for name, b := range out {
		files["trading/"+name+".csv"] = b.String()
	}
	// The wrong way, for comparison: the same 2021-2024 rows shuffled and split
	// three to one, as if each day were independent of the next.
	r.Shuffle(len(early), func(i, j int) { early[i], early[j] = early[j], early[i] })
	for name, part := range map[string][]tradeRow{"shuffled-train": early[:len(early)*3/4], "shuffled-test": early[len(early)*3/4:]} {
		var b strings.Builder
		b.WriteString(tradeHeader)
		for _, row := range part {
			b.WriteString(row.csv())
		}
		files["trading/"+name+".csv"] = b.String()
	}
}
