package main

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"strings"
)

// ---- fraud: rare positives, a leaked column, grouped rows, CSV --------------
//
// Synthetic payment cards (C0001 onwards; no real issuer, card number or
// person) make purchases over 90 days. A few cards are compromised: some time
// after their first month, a burst of two to six fraudulent purchases arrives
// within hours. Fraud differs from the card's usual purchases in degree, not
// kind:
//
//	amount_ratio   usually larger than the card's typical purchase, sometimes
//	               a tiny test charge first
//	distance_km    more often far from home, foreign more often
//	hour           any time of day, where honest purchases are mostly by day
//	new_merchant   more often a merchant the card has not used
//	merchant_risk  higher on average
//	txns_24h       high inside a burst, since the purchases come together
//
// One fraudster makes a whole burst from one place at one kind of merchant, so
// a burst's purchases share their distance, foreign flag and merchant_risk and
// have nearly the same amount. Honest cardholders also shop several times in a
// few hours, and some travel: their purchases far from home look like fraud.
// card_age_days and credit_limit describe the card, not the purchase, so they
// nearly identify a card. chargeback_filed is known only weeks after a
// purchase: it is a leak, set for 92% of fraud and 0.4% of honest purchases.

const (
	fraudCards       = 2400
	fraudCompromised = 0.06 // share of cards with a fraud burst
	fraudDays        = 90
)

type fraudTxn struct {
	minute                        int // since the start of the 90 days
	amount, ratio, distance, risk float64
	foreign, newMerchant, txns24  int
	cardAge, limit, chargeback    int
	fraud                         bool
}

const fraudHeader = "source,amount,amount_ratio,hour,distance_km,foreign,new_merchant,merchant_risk,txns_24h,card_age_days,credit_limit,chargeback_filed,fraud\n"

func (t fraudTxn) csv(source string) string {
	label := "no"
	if t.fraud {
		label = "yes"
	}
	return fmt.Sprintf("%s,%.2f,%.2f,%d,%.0f,%d,%d,%.2f,%d,%d,%d,%d,%s\n", source, t.amount, t.ratio, t.minute/60%24,
		t.distance, t.foreign, t.newMerchant, t.risk, t.txns24, t.cardAge, t.limit, t.chargeback, label)
}

// fraudCard simulates one card's purchases in time order.
func fraudCard(r *rand.Rand) []fraudTxn {
	age := int(30 * math.Exp(r.Float64()*math.Log(4000.0/30))) // 30 days to ~11 years at the start
	limit := 500 * (2 + r.Intn(39))                            // 1,000 to 20,000
	typical := math.Exp(3.5 + 0.6*r.NormFloat64())             // about 33, varies by card
	traveler := r.Float64() < 0.12
	var txns []fraudTxn
	// honest purchases: mostly daytime, close to home, at known merchants;
	// a shopping trip makes several in a few hours
	var day, hour int
	for n := 4 + r.Intn(10); n > 0; n-- {
		if len(txns) == 0 || r.Float64() > 0.3 {
			day = r.Intn(fraudDays)
			hour = []int{8, 9, 10, 11, 12, 12, 13, 14, 15, 16, 17, 18, 18, 19, 19, 20, 21, 22, 23, 7}[r.Intn(20)]
			if r.Float64() < 0.08 {
				hour = r.Intn(24)
			}
		} else if hour < 23 {
			hour++
		}
		t := fraudTxn{minute: day*1440 + hour*60 + r.Intn(60)}
		t.ratio = math.Exp(0.5 * r.NormFloat64())
		t.distance = math.Exp(1.5 + r.NormFloat64())
		if traveler && r.Float64() < 0.3 {
			t.distance = 200 + r.Float64()*8000
			if r.Float64() < 0.5 {
				t.foreign = 1
			}
		} else if r.Float64() < 0.01 {
			t.foreign = 1
		}
		if r.Float64() < 0.2 {
			t.newMerchant = 1
		}
		t.risk = 0.05 + 0.6*r.Float64()*r.Float64()
		if r.Float64() < 0.004 {
			t.chargeback = 1 // a disputed honest purchase
		}
		txns = append(txns, t)
	}
	// a fraud burst: two to six purchases a few minutes to an hour and a half
	// apart, by one fraudster in one place, so they resemble each other
	if r.Float64() < fraudCompromised {
		at := (30+r.Intn(fraudDays-31))*1440 + r.Intn(1440)
		distance := math.Exp(2.5 + r.NormFloat64())
		if r.Float64() < 0.4 {
			distance = 200 + r.Float64()*9000
		}
		foreign := 0
		if distance > 200 && r.Float64() < 0.6 {
			foreign = 1
		}
		risk := 0.1 + 0.6*r.Float64()
		scale := 0.6 + 0.8*r.NormFloat64() // how much this fraudster spends
		for i, n := 0, 2+r.Intn(5); i < n; i++ {
			t := fraudTxn{minute: at, fraud: true, foreign: foreign}
			at += 10 + r.Intn(80)
			t.ratio = math.Exp(scale + 0.05*r.NormFloat64())
			if i == 0 && r.Float64() < 0.3 {
				t.ratio = (1 + 4*r.Float64()) / typical // a test charge of 1 to 5
			}
			t.distance = distance
			if r.Float64() < 0.55 {
				t.newMerchant = 1
			}
			t.risk = risk
			if r.Float64() < 0.92 {
				t.chargeback = 1
			}
			txns = append(txns, t)
		}
	}
	slices.SortStableFunc(txns, func(a, b fraudTxn) int { return a.minute - b.minute })
	// amount_ratio divides by the card's typical purchase, taken as known; a real
	// system would estimate it from the card's history.
	for i := range txns {
		t := &txns[i]
		t.amount = math.Max(0.5, math.Round(typical*t.ratio*100)/100)
		t.ratio = t.amount / typical
		t.cardAge, t.limit = age+t.minute/1440, limit
		for j := i - 1; j >= 0 && txns[j].minute > t.minute-1440; j-- {
			t.txns24++
		}
	}
	return txns
}

func fraud(files map[string]string) {
	r := rand.New(rand.NewSource(1207))
	var b [3]strings.Builder
	for i := range b {
		b[i].WriteString(fraudHeader)
	}
	// split by card: half the cards train, a quarter calibrate, a quarter test
	for c := 1; c <= fraudCards; c++ {
		part := 0
		if c > fraudCards/2 {
			part = 1
		}
		if c > fraudCards*3/4 {
			part = 2
		}
		for i, t := range fraudCard(r) {
			b[part].WriteString(t.csv(fmt.Sprintf("C%04d/%02d", c, i+1)))
		}
	}
	for i, name := range []string{"train", "calib", "test"} {
		files["fraud/"+name+".csv"] = b[i].String()
	}
	// hand-made purchases for why: what each looks like is in the README
	review := fraudHeader +
		"everyday,24.80,0.95,13,3,0,0,0.12,1,1900,8000,0,no\n" +
		"traveler,61.50,1.10,15,6200,1,1,0.22,1,2400,12000,0,no\n" +
		"burst,160.00,4.80,3,3100,1,1,0.62,4,640,5000,0,yes\n" +
		"tester,2.00,0.06,2,900,0,1,0.58,0,640,5000,0,yes\n"
	files["fraud/review.csv"] = review
}
