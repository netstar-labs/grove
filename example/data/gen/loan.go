package main

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
)

// ---- loan: recourse, what an applicant can change, CSV ----------------------
//
// Synthetic loan applicants (A0001 onwards; no real lender or person). Whether
// a loan is repaid follows a known rule, so a counterfactual's advice can be
// checked against the truth:
//
//	burden  = debt_ratio + monthly payment / monthly income, where the
//	          payment is loan_k with 8% simple yearly interest over term_months
//	z       = 1.6 - 9*(burden - 0.25) - 0.5*late_2y + 0.3*ln(1 + savings_k)
//	          + 0.04*min(employment_years, 10) - 0.9*stress
//	repaid  = yes with probability 1 / (1 + e^-z)
//
// stress is a hidden financial strain, normal with mean 0 and spread 1. It
// raises debt_ratio and late payments, and it raises utilization, which does
// not appear in z: utilization is a symptom of strain, not a cause of default.
// Lowering it, with the strain unchanged, leaves the chance of repaying where
// it was.

const loanHeader = "source,income_k,employment_years,credit_years,late_2y,debt_ratio,utilization,savings_k,loan_k,term_months,repaid\n"

type loanApp struct {
	income, debt, util, savings, loan, stress float64
	employment, credit, late, term            int
}

// loanZ is the log-odds of repaying, the rule above.
func loanZ(a loanApp) float64 {
	payment := a.loan * 1000 * (1 + 0.08*float64(a.term)/12) / float64(a.term)
	burden := a.debt + payment/(a.income*1000/12)
	return 1.6 - 9*(burden-0.25) - 0.5*float64(a.late) + 0.3*math.Log1p(a.savings) +
		0.04*math.Min(float64(a.employment), 10) - 0.9*a.stress
}

func loanApplicant(r *rand.Rand) loanApp {
	clamp := func(v, lo, hi float64) float64 { return math.Max(lo, math.Min(hi, v)) }
	a := loanApp{stress: r.NormFloat64()}
	a.income = math.Round(clamp(math.Exp(4+0.45*r.NormFloat64()), 15, 250))
	a.employment = int(math.Min(35, r.ExpFloat64()*6))
	a.credit = int(clamp(math.Round(float64(a.employment)+2+4*r.NormFloat64()), 0, 40))
	for k := r.ExpFloat64(); k < math.Exp(-1.2+0.8*a.stress) && a.late < 8; k += r.ExpFloat64() {
		a.late++ // a Poisson count whose mean grows with strain
	}
	a.debt = math.Round(clamp(0.12+0.08*a.stress+0.08*r.NormFloat64(), 0, 0.6)*100) / 100
	a.util = math.Round(clamp(0.3+0.18*a.stress+0.15*r.NormFloat64(), 0, 1)*100) / 100
	a.savings = math.Round(math.Max(0, math.Exp(math.Log(a.income*0.15)+r.NormFloat64())-1)*10) / 10
	a.loan = math.Round(clamp(math.Exp(math.Log(15)+0.6*r.NormFloat64()), 1, 60))
	a.term = 12 * (1 + r.Intn(5))
	return a
}

func (a loanApp) csv(source string, repaid bool) string {
	label := "no"
	if repaid {
		label = "yes"
	}
	return fmt.Sprintf("%s,%.0f,%d,%d,%d,%.2f,%.2f,%.1f,%.0f,%d,%s\n", source, a.income, a.employment, a.credit,
		a.late, a.debt, a.util, a.savings, a.loan, a.term, label)
}

func loan(files map[string]string) {
	r := rand.New(rand.NewSource(1301))
	split := []struct {
		name string
		n    int
	}{{"train", 3000}, {"calib", 1500}, {"test", 1500}}
	id := 0
	for _, s := range split {
		var b strings.Builder
		b.WriteString(loanHeader)
		for range s.n {
			id++
			a := loanApplicant(r)
			b.WriteString(a.csv(fmt.Sprintf("A%04d", id), r.Float64() < 1/(1+math.Exp(-loanZ(a)))))
		}
		files["loan/"+s.name+".csv"] = b.String()
	}
	// hand-made applicants awaiting a decision, so repaid is empty; what each
	// shows is in the README
	files["loan/review.csv"] = loanHeader +
		"stretched,48,6,9,0,0.22,0.35,4.0,30,24,\n" +
		"strained,60,4,6,2,0.18,0.72,1.5,12,36,\n" +
		"selfemployed,70,,12,0,0.15,0.30,6.0,35,24,\n" +
		"nearcut,45,1,1,1,0.14,0.07,1.3,25,48,\n"
}
