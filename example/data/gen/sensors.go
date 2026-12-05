package main

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
)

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
