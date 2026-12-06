#!/bin/sh
# Regenerates the example pages in this directory from the shipped example
# datasets, with the same train commands their walkthroughs use. Run it from
# anywhere; it builds the CLI into a temporary directory and writes here.
#
#   sh docs/viz/examples/generate.sh
#
# Floating-point rounding differs a little between machines (see
# example/data/README.md), so on another architecture a retrained model can grow
# a few different trees and the pages can differ in the last digits and in which
# tree is "the one that moved the score most". The structure does not change.
set -eu

# Two sweeps and four split-map panels, not the defaults (3 and 6), to keep the
# committed pages small; every chart type is still on each page.
opts="-sweeps 2 -splits 4"

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
data="$root/example/data"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

(cd "$root" && GOWORK=off go build -o "$tmp/grove" ./app/grove)
grove="$tmp/grove"

# Binary: a phishing verdict the model is sure of (a young domain, many IPs).
"$grove" train -in "$data/phishing/train.csv" -target label -ignore source,url \
    -rounds 200 -depth 4 -out "$tmp/phishing.json" >/dev/null
"$grove" viz -model "$tmp/phishing.json" -in "$data/phishing/review.csv" -row 1 \
    $opts -o "$here/phishing-row1.html"

# The same model, drawn on its own: no row, so no waterfall, sweeps or tree. The
# held-out test rows give it a Shapley chart beside the gain chart.
"$grove" viz -model "$tmp/phishing.json" -in "$data/phishing/test.csv" -splits 4 \
    -o "$here/phishing-model.html"

# Binary: a loan applicant close to the cut, so the bars pull both ways.
"$grove" train -in "$data/loan/train.csv" -target repaid \
    -rounds 100 -depth 3 -out "$tmp/loan.json" >/dev/null
"$grove" viz -model "$tmp/loan.json" -in "$data/loan/review.csv" -row 1 \
    $opts -o "$here/loan-row1.html"

# Multiclass: a worn bearing, with the sweeps coloured by predicted class.
"$grove" train -in "$data/sensors/train.csv" -target state \
    -rounds 150 -depth 4 -out "$tmp/sensors.json" >/dev/null
"$grove" viz -model "$tmp/sensors.json" -in "$data/sensors/review.csv" -row 3 \
    $opts -o "$here/sensors-row3.html"
