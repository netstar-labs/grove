# Coverage of regression intervals by latency band.
#   jq -s -f bands.jq predictions.json test.json
# predictions.json: a /predict reply with "intervals" in ms; test.json: rows
# with "labels" in ms. Prints, per band of true latency, the rows, how many
# intervals hold the true value, and the mean interval width.
def band: if . < 60 then 0 elif . < 200 then 1 else 2 end;
[.[0].intervals, .[1].labels] | transpose
| group_by(.[1] | band)
| map({
    band: ["< 60 ms", "60-200 ms", ">= 200 ms"][.[0][1] | band],
    rows: length,
    covered: (map(select(.[0][0] <= .[1] and .[1] <= .[0][1])) | length),
    mean_width: (map(.[0][1] - .[0][0]) | add / length | round)
  })
| .[]
