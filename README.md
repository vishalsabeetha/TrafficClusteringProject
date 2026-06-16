# Smart Traffic Pattern Detection — ML Mini Project (R)

Clustering (K-Means, DBSCAN) + Anomaly Detection on airport passenger/freight
traffic data (2005-06 to 2011-12, by operator: INDIAN / FOREIGN / TOTAL).

## How to run in RStudio

1. Unzip this folder and open it in RStudio (File > Open Project, or just open
   `traffic_analysis.R` and set this folder as your working directory:
   `setwd("path/to/TrafficClusteringProject")` or use
   Session > Set Working Directory > To Source File Location).
2. Open `traffic_analysis.R`.
3. Click "Source" (or run line-by-line / Ctrl+Shift+Enter to step through).
5. As it runs, all 7 plots will pop up one-by-one in RStudio's **Plots**
   pane (bottom-right panel) — use the left/right arrows there to flip
   through them after the script finishes. Each plot is also saved as a
   PNG file in the project folder.
6. The script auto-installs any missing packages on first run
   (ggplot2, dbscan, factoextra, cluster) — this needs an internet connection
   the first time only.

## Files

- `traffic_analysis.R` — the full analysis script (data cleaning, EDA,
  feature engineering, K-Means, DBSCAN, anomaly detection, plots).
- `traffic.csv` — the raw dataset.
- `sample_outputs/` — plots and results CSV from a reference run, so you can
  check your output matches, or just use these directly in your report.

## What the script does

- **Data cleaning**: fixes messy column names and stray-space operator labels
  in the raw CSV; drops the TOTAL rows (since TOTAL = INDIAN + FOREIGN and
  would distort distance-based clustering).
- **Feature engineering**: year-over-year % growth in passenger and freight
  totals per operator.
- **K-Means**: clusters each (Year, Operator) record into Low / Medium / High
  traffic-intensity groups based on passenger & freight volume, with an
  elbow plot to justify the choice of K — this is the "hotspot detection"
  part of the brief.
- **DBSCAN**: density-based clustering with a k-NN distance plot to choose
  `eps`, plus identification of any outlier/noise points.
- **Anomaly detection**: z-score based flagging of years with abnormal
  growth/decline in traffic (e.g. an unusual freight drop) — this is the
  "unusual congestion pattern" part of the brief.

## Note on the dataset

The original brief described road-traffic congestion detection (GPS/speed
data on road segments). The actual dataset provided is yearly airport
passenger/freight statistics, with no location or fine-grained time data.
This project has been reframed to apply the same ML techniques (K-Means,
DBSCAN, anomaly detection) to this dataset instead — clustering year-operator
records by traffic intensity, and flagging anomalous growth years. Worth
mentioning this reframing explicitly in your report/viva, along with the
small sample size (21 rows) as a limitation.
