###############################################################################
# SMART TRAFFIC PATTERN DETECTION (Air Traffic Volume Edition)
# ML Mini Project — Clustering (K-Means, DBSCAN) + Anomaly Detection
#
# NOTE ON DATASET:
# The provided traffic.csv is NOT road-traffic sensor data (no GPS, no speed,
# no per-road timestamps). It is yearly Indian airport passenger & freight
# traffic data, split by operator (INDIAN / FOREIGN / TOTAL), for 2005-06
# through 2011-12. The project has been reframed accordingly:
#   - "Hotspot detection"  -> K-Means / DBSCAN clustering of (Year, Operator)
#                             records into low/medium/high TRAFFIC INTENSITY
#                             clusters, i.e. which year-operator combinations
#                             represent congestion-prone "hot" traffic loads.
#   - "Unusual congestion"  -> Anomaly detection on year-over-year growth
#                              rates of passenger & freight totals, flagging
#                              years with abnormal surges/drops in traffic.
###############################################################################

# ---------------------------------------------------------------------------
# 0. SETUP — load required libraries
# ---------------------------------------------------------------------------
required_packages <- c("ggplot2", "dbscan", "factoextra", "cluster")
for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg, repos = "https://cloud.r-project.org")
  }
}
suppressPackageStartupMessages({
  library(ggplot2)
  library(dbscan)
  library(factoextra)
  library(cluster)
})

set.seed(42)  # reproducibility

# ---------------------------------------------------------------------------
# 1. DATA IMPORT & CLEANING
# ---------------------------------------------------------------------------
# Change this path if you place the file elsewhere on your machine
df <- read.csv("traffic.csv", stringsAsFactors = FALSE)

# Clean up messy column names and string fields (the raw CSV has stray spaces)
colnames(df) <- trimws(colnames(df))
colnames(df) <- gsub("\\.+", "_", colnames(df))   # PAX...FROM -> PAX_FROM etc.
colnames(df)[colnames(df) == "PAX_TO"]        <- "PAX_TO"
colnames(df)[colnames(df) == "PAX_FROM"]      <- "PAX_FROM"
df$YEAR     <- trimws(df$YEAR)
df$OPERATOR <- trimws(df$OPERATOR)

print(colnames(df))
str(df)

# Keep only INDIAN and FOREIGN rows for clustering (drop the TOTAL rows,
# which are just INDIAN + FOREIGN and would distort distance-based clustering)
df_clean <- df[df$OPERATOR %in% c("INDIAN", "FOREIGN"), ]
df_clean$id <- paste(df_clean$YEAR, df_clean$OPERATOR, sep = " - ")

cat("\nCleaned dataset:\n")
print(df_clean)

# ---------------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------------------
summary(df_clean[ , c("PAX_TO", "PAX_FROM", "PAX_TOTAL",
                       "FREIGHT_TO", "FREIGHT_FROM", "FREIGHT_TOTAL")])

p_trend <- ggplot(df_clean, aes(x = YEAR, y = PAX_TOTAL,
                                 color = OPERATOR, group = OPERATOR)) +
  geom_line(linewidth = 1) + geom_point(size = 2) +
  labs(title = "Passenger Traffic Trend by Operator",
       y = "Total Passengers", x = "Year") +
  theme_minimal()
print(p_trend)                       # show in RStudio Plots pane
ggsave("plot_01_trend_passengers.png", p_trend, width = 7, height = 4.5)

p_trend_f <- ggplot(df_clean, aes(x = YEAR, y = FREIGHT_TOTAL,
                                   color = OPERATOR, group = OPERATOR)) +
  geom_line(linewidth = 1) + geom_point(size = 2) +
  labs(title = "Freight Traffic Trend by Operator",
       y = "Total Freight", x = "Year") +
  theme_minimal()
print(p_trend_f)                     # show in RStudio Plots pane
ggsave("plot_02_trend_freight.png", p_trend_f, width = 7, height = 4.5)

# ---------------------------------------------------------------------------
# 3. FEATURE ENGINEERING — year-over-year growth rates (for anomaly detection)
# ---------------------------------------------------------------------------
df_clean <- df_clean[order(df_clean$OPERATOR, df_clean$YEAR), ]

calc_growth <- function(x) {
  c(NA, diff(x) / head(x, -1) * 100)   # % change vs previous year
}

df_clean$PAX_GROWTH      <- ave(df_clean$PAX_TOTAL,     df_clean$OPERATOR,
                                 FUN = calc_growth)
df_clean$FREIGHT_GROWTH  <- ave(df_clean$FREIGHT_TOTAL, df_clean$OPERATOR,
                                 FUN = calc_growth)

cat("\nYear-over-year growth rates:\n")
print(df_clean[, c("YEAR", "OPERATOR", "PAX_GROWTH", "FREIGHT_GROWTH")])

# ---------------------------------------------------------------------------
# 4. PREPARE FEATURES FOR CLUSTERING (scale numeric traffic-volume features)
# ---------------------------------------------------------------------------
cluster_features <- df_clean[, c("PAX_TO", "PAX_FROM",
                                  "FREIGHT_TO", "FREIGHT_FROM")]
scaled_features <- scale(cluster_features)
rownames(scaled_features) <- df_clean$id

# ---------------------------------------------------------------------------
# 5. K-MEANS CLUSTERING — find traffic intensity "hotspot" groups
# ---------------------------------------------------------------------------
# 5a. Elbow method to choose K
elbow_plot <- fviz_nbclust(scaled_features, kmeans, method = "wss") +
  labs(title = "Elbow Method for Optimal K")
print(elbow_plot)                    # show in RStudio Plots pane
ggsave("plot_03_kmeans_elbow.png", elbow_plot, width = 6, height = 4.5)

# 5b. Fit K-Means with chosen K (3 clusters: low / medium / high traffic load)
k <- 3
km_model <- kmeans(scaled_features, centers = k, nstart = 25)

df_clean$kmeans_cluster <- factor(km_model$cluster)

cat("\nK-Means cluster assignment:\n")
print(df_clean[, c("id", "kmeans_cluster")])
cat("\nK-Means cluster centers (scaled units):\n")
print(km_model$centers)

# 5c. Visualize clusters (PCA projection since we have 4 features)
p_kmeans <- fviz_cluster(km_model, data = scaled_features,
                          labelsize = 9, repel = TRUE) +
  labs(title = "K-Means Clusters of Year-Operator Traffic Records")
print(p_kmeans)                      # show in RStudio Plots pane
ggsave("plot_04_kmeans_clusters.png", p_kmeans, width = 7, height = 5.5)

# Rank clusters by average total traffic to give them meaningful labels
cluster_avg_load <- aggregate(PAX_TOTAL ~ kmeans_cluster, data = df_clean, mean)
cluster_avg_load <- cluster_avg_load[order(cluster_avg_load$PAX_TOTAL), ]
intensity_labels <- c("Low traffic", "Medium traffic", "High traffic")
cluster_avg_load$intensity <- intensity_labels[1:nrow(cluster_avg_load)]
cat("\nCluster traffic-intensity ranking:\n")
print(cluster_avg_load)

# ---------------------------------------------------------------------------
# 6. DBSCAN CLUSTERING — density-based grouping + outlier (noise) detection
# ---------------------------------------------------------------------------
# 6a. Use kNN distance plot to help pick eps
draw_knn_plot <- function() {
  kNNdistplot(scaled_features, minPts = 3)
  title("k-NN Distance Plot (for choosing DBSCAN eps)")
  abline(h = 1.4, col = "red", lty = 2)
}
draw_knn_plot()                                  # show in RStudio Plots pane
png("plot_05_dbscan_kNNdist.png", width = 700, height = 500)
draw_knn_plot()                                  # redraw straight into the file
invisible(dev.off())

# 6b. Fit DBSCAN
db_model <- dbscan::dbscan(scaled_features, eps = 1.4, minPts = 3)
df_clean$dbscan_cluster <- factor(db_model$cluster)  # cluster 0 = noise/outlier

cat("\nDBSCAN cluster assignment (0 = noise / outlier point):\n")
print(df_clean[, c("id", "dbscan_cluster")])

p_dbscan <- fviz_cluster(list(data = scaled_features, cluster = db_model$cluster),
                          geom = "point", labelsize = 9, repel = TRUE,
                          ellipse = FALSE) +
  labs(title = "DBSCAN Clusters (cluster '0' = outlier / noise points)")
print(p_dbscan)                      # show in RStudio Plots pane
ggsave("plot_06_dbscan_clusters.png", p_dbscan, width = 7, height = 5.5)

# ---------------------------------------------------------------------------
# 7. ANOMALY DETECTION — flag years with unusual traffic growth/decline
# ---------------------------------------------------------------------------
detect_anomalies <- function(values, ids, threshold = 1.5) {
  v <- na.omit(values)
  m <- mean(v); s <- sd(v)
  z <- (values - m) / s
  data.frame(id = ids, value = values, z_score = z,
             is_anomaly = abs(z) > threshold)
}

pax_anom     <- detect_anomalies(df_clean$PAX_GROWTH, df_clean$id)
freight_anom <- detect_anomalies(df_clean$FREIGHT_GROWTH, df_clean$id)

cat("\nPassenger growth anomalies (|z| > 1.5):\n")
print(pax_anom[!is.na(pax_anom$z_score), ])
cat("\nFreight growth anomalies (|z| > 1.5):\n")
print(freight_anom[!is.na(freight_anom$z_score), ])

df_clean$pax_anomaly     <- pax_anom$is_anomaly
df_clean$freight_anomaly <- freight_anom$is_anomaly

# Visualize anomalies on the freight growth trend
p_anom <- ggplot(df_clean, aes(x = YEAR, y = FREIGHT_GROWTH,
                                color = OPERATOR, group = OPERATOR)) +
  geom_line(linewidth = 1) +
  geom_point(aes(shape = freight_anomaly, size = freight_anomaly)) +
  scale_shape_manual(values = c(16, 17)) +
  scale_size_manual(values = c(2, 5)) +
  labs(title = "Freight Growth Rate with Detected Anomalies (triangle = anomaly)",
       y = "YoY Freight Growth (%)", x = "Year") +
  theme_minimal()
print(p_anom)                        # show in RStudio Plots pane
ggsave("plot_07_freight_anomalies.png", p_anom, width = 7, height = 4.5)

# ---------------------------------------------------------------------------
# 8. SAVE FINAL RESULTS TABLE
# ---------------------------------------------------------------------------
final_results <- df_clean[, c("YEAR", "OPERATOR", "PAX_TOTAL", "FREIGHT_TOTAL",
                               "PAX_GROWTH", "FREIGHT_GROWTH",
                               "kmeans_cluster", "dbscan_cluster",
                               "pax_anomaly", "freight_anomaly")]
write.csv(final_results, "traffic_analysis_results.csv", row.names = FALSE)

cat("\n\n===== DONE =====\n")
cat("Plots saved as plot_01...plot_07 (.png)\n")
cat("Full results table saved as traffic_analysis_results.csv\n")
