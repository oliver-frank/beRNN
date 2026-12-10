# Marker trajectories: GAMLSS with Subject, Marker, and penalized splines over Month
library(tidyverse)
library(gamlss)

target_dir <- "C:/Users/oliver.frank/Desktop/PyProjects/beRNN/data/"
out_dir    <- target_dir # change if you want outputs saved elsewhere
markers    <- c("Marker_1", "Marker_2", "Marker_3")

# ---- 1. Data (wide -> long over markers) ---------------------------------------
dat <- list.files(
  target_dir,
  pattern = "trajectory_data_.*highDim_correctOnly.*\\.csv$",
  full.names = TRUE
) %>%
  map_df(~ read_csv(.x, show_col_types = FALSE)) %>%
  mutate(
    Month_num = parse_number(as.character(Month)),
    Subject   = factor(Subject),
    Model_UID = factor(Model_ID)
  ) %>%
  pivot_longer(all_of(markers), names_to = "Marker", values_to = "Value") %>%
  mutate(
    Marker  = factor(Marker, levels = markers),
    Month_f = factor(Month_num, levels = sort(unique(Month_num)))
  ) %>%
  drop_na(Value, Subject, Marker, Month_num) %>%
  as.data.frame()

# Keep Month as numeric for pb() splines
dat$Month <- dat$Month_num

# ---- 2. Models -----------------------------------------------------------------
# Simpler baseline without Subject-specific splines
m_base <- gamlss(
  Value ~ Subject + Marker + pb(Month),
  family = NO(),
  data = dat,
  n.cyc = 200
)

# Full model with main and by-group penalized splines over Month
fit <- gamlss(
  Value ~ Subject + Marker + pvc(Month, by = Subject),
  family = NO(),
  data = dat,
  n.cyc = 200
)

# ---- 3. Likelihood ratio test and residual check -------------------------------
LR.test(m_base, fit)
plot(fit)

# ---- 4. Coefficient table (parametric terms) -----------------------------------
coef_table <- as.data.frame(summary(fit, type = "qr", save = TRUE)$coef.table) %>%
  rownames_to_column("term") %>%
  filter(str_detect(term, "^(Subject|Marker)")) %>%
  transmute(
    term,
    estimate = Estimate,
    SE       = `Std. Error`,
    CI_low   = Estimate - 1.96 * SE,
    CI_high  = Estimate + 1.96 * SE,
    p        = `Pr(>|t|)`
  )
print(coef_table)

# ---- 5. Spline / trajectory curves ---------------------------------------------
# Marginal Marker curves over Month with Subject effects held at their mean
get_marker_curves <- function(model, data) {
  subj_cols <- grep("^Subject", names(coef(model)), value = TRUE)
  X_subj    <- model.matrix(~ Subject, data = data)[, -1, drop = FALSE]
  common_s  <- intersect(colnames(X_subj), subj_cols)
  subj_eff  <- if (length(common_s) > 0) {
    drop(X_subj[, common_s, drop = FALSE] %*% coef(model)[common_s])
  } else {
    rep(0, nrow(data))
  }
  
  data %>%
    mutate(mu_adj = model$mu.lp - subj_eff + mean(subj_eff)) %>%
    group_by(Marker, Month) %>%
    summarise(value = mean(mu_adj), .groups = "drop") %>%
    group_by(Marker) %>%
    reframe(as.data.frame(spline(Month, value, n = 200, method = "natural", ties = mean))) %>%
    transmute(Marker, Month = x, value = y)
}

# Subject-specific curves over Month averaged across Markers
get_subject_curves <- function(model, data) {
  mark_cols <- grep("^Marker", names(coef(model)), value = TRUE)
  X_mark    <- model.matrix(~ Marker, data = data)[, -1, drop = FALSE]
  common_m  <- intersect(colnames(X_mark), mark_cols)
  mark_eff  <- if (length(common_m) > 0) {
    drop(X_mark[, common_m, drop = FALSE] %*% coef(model)[common_m])
  } else {
    rep(0, nrow(data))
  }
  
  data %>%
    mutate(mu_adj = model$mu.lp - mark_eff + mean(mark_eff)) %>%
    group_by(Subject, Month) %>%
    summarise(value = mean(mu_adj), .groups = "drop") %>%
    group_by(Subject) %>%
    reframe(as.data.frame(spline(Month, value, n = 200, method = "natural", ties = mean))) %>%
    transmute(Subject, Month = x, value = y)
}

marker_curves  <- get_marker_curves(fit, dat)
subject_curves <- get_subject_curves(fit, dat)

observed_marker <- dat %>%
  group_by(Marker, Month) %>%
  summarise(value = mean(Value), .groups = "drop")

observed_subject <- dat %>%
  group_by(Subject, Month) %>%
  summarise(value = mean(Value), .groups = "drop")

month_breaks <- sort(unique(dat$Month))

# Marker trajectories across Month
p_markers <- ggplot(marker_curves, aes(Month, value, colour = Marker)) +
  geom_line(linewidth = 1) +
  geom_point(data = observed_marker, alpha = 0.7) +
  scale_x_continuous(breaks = month_breaks) +
  labs(y = "Predicted Value", title = "Marker trajectories over Month (Subject averaged)") +
  theme_bw()

# Subject trajectories faceted by Subject
p_subjects <- ggplot(subject_curves, aes(Month, value)) +
  geom_point(data = observed_subject, alpha = 0.6) +
  geom_line(colour = "steelblue", linewidth = 1) +
  scale_x_continuous(breaks = month_breaks) +
  facet_wrap(~ Subject) +
  labs(y = "Predicted Value", title = "Subject trajectories over Month (Marker averaged)") +
  theme_bw()

# ---- 6. Save -------------------------------------------------------------------
write_excel_csv2(coef_table, file.path(out_dir, "markers_gamlss_coefficients.csv"))

pdf(file.path(out_dir, "markers_gamlss_spline_curves.pdf"), width = 11, height = 8)
print(p_markers)
print(p_subjects)
dev.off()