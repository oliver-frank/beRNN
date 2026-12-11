# Accuracy: one spline over months for all participants vs. one per participant
library(jsonlite)
library(tidyverse)
library(gamlss)

dir <- "W:/group_csp/analyses/oliver.frank/Data/splineAnalysis/performance"

# ---- 1. Data -------------------------------------------------------------------
process_json_robust <- function(filepath, value_name) {
  raw_data <- fromJSON(filepath, simplifyVector = FALSE)
  enframe(raw_data, name = "Participant", value = "Months") %>%
    unnest_longer(Months, indices_to = "Month") %>%
    unnest_longer(Months, indices_to = "Task") %>%
    mutate(Values = map(Months, as.numeric)) %>%
    select(-Months) %>%
    unnest_longer(Values, indices_to = "Session") %>%
    rename(!!value_name := Values)
}

df_y    <- process_json_robust(file.path(dir, "participants_dict_accuracy.json"), "Accuracy")
df_comp <- process_json_robust(file.path(dir, "participants_dict_complexities.json"), "Complexity")

df_final <- df_y %>%
  left_join(df_comp, by = c("Participant", "Month", "Task", "Session")) %>%
  group_by(Participant, Month, Task) %>%
  fill(Complexity, .direction = "down") %>%
  ungroup() %>%
  mutate(Participant = factor(Participant),
         Month       = as.numeric(Month),
         Task        = factor(Task),
         Complexity  = factor(Complexity)) %>%
  drop_na(Participant, Month, Task, Complexity, Accuracy) %>%
  mutate(n_correct = round(Accuracy / 100 * 40),     # 40 trials per session
         n_wrong   = 40 - n_correct) %>%
  as.data.frame()

# ---- 2. Models -----------------------------------------------------------------
# without participant: one spline for everybody
m_noPart <- gamlss(cbind(n_correct, n_wrong) ~ Participant + pb(Month) + Complexity + Task,
                   family = BB(), data = df_final, n.cyc = 200)

# with participant: one spline per participant
m <- gamlss(cbind(n_correct, n_wrong) ~ Participant + pvc(Month, by = Participant) + Complexity + Task,
            family = BB(), data = df_final, n.cyc = 200)

# ---- 3. Likelihood ratio test and residual check -------------------------------
LR.test(m_noPart, m)
plot(m)

# ---- 4. Coefficient table ------------------------------------------------------
# exp(estimate) = odds ratio for a correct response
coef_table <- as.data.frame(summary(m, type = "qr", save = TRUE)$coef.table) %>%
  rownames_to_column("term") %>%
  filter(str_detect(term, "^(Complexity|Task)")) %>%
  transmute(term,
            estimate = Estimate,
            SE       = `Std. Error`,
            odds_ratio = exp(Estimate),
            CI_low   = exp(Estimate - 1.96 * SE),
            CI_high  = exp(Estimate + 1.96 * SE),
            p        = `Pr(>|t|)`)
print(coef_table)

# ---- 5. Spline plots -----------------------------------------------------------
# spline values with Complexity and Task effects set to their average
get_curves <- function(model) {
  X    <- model.matrix(~ Complexity + Task, data = df_final)[, -1, drop = FALSE]
  covs <- drop(X %*% coef(model)[colnames(X)])
  
  df_final %>%
    mutate(eta = model$mu.lp - covs + mean(covs)) %>%
    distinct(Participant, Month, eta) %>%
    group_by(Participant) %>%
    reframe(as.data.frame(spline(Month, eta, n = 200, method = "natural", ties = mean))) %>%
    transmute(Participant, Month = x, value = 100 * plogis(y))
}

curves  <- get_curves(m)

# dashed overall spline function
X    <- model.matrix(~ Participant + Complexity + Task, data = df_final)[, -1, drop = FALSE]
b    <- coef(m_noPart)[colnames(X)]
is_p <- startsWith(colnames(X), "Participant")
part <- drop(X[, is_p, drop = FALSE] %*% b[is_p])
covs <- drop(X[, !is_p, drop = FALSE] %*% b[!is_p])

overall <- df_final %>%
  mutate(eta = m_noPart$mu.lp - part - covs + mean(c(0, b[is_p])) + mean(covs)) %>%
  distinct(Month, eta) %>%
  reframe(as.data.frame(spline(Month, eta, n = 200, method = "natural", ties = mean))) %>%
  transmute(Month = x, value = 100 * plogis(y))

observed <- df_final %>%
  group_by(Participant, Month) %>%
  summarise(value = mean(Accuracy), .groups = "drop")

base <- ggplot(curves, aes(Month, value)) +
  scale_x_continuous(breaks = 1:12) +
  expand_limits(x = c(1, 12)) +
  labs(y = "Accuracy (%)") +
  theme_bw()

# all participants in one panel (dashed: overall spline)
p_all <- base +
  geom_line(aes(colour = Participant)) +
  geom_line(data = overall, linetype = 2, linewidth = 1)

# one panel per participant (points: monthly means)
p_facet <- base +
  geom_point(data = observed) +
  geom_line(data = overall, linetype = 2) +
  geom_line(colour = "steelblue", linewidth = 1) +
  facet_wrap(~ Participant)

# ---- 6. Save -------------------------------------------------------------------
write_excel_csv2(coef_table, file.path(dir, "accuracy_coefficients.csv"))

pdf(file.path(dir, "accuracy_spline_curves.pdf"), width = 11, height = 8)
print(p_all)
print(p_facet)
dev.off()