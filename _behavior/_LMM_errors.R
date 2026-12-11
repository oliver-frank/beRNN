# Error categories: one p-value per task testing participant-specific splines over Month
library(tidyverse)
library(gamlss)

# ---- 1. Data -------------------------------------------------------------------
data_path <- "W:\\group_csp\\analyses\\oliver.frank\\Data\\splineAnalysis\\errors\\all_tasks_flat_counts_monthWise.csv"
all_data  <- read.csv(data_path, stringsAsFactors = FALSE)

# Keep categories with >= 10 counts for every participant; pool the rest into OTHER_RARE
prep_task <- function(dt) {
  counts <- xtabs(count ~ error_category + subject, data = dt)
  keep   <- rownames(counts)[apply(counts, 1, min) >= 10]
  if (length(keep) < 2) return(NULL)
  cats <- if (nrow(counts) > length(keep)) c(keep, "OTHER_RARE") else keep
  
  dt %>%
    mutate(error_category = ifelse(error_category %in% keep, error_category, "OTHER_RARE")) %>%
    group_by(task, subject, month, error_category) %>%
    summarise(count = sum(count), .groups = "drop") %>%
    complete(nesting(task, subject, month), error_category = cats, fill = list(count = 0)) %>%
    group_by(task, subject, month) %>%
    mutate(total = sum(count)) %>%
    ungroup() %>%
    filter(total > 0)
}

df_final <- bind_rows(lapply(split(all_data, all_data$task), prep_task)) %>%
  transmute(
    Participant = factor(subject),
    Month       = as.numeric(sub("month_", "", month)),
    Task        = factor(task),
    Category    = factor(error_category),
    count,
    total
  ) %>%
  as.data.frame()

# ---- 2. One model & LRT per task across categories and months ------------------
fit_task <- function(d_task) {
  d_task    <- droplevels(as.data.frame(d_task))
  task_name <- as.character(d_task$Task[1])

  # Null: Category baseline (plus optional Month / spline)
  m_null <- tryCatch(
    gamlss(
      cbind(count, total - count) ~ Category + pb(Month),
      family = BI(), data = d_task, n.cyc = 200, trace = FALSE
    ),
    error = function(e) NULL
  )

  # Alternative: adds Participant x Category interaction (and optional Month trajectory)
  m_alt <- tryCatch(
    gamlss(
      cbind(count, total - count) ~ Category * Participant + pvc(Month),
      family = BI(), data = d_task, n.cyc = 200, trace = FALSE
    ),
    error = function(e) NULL
  )
  
  if (is.null(m_null) || is.null(m_alt)) {
    message("Model failed for Task: ", task_name)
    d_task$fit_alt  <- NA_real_
    d_task$fit_null <- if (!is.null(m_null)) 100 * fitted(m_null) else NA_real_
    return(list(
      test = tibble(Task = task_name, LRT = NA_real_, df = NA_real_, p = NA_real_),
      data = d_task
    ))
  }
  
  lrt_val <- deviance(m_null) - deviance(m_alt)
  df_val  <- m_alt$df.fit - m_null$df.fit
  p_val   <- pchisq(lrt_val, df = df_val, lower.tail = FALSE)
  
  d_task$fit_alt  <- 100 * fitted(m_alt)
  d_task$fit_null <- 100 * fitted(m_null)
  
  list(
    test = tibble(Task = task_name, LRT = lrt_val, df = df_val, p = p_val),
    data = d_task
  )
}

fits <- lapply(split(df_final, df_final$Task), fit_task)

# ---- 3. Results table ----------------------------------------------------------
task_lrt_table <- bind_rows(lapply(fits, `[[`, "test")) %>%
  mutate(p_holm = p.adjust(p, method = "holm"))

print(as.data.frame(task_lrt_table), digits = 3)

# ---- 4. Plots: one page per task ---------------------------------------------
fitted_data <- bind_rows(lapply(fits, `[[`, "data"))

plot_task <- function(d) {
  ggplot(d, aes(Month, colour = Participant)) +
    geom_point(aes(y = 100 * count / total), size = 1, alpha = 0.7) +
    geom_line(aes(y = fit_alt)) +
    geom_line(aes(y = fit_null), colour = "black", linetype = 2) +
    facet_wrap(~ Category) +
    scale_x_continuous(breaks = 1:12) +
    labs(title = d$Task[1], y = "Share of errors (%)") +
    theme_bw()
}

plots <- lapply(split(fitted_data, fitted_data$Task), plot_task)

# ---- 5. Save -------------------------------------------------------------------
out_dir <- dirname(data_path)
write_excel_csv2(task_lrt_table, file.path(out_dir, "errorCategories_task_LRT.csv"))

pdf(file.path(out_dir, "errorCategories_task_spline_curves.pdf"), width = 12, height = 8)
for (p in plots) print(p)
dev.off()