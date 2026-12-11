#!/usr/bin/env Rscript
# ============================================================================
# PHASE VII-B: HUMAN GBM RADIOTHERAPY SURVIVAL ANALYSIS (R)
# ============================================================================
# Project: Perturbation-Guided Ensemble Machine Learning Framework for
#          Glioblastoma Regulatory Network Discovery
# ============================================================================

library(survival)
library(data.table)

get_script_dir <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  match <- grep("^--file=", cmd_args)
  if (length(match) > 0) return(dirname(normalizePath(sub("^--file=", "", cmd_args[match]))))
  return(getwd())
}

script_dir <- get_script_dir()
repo_root <- normalizePath(file.path(script_dir, "..", ".."), mustWork = FALSE)

output_path <- Sys.getenv("GBM_OUTPUT_PATH", "")
if (output_path == "") {
  output_path <- ifelse(dir.exists(file.path(repo_root, "outputs")), file.path(repo_root, "outputs"), file.path(script_dir, "outputs"))
}
data_path <- Sys.getenv("GBM_DATA_PATH", "")
if (data_path == "") {
  data_path <- ifelse(dir.exists(file.path(repo_root, "Dataset")), file.path(repo_root, "Dataset"), file.path(script_dir, "Dataset"))
}

hd <- file.path(data_path, "human_cohorts")
out <- file.path(output_path, "phase7_human_validation")
dir.create(out, showWarnings = FALSE, recursive = TRUE)

genes <- c("EEF1A1", "PSMB8", "FLT1", "VIM", "CENPA", "HSPH1", "NR4A1", "JUNB", "AKR1B1", "SP110")

run_cox_km <- function(df, time_col, event_col, gene, covars = NULL) {
  sub <- df[!is.na(df[[time_col]]) & !is.na(df[[event_col]]) & df[[time_col]] > 0 & !is.na(df[[gene]]), ]
  if (nrow(sub) < 15) return(NULL)
  fit_u <- coxph(as.formula(paste0("Surv(", time_col, ", ", event_col, ") ~ ", gene)), data = sub)
  su <- summary(fit_u)

  med <- median(sub[[gene]], na.rm = TRUE)
  sub$grp <- ifelse(sub[[gene]] >= med, "High", "Low")
  sd <- survdiff(as.formula(paste0("Surv(", time_col, ", ", event_col, ") ~ grp")), data = sub)
  p_km <- 1 - pchisq(sd$chisq, df = 1)
  km_fit <- survfit(as.formula(paste0("Surv(", time_col, ", ", event_col, ") ~ grp")), data = sub)
  med_surv <- summary(km_fit)$table[, "median"]

  adj_hr <- NA; adj_l <- NA; adj_u <- NA; adj_p <- NA; n_adj <- NA
  if (!is.null(covars)) {
    sub_a <- sub[complete.cases(sub[, c(gene, covars)]), ]
    if (nrow(sub_a) >= 20) {
      f_adj <- as.formula(paste0("Surv(", time_col, ", ", event_col, ") ~ ", paste(c(gene, covars), collapse = " + ")))
      fit_a <- tryCatch(coxph(f_adj, data = sub_a), error = function(e) NULL)
      if (!is.null(fit_a)) {
        sa <- summary(fit_a)
        adj_hr <- sa$conf.int[1, 1]; adj_l <- sa$conf.int[1, 3]; adj_u <- sa$conf.int[1, 4]; adj_p <- sa$coefficients[1, 5]; n_adj <- nrow(sub_a)
      }
    }
  }

  data.frame(
    Gene = gene, N = nrow(sub), Events = sum(sub[[event_col]] == 1),
    HR = su$conf.int[1, 1], CI_Lower = su$conf.int[1, 3], CI_Upper = su$conf.int[1, 4], Cox_P = su$coefficients[1, 5],
    KM_LogRank_P = p_km, Median_Surv_High = as.numeric(med_surv["grp=High"]), Median_Surv_Low = as.numeric(med_surv["grp=Low"]),
    Adj_N = n_adj, Adj_HR = adj_hr, Adj_CI_Lower = adj_l, Adj_CI_Upper = adj_u, Adj_Cox_P = adj_p,
    stringsAsFactors = FALSE
  )
}

export_km <- function(df, time_col, event_col, gene, label) {
  sub <- df[!is.na(df[[time_col]]) & !is.na(df[[event_col]]) & df[[time_col]] > 0 & !is.na(df[[gene]]), ]
  med <- median(sub[[gene]], na.rm = TRUE)
  sub$Group <- ifelse(sub[[gene]] >= med, "High", "Low")
  fit <- survfit(as.formula(paste0("Surv(", time_col, ", ", event_col, ") ~ Group")), data = sub)
  res <- data.frame(
    time = fit$time, surv = fit$surv, lower = fit$lower, upper = fit$upper,
    strata = rep(names(fit$strata), fit$strata), n_risk = fit$n.risk, stringsAsFactors = FALSE
  )
  zero_rows <- data.frame(
    time = c(0, 0), surv = c(1, 1), lower = c(1, 1), upper = c(1, 1),
    strata = c("Group=High", "Group=Low"),
    n_risk = c(sum(sub$Group == "High"), sum(sub$Group == "Low")), stringsAsFactors = FALSE
  )
  res <- rbind(zero_rows, res)
  res$Label <- label
  res
}

all_res <- list()

# TCGA-GBM
tcga_e <- fread(file.path(hd, "TCGA_GBM_HiSeqV2.gz"), data.table = FALSE)
rownames(tcga_e) <- toupper(tcga_e$sample); tcga_e$sample <- NULL
tcga_c <- fread(file.path(hd, "TCGA_GBM_clinicalMatrix.tsv"), data.table = FALSE)
tcga_s <- fread(file.path(hd, "TCGA_GBM_survival.txt"), data.table = FALSE)

sub_t <- as.data.frame(t(tcga_e[genes, , drop = FALSE]))
sub_t$sampleID <- rownames(sub_t)
tdf <- merge(sub_t, tcga_c[, c("sampleID", "sample_type", "radiation_therapy", "age_at_initial_pathologic_diagnosis", "gender")], by = "sampleID")
tdf <- merge(tdf, tcga_s[, c("sample", "OS", "OS.time")], by.x = "sampleID", by.y = "sample")
tdf <- tdf[tdf$sample_type == "Primary Tumor", ]
colnames(tdf)[colnames(tdf) == "age_at_initial_pathologic_diagnosis"] <- "Age"
tdf$Age <- as.numeric(tdf$Age); tdf$Sex <- factor(tdf$gender)
tdf$OS_months <- tdf$OS.time / 30.4375

t_rt <- tdf[tdf$radiation_therapy == "YES" & !is.na(tdf$radiation_therapy), ]
for (g in genes) {
  r1 <- run_cox_km(tdf, "OS.time", "OS", g, c("Age", "Sex")); r1$Cohort <- "TCGA-GBM"; r1$Stratum <- "All Primary GBM"
  r2 <- run_cox_km(t_rt, "OS.time", "OS", g, c("Age", "Sex")); r2$Cohort <- "TCGA-GBM"; r2$Stratum <- "Radiotherapy-Treated GBM"
  all_res[[length(all_res) + 1]] <- r1; all_res[[length(all_res) + 1]] <- r2
}
km_tcga <- export_km(t_rt, "OS_months", "OS", "HSPH1", "TCGA_RT_HSPH1")

# CGGA-693 & CGGA-325
km_325 <- NULL
for (cname in c("CGGA-693", "CGGA-325")) {
  c_file <- ifelse(cname == "CGGA-693", "CGGA.mRNAseq_693_clinical.20200506.txt", "CGGA.mRNAseq_325_clinical.20200506.txt")
  e_file <- ifelse(cname == "CGGA-693", "CGGA.mRNAseq_693.RSEM-genes.20200506.txt", "CGGA.mRNAseq_325.RSEM-genes.20200506.txt")
  clin <- fread(file.path(hd, c_file), data.table = FALSE)
  expr <- fread(file.path(hd, e_file), data.table = FALSE)
  expr <- expr[!duplicated(toupper(expr$Gene_Name)), ]
  rownames(expr) <- toupper(expr$Gene_Name); expr$Gene_Name <- NULL

  gbm_c <- clin[grepl("GBM", clin$Histology, ignore.case = TRUE) | clin$Grade == "WHO IV", ]
  ids <- intersect(gbm_c$CGGA_ID, colnames(expr))
  df <- as.data.frame(t(log2(as.matrix(expr[genes, ids, drop = FALSE]) + 1)))
  df$CGGA_ID <- rownames(df); df <- merge(df, gbm_c, by = "CGGA_ID")
  df$OS <- as.numeric(df$OS); df$OS_months <- df$OS / 30.4375
  df$Event <- as.numeric(df$`Censor (alive=0; dead=1)`)
  df$Radio <- as.numeric(df$`Radio_status (treated=1;un-treated=0)`)
  df$Age <- as.numeric(df$Age); df$Sex <- factor(df$Gender); df$IDH <- factor(df$IDH_mutation_status)

  c_rt <- df[!is.na(df$Radio) & df$Radio == 1, ]
  for (g in genes) {
    r1 <- run_cox_km(df, "OS", "Event", g, c("Age", "Sex", "IDH")); r1$Cohort <- cname; r1$Stratum <- "All GBM"
    r2 <- run_cox_km(c_rt, "OS", "Event", g, c("Age", "Sex", "IDH")); r2$Cohort <- cname; r2$Stratum <- "Radiotherapy-Treated GBM"
    all_res[[length(all_res) + 1]] <- r1; all_res[[length(all_res) + 1]] <- r2
  }
  if (cname == "CGGA-325") {
    km_325 <- export_km(c_rt, "OS_months", "Event", "AKR1B1", "CGGA325_RT_AKR1B1")
  }
}

res_df <- do.call(rbind, all_res)
res_df$Cox_FDR <- NA; res_df$KM_FDR <- NA
for (co in unique(res_df$Cohort)) {
  for (st in unique(res_df$Stratum)) {
    idx <- res_df$Cohort == co & res_df$Stratum == st
    if (sum(idx) > 0) {
      res_df$Cox_FDR[idx] <- p.adjust(res_df$Cox_P[idx], method = "BH")
      res_df$KM_FDR[idx] <- p.adjust(res_df$KM_LogRank_P[idx], method = "BH")
    }
  }
}

write.csv(res_df, file.path(out, "Table_Human_Survival_Summary.csv"), row.names = FALSE)
write.csv(rbind(km_tcga, km_325), file.path(out, "Human_KM_Curves_Data.csv"), row.names = FALSE)
cat("[DONE] Phase VII-B Human GBM survival analysis completed cleanly.\n")
