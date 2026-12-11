# Independent Cox reference results for the cases written by make_cases.py.
# R survival::coxph, Breslow ties, 95% Wald intervals exp(b +/- qnorm(0.975) se).
# Non-estimable (aliased) terms are reported by R as NA.
#
# Run (from the repository root):
#   Rscript tests/reference/cox/reference.R
# Writes terms.csv and models.csv next to this script.
suppressPackageStartupMessages(library(survival))

here <- "tests/reference/cox"
covariates <- list(
  basic             = c("age10", "female", "sero_either", "sero_both"),
  constant          = c("age10", "female", "sero_either", "sero_both", "sero_missing"),
  collinear         = c("age10", "female", "sero_either", "sero_both", "sero_any"),
  empty_reference   = c("age10", "female", "year_a", "year_b", "year_c"),
  missing_covariate = c("age10", "female", "sero_either", "sero_both"),
  locally_constant  = c("age10", "female", "sero_either", "sero_both"),
  no_events         = c("age10", "female", "sero_either", "sero_both")
)
ctrl <- coxph.control(eps = 1e-10, iter.max = 50)
fmt <- function(x) ifelse(is.na(x), "NA", sprintf("%.15g", x))

terms <- list(); models <- list()
add_fit <- function(case, fit, data) {
  b <- coef(fit)
  se <- sqrt(diag(vcov(fit, complete = TRUE)))
  se[is.na(b)] <- NA
  z <- b / se
  q <- qnorm(0.975)
  terms[[length(terms) + 1]] <<- data.frame(
    case = case, term = names(b), coef = fmt(b), se = fmt(se), z = fmt(z),
    p = fmt(2 * pnorm(-abs(z))), lower_ci = fmt(exp(b - q * se)),
    upper_ci = fmt(exp(b + q * se)))
  df <- sum(!is.na(b))
  ll <- fit$loglik[length(fit$loglik)]
  models[[length(models) + 1]] <<- data.frame(
    case = case, status = "fitted", n = fit$n, nevent = fit$nevent, df = df,
    loglik = fmt(ll), aic = fmt(-2 * ll + 2 * df), iter = fit$iter)
}

for (case in names(covariates)) {
  data <- read.csv(file.path(here, "cases", paste0(case, ".csv")))
  f <- as.formula(paste("Surv(time, event) ~", paste(covariates[[case]], collapse = " + ")))
  if (sum(data$event) == 0) {
    # coxph would return an all-zero fit with a warning; there is no model.
    models[[length(models) + 1]] <- data.frame(
      case = case, status = "no_events", n = nrow(data), nevent = 0, df = 0,
      loglik = "NA", aic = "NA", iter = 0)
    next
  }
  add_fit(case, coxph(f, data = data, ties = "breslow", control = ctrl), data)
}

# Inference at a non-converged estimate: one Newton step from beta = 0 ...
data <- read.csv(file.path(here, "cases", "basic.csv"))
f <- Surv(time, event) ~ age10 + female + sero_either + sero_both
one <- suppressWarnings(coxph(f, data = data, ties = "breslow",
                              control = coxph.control(iter.max = 1)))
# ... then log-likelihood and standard errors evaluated AT that estimate
# (iter.max = 0 evaluates at init without moving).
at <- coxph(f, data = data, ties = "breslow", init = coef(one),
            control = coxph.control(iter.max = 0))
add_fit("basic_one_step", at, data)

write.csv(do.call(rbind, terms), file.path(here, "terms.csv"), row.names = FALSE, quote = FALSE)
write.csv(do.call(rbind, models), file.path(here, "models.csv"), row.names = FALSE, quote = FALSE)
cat(R.version.string, "survival", as.character(packageVersion("survival")), "\n")
