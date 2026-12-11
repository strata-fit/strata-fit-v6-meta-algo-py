# Independent Cox reference results for the cases written by make_cases.py.
# R survival::coxph, Breslow ties, 95% Wald intervals exp(b +/- qnorm(0.975) se).
# Non-estimable (aliased) terms are reported by R as NA.
#
# Two models per case:
#   terms.csv / models.csv             unstratified: one baseline hazard for
#                                      all patients (the production fit when
#                                      all patients are in ONE node)
#   terms_strata.csv / models_strata.csv  + strata(node): one baseline hazard
#                                      per node (the production fit with the
#                                      patients split over the nodes)
#
# Run (from the repository root):
#   Rscript tests/reference/cox/reference.R
suppressPackageStartupMessages(library(survival))

here <- "tests/reference/cox"
base_terms <- c("age10", "female", "sero_either", "sero_both")
covariates <- list(
  basic             = base_terms,
  constant          = c(base_terms, "sero_missing"),
  collinear         = c(base_terms, "sero_any"),
  empty_reference   = c("age10", "female", "year_a", "year_b", "year_c"),
  missing_covariate = base_terms,
  locally_constant  = base_terms,
  no_events         = base_terms,
  centre_level      = c(base_terms, "academic"),
  zero_event_node   = base_terms,
  single_event_node = base_terms
)
ctrl <- coxph.control(eps = 1e-10, iter.max = 50)
fmt <- function(x) ifelse(is.na(x), "NA", sprintf("%.15g", x))

out <- list(unstratified = list(terms = list(), models = list()),
            strata = list(terms = list(), models = list()))
add_fit <- function(model, case, fit) {
  b <- coef(fit)
  se <- sqrt(diag(vcov(fit, complete = TRUE)))
  se[is.na(b)] <- NA
  z <- b / se
  q <- qnorm(0.975)
  out[[model]]$terms[[length(out[[model]]$terms) + 1]] <<- data.frame(
    case = case, term = names(b), coef = fmt(b), se = fmt(se), z = fmt(z),
    p = fmt(2 * pnorm(-abs(z))), lower_ci = fmt(exp(b - q * se)),
    upper_ci = fmt(exp(b + q * se)))
  df <- sum(!is.na(b))
  ll <- fit$loglik[length(fit$loglik)]
  out[[model]]$models[[length(out[[model]]$models) + 1]] <<- data.frame(
    case = case, status = "fitted", n = fit$n, nevent = fit$nevent, df = df,
    loglik = fmt(ll), aic = fmt(-2 * ll + 2 * df), iter = fit$iter)
}
formula_for <- function(terms, model) {
  rhs <- paste(terms, collapse = " + ")
  if (model == "strata") rhs <- paste(rhs, "+ strata(node)")
  as.formula(paste("Surv(time, event) ~", rhs))
}

for (model in names(out)) {
  for (case in names(covariates)) {
    data <- read.csv(file.path(here, "cases", paste0(case, ".csv")))
    if (sum(data$event) == 0) {
      # coxph would return an all-zero fit with a warning; there is no model.
      out[[model]]$models[[length(out[[model]]$models) + 1]] <- data.frame(
        case = case, status = "no_events", n = nrow(data), nevent = 0, df = 0,
        loglik = "NA", aic = "NA", iter = 0)
      next
    }
    add_fit(model, case, coxph(formula_for(covariates[[case]], model), data = data,
                               ties = "breslow", control = ctrl))
  }

  # Inference at a non-converged estimate: one Newton step from beta = 0 ...
  data <- read.csv(file.path(here, "cases", "basic.csv"))
  f <- formula_for(base_terms, model)
  one <- suppressWarnings(coxph(f, data = data, ties = "breslow",
                                control = coxph.control(iter.max = 1)))
  # ... then log-likelihood and standard errors evaluated AT that estimate
  # (iter.max = 0 evaluates at init without moving).
  at <- coxph(f, data = data, ties = "breslow", init = coef(one),
              control = coxph.control(iter.max = 0))
  add_fit(model, "basic_one_step", at)
}

write_pair <- function(model, suffix) {
  write.csv(do.call(rbind, out[[model]]$terms), file.path(here, paste0("terms", suffix, ".csv")),
            row.names = FALSE, quote = FALSE)
  write.csv(do.call(rbind, out[[model]]$models), file.path(here, paste0("models", suffix, ".csv")),
            row.names = FALSE, quote = FALSE)
}
write_pair("unstratified", "")
write_pair("strata", "_strata")
cat(R.version.string, "survival", as.character(packageVersion("survival")), "\n")
