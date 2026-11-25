# Linear extrapolation of pvc() age smoothers beyond the training age range.
# A finite B-spline basis is zero past its last knot, so a fitted pvc() smoother evaluated outside the training
# range collapses toward the baseline of the other terms. Here the smoother is rebuilt from the stored coefficients
# and the training age range, and extended linearly from its value and slope at the boundary, on the link scale:
#   param(age) = param(boundary) - f_age(boundary) + f_age_linear(age)
# sigma and nu are held constant beyond the training range.

library(gamlss)

.bbase <- function(x, xl, xr, ndx, deg, quantiles = FALSE) {
    tpower <- function(x, t, p) (x - t)^p * (x > t)
    dx <- (xr - xl) / ndx
    if (quantiles) {
        knots <- sort(c(seq(xl - deg * dx, xl, dx), quantile(x, prob = seq(0, 1, length = ndx)), seq(xr, xr + deg * dx, dx)))
        splineDesign(knots, x = x, outer.ok = TRUE, ord = deg + 1)
    } else {
        knots <- seq(xl - deg * dx, xr + deg * dx, by = dx)
        P <- outer(x, knots, tpower, deg)
        n <- dim(P)[2]
        D <- diff(diag(n), diff = deg + 1) / (gamma(deg + 1) * dx^deg)
        (-1)^(deg + 1) * P %*% t(D)
    }
}

.FbyX <- function(fac, X) {
    A <- model.matrix(~fac - 1, contrasts.arg = NULL)
    nlev <- nlevels(fac)
    XX <- NULL
    for (i in 1:nlev) {
        NX <- A[, i] * X
        XX <- if (i == 1) NX else cbind(XX, NX)
    }
    XX
}

.find_pvc_coefsmo <- function(coefSmo_list) {
    if (is.null(coefSmo_list)) return(NULL)
    for (e in coefSmo_list) {
        if (inherits(e, "pvc")) return(e)
        if (is.list(e) && !inherits(e, "lme") && "coef" %in% names(e) &&
            "lambda" %in% names(e) && "edf" %in% names(e)) return(e)
    }
    NULL
}

.age_smooth <- function(p, ages, xl, xr, sex_level = NULL, inter = 20, degree = 3) {
    xmax <- xr + 0.01 * (xr - xl)
    xmin <- xl - 0.01 * (xr - xl)
    X <- .bbase(ages, xmin, xmax, inter, degree, FALSE)
    if (!is.null(p$by)) {
        fac <- factor(rep(as.character(sex_level), length(ages)), levels = levels(p$by))
        BX <- .FbyX(fac, X)
    } else {
        BX <- X
    }
    as.vector(BX %*% p$coef)
}

.age_smooth_extrap <- function(p, ages, xl, xr, sex_level = NULL, h = 0.5) {
    out <- numeric(length(ages))

    above <- ages > xr
    if (any(above)) {
        f_hi <- .age_smooth(p, xr, xl, xr, sex_level)
        f_hi_minus_h <- .age_smooth(p, xr - h, xl, xr, sex_level)
        slope_hi <- (f_hi - f_hi_minus_h) / h
        out[above] <- f_hi + slope_hi * (ages[above] - xr)
    }

    below <- ages < xl
    if (any(below)) {
        f_lo <- .age_smooth(p, xl, xl, xr, sex_level)
        f_lo_plus_h <- .age_smooth(p, xl + h, xl, xr, sex_level)
        slope_lo <- (f_lo_plus_h - f_lo) / h
        out[below] <- f_lo + slope_lo * (ages[below] - xl)
    }

    in_range <- !above & !below
    if (any(in_range)) {
        out[in_range] <- .age_smooth(p, ages[in_range], xl, xr, sex_level)
    }

    out
}

extrapolate_param <- function(fit, param_name, ages, sex_vec, boundary_values,
                              xl, xr) {
    coefSmo_list <- fit[[paste0(param_name, ".coefSmo")]]
    p <- .find_pvc_coefsmo(coefSmo_list)
    if (is.null(p)) {
        return(boundary_values)
    }
    if (param_name %in% c("sigma", "nu")) return(boundary_values)

    out <- boundary_values
    needs_extrap <- ages > xr | ages < xl
    if (!any(needs_extrap)) return(out)

    clamped_ages <- pmin(pmax(ages, xl), xr)

    if (!is.null(p$by)) {
        f_boundary <- mapply(function(a, s) .age_smooth(p, a, xl, xr, sex_level = s),
                             clamped_ages[needs_extrap], sex_vec[needs_extrap])
        f_actual <- mapply(function(a, s) .age_smooth_extrap(p, a, xl, xr, sex_level = s),
                           ages[needs_extrap], sex_vec[needs_extrap])
    } else {
        f_boundary <- .age_smooth(p, clamped_ages[needs_extrap], xl, xr)
        f_actual <- .age_smooth_extrap(p, ages[needs_extrap], xl, xr)
    }

    out[needs_extrap] <- boundary_values[needs_extrap] - f_boundary + f_actual
    out
}
