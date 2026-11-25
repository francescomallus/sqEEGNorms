# Patched version of gamlss::gamlss.pvc from the gamlss R package (Stasinopoulos and Rigby, GPL).
# Changes: singular systems in the fixed-df branches are solved with an SVD instead of solve(),
# and one-row prediction frames keep their matrix shape (drop = FALSE).
# Applied at run time with assignInNamespace(); the installed gamlss package is not modified.

.patched_gamlss_pvc <- function (x, y, w, xeval = NULL, ...) 
{
    regpen <- function(y, X, w, lambda, D) {
        RD <- rbind(R, sqrt(lambda) * D)
        svdRD <- svd(RD)
        rank <- sum(svdRD$d > max(svdRD$d) * .Machine$double.eps^0.8)
        U1 <- svdRD$u[1:p, 1:rank]
        y1 <- t(U1) %*% Qy
        beta <- svdRD$v[, 1:rank] %*% (y1/svdRD$d[1:rank])
        HH <- (svdRD$u)[1:p, 1:rank] %*% t(svdRD$u[1:p, 1:rank])
        df <- sum(diag(HH))
        fit <- list(beta = beta, edf = df)
        return(fit)
    }
    regpenByFactor <- function(y, X, w, fac, lambda, D) {
        sqrtLambda <- sqrt(lambda[as.numeric(rownames(BD))])
        RD <- rbind(BR, sqrtLambda * BD)
        svdRD <- svd(RD)
        rank <- sum(svdRD$d > max(svdRD$d) * .Machine$double.eps^0.8)
        U1 <- svdRD$u[1:(p * nlev), 1:rank]
        y1 <- t(U1) %*% BQy
        beta <- svdRD$v[, 1:rank] %*% (y1/svdRD$d[1:rank])
        HH <- (svdRD$u)[1:dim(RD)[2], 1:rank] %*% t(svdRD$u[1:dim(RD)[2], 
            1:rank])
        df <- sum(diag(HH))
        fv <- BX %*% beta
        fit <- list(beta = beta, edf = df, fv = fv)
        return(fit)
    }
    fnGAIC <- function(lambda, k) {
        fit <- regpen(y = y, X = X, w = w, lambda = lambda, D)
        fv <- X %*% fit$beta
        GAIC <- sum(w * (y - fv)^2) + k * fit$edf
        GAIC
    }
    fnGAICforFactor <- function(lambda, k) {
        fit <- regpenByFactor(y = yvar, X = BX, w = w, fac = by.var, 
            lambda = lambda, D = BD)
        fv <- fit$fv
        GAIC <- sum(w * (yvar - fv)^2) + k * fit$edf
        GAIC
    }
    fnGCV <- function(lambda, k) {
        I.lambda.D <- (1 + lambda * UDU$values)
        edf <- sum(1/I.lambda.D)
        y_Hy2 <- y.y - 2 * sum((yy^2)/I.lambda.D) + sum((yy^2)/((I.lambda.D)^2))
        GCV <- (n * y_Hy2)/(n - k * edf)^2
        GCV
    }
    fnGCVforFactor <- function(lambda, k) {
        fac <- as.factor(colnames(S))
        lambdas <- model.matrix(~fac - 1) %*% lambda
        I.lambda.D <- (1 + lambdas * UDU$values)
        edf <- sum(1/I.lambda.D)
        y_Hy2 <- y.y - 2 * sum((yy^2)/I.lambda.D) + sum((yy^2)/((I.lambda.D)^2))
        GCV <- (n * y_Hy2)/(n - k * edf)^2
        GCV
    }
    edf1_df <- function(lambda) {
        edf <- sum(1/(1 + lambda * UDU$values))
        (edf - df)
    }
    FbyX <- function(fac, X) {
        A <- model.matrix(~fac - 1, contrast = "")
        nlev <- nlevels(fac)
        for (i in 1:nlev) {
            NX <- A[, i] * X
            XX <- if (i == 1) 
                NX
            else cbind(XX, NX)
        }
        XX
    }
    ExpandD <- function(fac, D) {
        nlev <- nlevels(fac)
        pos1 <- 1
        pos2 <- p2 <- nrow(D)
        pos3 <- 1
        pos4 <- p <- ncol(D)
        BD <- matrix(0, nrow = nlev * p2, ncol = (nlev * p))
        cname <- rep(0, nlev * p)
        rname <- rep(0, nlev * p2)
        for (j in 1:nlev) {
            prow <- (pos1:pos2)
            pcol <- (pos3:pos4)
            pos1 <- pos2 + 1
            pos2 <- pos1 + p2 - 1
            pos3 <- pos4 + 1
            pos4 <- pos3 + p - 1
            DD <- D
            BD[prow, pcol] <- DD
            cname[pcol] <- j
            rname[prow] <- j
        }
        colnames(BD) <- cname
        rownames(BD) <- rname
        BD
    }
    is.Factor <- FALSE
    X <- if (is.null(xeval)) 
        as.matrix(attr(x, "X"))
    else as.matrix(attr(x, "X"))[seq(1, length(y)), ]
    D <- as.matrix(attr(x, "D"))
    lambda <- as.vector(attr(x, "lambda"))
    df <- as.vector(attr(x, "df"))
    by.var <- if (is.null(xeval)) 
        attr(x, "by")
    else attr(x, "by")[seq(1, length(y))]
    x.orig <- if (is.null(xeval)) 
        attr(x, "xorig")
    else attr(x, "xorig")[seq(1, length(y))]
    if (!is.null(by.var)) {
        if (is.factor(by.var)) {
            by.var <- as.factor(by.var)
            is.Factor <- TRUE
        }
        else {
            by.var <- as.vector(by.var)
        }
    }
    control <- as.list(attr(x, "control"))
    gamlss.env <- as.environment(attr(x, "gamlss.env"))
    startLambdaName <- as.character(attr(x, "NameForLambda"))
    order <- control$order
    N <- sum(w != 0)
    n <- nrow(X)
    p <- ncol(D)
    p2 <- nrow(D)
    tau2 <- sig2 <- NULL
    w <- if (is.null(by.var)) 
        w
    else {
        if (is.factor(by.var)) 
            w
        else w * (by.var^2)
    }
    yvar <- if (is.null(by.var)) 
        y
    else {
        if (is.factor(by.var)) 
            y
        else (y/ifelse(by.var == 0, 1e-04, by.var))
    }
    if (!is.Factor) {
        qrX <- qr(sqrt(w) * X, tol = .Machine$double.eps^0.8)
        R <- qr.R(qrX)
        Q <- qr.Q(qrX)
        Qy <- t(Q) %*% (sqrt(w) * yvar)
        lambdaS <- get(startLambdaName, envir = gamlss.env)
        if (lambdaS >= 1e+07) 
            lambda <- 1e+07
        if (lambdaS <= 1e-07) 
            lambda <- 1e-07
        if (is.null(df) && !is.null(lambda) || !is.null(df) && 
            !is.null(lambda)) {
            fit <- regpen(yvar, X, w, lambda, D)
            fv <- X %*% fit$beta
        }
        else if (is.null(df) && is.null(lambda)) {
            lambda <- get(startLambdaName, envir = gamlss.env)
            switch(control$method, ML = {
                for (it in 1:50) {
                  fit <- regpen(yvar, X, w, lambda, D)
                  gamma. <- D %*% as.vector(fit$beta)
                  fv <- X %*% fit$beta
                  sig2 <- sum(w * (yvar - fv)^2)/(N - fit$edf)
                  tau2 <- sum(gamma.^2)/(fit$edf - order)
                  lambda.old <- lambda
                  lambda <- sig2/tau2
                  if (lambda < 1e-07) lambda <- 1e-07
                  if (abs(lambda - lambda.old) < 1e-07 || lambda > 
                    1e+07) break
                  assign(startLambdaName, lambda, envir = gamlss.env)
                }
            }, GAIC = {
                lambda <- nlminb(lambda, fnGAIC, lower = 1e-07, 
                  upper = 1e+07, k = control$k)$par
                fit <- regpen(y = yvar, X = X, w = w, lambda = lambda, 
                  D)
                fv <- X %*% fit$beta
                assign(startLambdaName, lambda, envir = gamlss.env)
            }, GCV = {
                wy <- sqrt(w) * yvar
                y.y <- sum(wy^2)
                Rinv <- solve(R)
                S <- t(D) %*% D
                UDU <- eigen(t(Rinv) %*% S %*% Rinv)
                yy <- t(UDU$vectors) %*% Qy
                lambda <- nlminb(lambda, fnGCV, lower = 1e-07, 
                  upper = 1e+07, k = control$k)$par
                fit <- regpen(y = yvar, X = X, w = w, lambda = lambda, 
                  D)
                fv <- X %*% fit$beta
                assign(startLambdaName, lambda, envir = gamlss.env)
            })
        }
        else {
            svdR <- svd(R)
            rankR <- sum(svdR$d > max(dim(R)) * max(svdR$d) *
                .Machine$double.eps^0.8)
            Rinv <- svdR$v[, 1:rankR, drop = FALSE] %*% diag(1/svdR$d[1:rankR],
                rankR, rankR) %*% t(svdR$u[, 1:rankR, drop = FALSE])
            S <- t(D) %*% D
            UDU <- eigen(t(Rinv) %*% S %*% Rinv)
            lambda <- if (sign(edf1_df(0)) == sign(edf1_df(1e+05)))
                1e+05
            else uniroot(edf1_df, c(0, 1e+05))$root
            fit <- regpen(y, X, w, lambda, D)
            fv <- X %*% fit$beta
        }
        waug <- as.vector(c(w, rep(1, nrow(D))))
        xaug <- as.matrix(rbind(X, sqrt(lambda) * D))
        lev <- hat(sqrt(waug) * xaug, intercept = FALSE)[1:n]
        var <- lev/w
        if (is.null(xeval)) {
            if (is.null(by.var)) {
                list(fitted.values = fv, residuals = y - fv, 
                  var = var, nl.df = fit$edf - 2, lambda = lambda, 
                  coefSmo = list(coef = fit$beta, lambda = lambda, 
                    edf = fit$edf, tau2 = tau2, sig2 = sig2, 
                    method = control$method))
            }
            else {
                coefSmo <- list(coef = fit$beta, lambda = lambda, 
                  edf = fit$edf, sigb2 = tau2, sige2 = sig2, 
                  sigb = if (is.null(tau2)) NA else sqrt(tau2), 
                  sige = if (is.null(sig2)) NA else sqrt(sig2), 
                  x = x.orig, by = by.var, beta.x = fv, fv = fv * 
                    by.var, var = var, is.Factor = is.Factor, 
                  method = control$method)
                class(coefSmo) <- "pvc"
                out <- list(fitted.values = fv * by.var, residuals = y - 
                  (fv * by.var), var = var, nl.df = fit$edf - 
                  1, lambda = lambda, coefSmo = coefSmo)
            }
        }
        else {
            if (is.null(by.var)) {
                ll <- dim(as.matrix(attr(x, "X")))[1]
                nx <- as.matrix(attr(x, "X"))[seq(length(y) + 
                  1, ll), ]
                pred <- drop(nx %*% fit$beta)
            }
            else {
                ll <- dim(as.matrix(attr(x, "X")))[1]
                nx <- as.matrix(attr(x, "X"))[seq(length(y) + 
                  1, ll), ]
                by.varExtra <- attr(x, "by")[seq(length(y) + 
                  1, ll)]
                pred <- drop(nx %*% fit$beta) * by.varExtra
            }
            pred
        }
    }
    else {
        nlev <- nlevels(by.var)
        lev <- levels(by.var)
        fit <- list(nlev)
        coefbeta <- list(nlev)
        fv <- rep(0, length(y))
        vedf <- rep(0, nlev)
        if (length(lambda) > nlev) 
            stop("the length of lambda is more than the nlevels of by")
        lambda <- if (length(lambda) != nlev) 
            rep(lambda, nlev)
        else lambda
        Index <- 1:length(yvar)
        BX <- FbyX(by.var, X)
        BD <- ExpandD(by.var, D)
        qrBX <- qr(sqrt(w) * BX, tol = .Machine$double.eps^0.8)
        BR <- qr.R(qrBX)
        BQ <- qr.Q(qrBX)
        BQy <- t(BQ) %*% (sqrt(w) * yvar)
        if (is.null(df[1]) && !is.null(lambda[1]) || !is.null(df[1]) &&
            !is.null(lambda[1])) {
            fit <- regpenByFactor(yvar, BX, w, by.var, lambda,
                BD)
            fv <- BX %*% fit$beta
            edf <- fit$edf
        }
        else if (is.null(df[1]) && is.null(lambda[1])) {
            lambda <- get(startLambdaName, envir = gamlss.env)
            switch(control$method, ML = {
                for (i in 1:nlev) {
                  II <- by.var == lev[i]
                  N <- sum(II * w != 0)
                  In <- Index[II]
                  qrX <- qr(sqrt(w[II]) * X[II, ], tol = .Machine$double.eps^0.8)
                  R <- qr.R(qrX)
                  Q <- qr.Q(qrX)
                  Qy <- t(Q) %*% (sqrt(w[II]) * yvar[II])
                  for (it in 1:50) {
                    fit[[i]] <- regpen(yvar[II], X[II, ], w[II], 
                      lambda[i], D)
                    vedf[i] <- fit[[i]]$edf
                    coefbeta[[i]] <- fit[[i]]$beta
                    lfv <- X[II, ] %*% fit[[i]]$beta
                    fv[In] <- lfv
                    gamma. <- D %*% as.vector(fit[[i]]$beta)
                    sig2 <- sum(w[II] * (y[II] - lfv)^2)/(N - 
                      fit[[i]]$edf)
                    tau2 <- sum(gamma.^2)/(fit[[i]]$edf - order)
                    lambda.old <- lambda[i]
                    lambda[i] <- sig2/tau2
                    if (lambda[i] < 1e-07) lambda[i] <- 1e-07
                    if (lambda[i] > 1e+07) lambda[i] <- 1e+07
                    if (abs(lambda[i] - lambda.old) < 1e-07 || 
                      lambda[i] > 1e+07) break
                  }
                }
                assign(startLambdaName, lambda, envir = gamlss.env)
                edf <- sum(vedf)
            }, GAIC = {
                lambda <- nlminb(lambda, fnGAICforFactor, lower = rep(1e-07, 
                  nlev), upper = rep(1e+07, nlev), k = control$k)$par
                fit <- regpenByFactor(yvar, BX, w, by.var, lambda, 
                  BD)
                fv <- fit$fv
                edf <- fit$edf
                coefbeta <- fit$beta
                assign(startLambdaName, lambda, envir = gamlss.env)
            }, GCV = {
                BX <- FbyX(by.var, X)
                BD <- ExpandD(by.var, D)
                QR <- qr(sqrt(w) * BX)
                wy <- sqrt(w) * y
                y.y <- sum(wy^2)
                Rinv <- solve(qr.R(QR))
                S <- t(BD) %*% BD
                UDU <- eigen(t(Rinv) %*% S %*% Rinv)
                yy <- t(UDU$vectors) %*% t(qr.Q(QR)) %*% wy
                lambda <- nlminb(lambda, fnGCVforFactor, lower = rep(1e-07, 
                  nlev), upper = rep(1e+07, nlev), k = control$k)$par
                fit <- regpenByFactor(yvar, BX, w, by.var, lambda, 
                  BD)
                fv <- fit$fv
                edf <- fit$edf
                coefbeta <- fit$beta
                assign(startLambdaName, lambda, envir = gamlss.env)
            })
        }
        else {
            lambda <- if (is.null(lambda))
                rep(0, nlev)
            for (i in 1:nlev) {
                edf1_df1 <- function(lambda) {
                  edf <- sum(1/(1 + lambda * UDU$values))
                  (edf - df[i])
                }
                II <- by.var == lev[i]
                In <- Index[II]
                QR <- qr(sqrt(w[II]) * X[II, ])
                Rmat <- qr.R(QR)
                svdR <- svd(Rmat)
                rankR <- sum(svdR$d > max(dim(Rmat)) * max(svdR$d) *
                  .Machine$double.eps^0.8)
                Rinv <- svdR$v[, 1:rankR, drop = FALSE] %*% diag(1/svdR$d[1:rankR],
                  rankR, rankR) %*% t(svdR$u[, 1:rankR, drop = FALSE])
                S <- t(D) %*% D
                UDU <- eigen(t(Rinv) %*% S %*% Rinv)
                lambda[i] <- if (sign(edf1_df1(0)) == sign(edf1_df1(1e+05))) 
                  1e+05
                else uniroot(edf1_df1, c(0, 1e+05))$root
                if (any(class(lambda[i]) %in% "try-error")) {
                  lambda[i] <- 1e+05
                }
            }
            fit <- regpenByFactor(yvar, BX, w, by.var, lambda, 
                BD)
            fv <- fit$fv
            edf <- fit$edf
            coefbeta <- fit$beta
            assign(startLambdaName, lambda, envir = gamlss.env)
        }
        BX <- FbyX(by.var, X)
        BD <- ExpandD(by.var, D)
        sqrtLambda <- sqrt(lambda[as.numeric(rownames(BD))])
        waug <- as.vector(c(w, rep(1, nlev * p2)))
        yaug <- as.vector(c(y, rep(0, nlev * p2)))
        xaug <- as.matrix(rbind(BX, sqrtLambda * BD))
        lev <- hat(sqrt(waug) * xaug, intercept = FALSE)[1:n]
        lev <- (lev - .hat.WX(w, rep(1, n)))
        var <- lev/w
        if (is.null(xeval)) {
            coefSmo <- list(coef = fit$beta, lambda = lambda, 
                edf = edf, sigb2 = tau2, sige2 = sig2, sigb = if (is.null(tau2)) NA else sqrt(tau2), 
                sige = if (is.null(sig2)) NA else sqrt(sig2), 
                x = x.orig, by = by.var, fv = fv, var = var, 
                is.Factor = is.Factor, method = control$method)
            class(coefSmo) <- "pvc"
            out <- list(fitted.values = fv, residuals = y - fv, 
                var = var, nl.df = edf - nlev + 1, lambda = lambda, 
                coefSmo = coefSmo)
        }
        else {
            ll <- dim(as.matrix(attr(x, "X")))[1]
            nx <- as.matrix(attr(x, "X"))[seq(length(y) + 1, 
                ll), , drop = FALSE]
            fac <- attr(x, "by")[seq(length(y) + 1, ll)]
            BX <- FbyX(fac, nx)
            if (!is.null(fit$beta) && is.numeric(fit$beta)) {
                longbeta <- as.vector(fit$beta)
            } else {
                longbeta <- as.vector(sapply(fit, function(l) l$beta))
            }
            pred <- drop(BX %*% longbeta)
            pred
        }
    }
}
