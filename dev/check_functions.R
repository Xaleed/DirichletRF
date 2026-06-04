setwd("C:\\Users\\29827094\\Documents\\GitHub\\DirichletRF")  # Set working directory to package root

getwd()  # Verify path
library(Rcpp)

remove.packages("DirichletRF")
.rs.restartR()  # Restart R session to clear loaded package

# 1. Replace the files
# - copy new dirichlet_forest.cpp  →  your_package/src/dirichlet_forest.cpp
# - copy new dirichlet_forest.R    →  your_package/R/dirichlet_forest.R

# 2. From inside your package directory
devtools::document()   # updates NAMESPACE and Rd files for the new importance() method

devtools::install()    # recompiles C++ and installs







library(DirichletRF)

# ── Setup ────────────────────────────────────────────────────────────────────
set.seed(42)
n <- 150; p <- 5; k <- 3

X <- matrix(rnorm(n * p), n, p)
colnames(X) <- paste0("X", 1:p)

# X1 and X2 are informative
alpha_mat <- cbind(
  2 + 3 * (X[, 1] > 0),
  3 + 3 * (X[, 2] > 0),
  rep(4, n)
)
G <- matrix(rgamma(n * k, shape = as.vector(t(alpha_mat))), n, k, byrow = TRUE)
Y <- G / rowSums(G)

Xtest <- matrix(rnorm(10 * p), 10, p)
colnames(Xtest) <- paste0("X", 1:p)

# ── 1. Basic forest (parallel, no OOB) ───────────────────────────────────────
cat("\n--- 1. Basic forest (parallel) ---\n")
forest <- DirichletRF(X, Y, num.trees = 50, num.cores = -1)
print(forest)

# ── 2. predict() ─────────────────────────────────────────────────────────────
cat("\n--- 2. predict() ---\n")
pred <- predict(forest, Xtest)
stopifnot(nrow(pred$mean_predictions) == 10, ncol(pred$mean_predictions) == k)
cat("mean_predictions (first 3 rows):\n"); print(head(pred$mean_predictions, 3))
cat("alpha_predictions (first 3 rows):\n"); print(head(pred$alpha_predictions, 3))

# ── 3. importance() ──────────────────────────────────────────────────────────
cat("\n--- 3. importance() ---\n")
imp <- importance(forest)
print(imp)
stopifnot(nrow(imp) == p)

# ── 4. OOB forest (bootstrap) ────────────────────────────────────────────────
cat("\n--- 4. OOB forest (bootstrap, parallel) ---\n")
forest_oob <- DirichletRF(X, Y, num.trees = 50, num.cores = -1,
                          replace = TRUE, sample.fraction = 1.0,
                          compute.oob = TRUE)
cat("OOB MSE:", forest_oob$oob$mse, "\n")
stopifnot(!is.na(forest_oob$oob$mse))
cat("OOB predictions (first 3 rows):\n"); print(head(forest_oob$oob$predictions, 3))

# ── 5. OOB forest (subsampling) ───────────────────────────────────────────────
cat("\n--- 5. OOB forest (subsampling, parallel) ---\n")
forest_sub <- DirichletRF(X, Y, num.trees = 50, num.cores = -1,
                          replace = FALSE, sample.fraction = 0.632,
                          compute.oob = TRUE)
cat("OOB MSE (subsampling):", forest_sub$oob$mse, "\n")

# ── 6. permutation_importance() ───────────────────────────────────────────────
cat("\n--- 6. permutation_importance() ---\n")
perm_imp <- permutation_importance(forest_oob, X, loss = "aitchison",
                                   num.permutations = 3L, seed = 42L)
print(perm_imp)
stopifnot(nrow(perm_imp) == p)

# ── 7. Distributional forest + predict_weights() ─────────────────────────────
cat("\n--- 7. Distributional forest + predict_weights() ---\n")
forest_dist <- DirichletRF(X, Y, num.trees = 50, num.cores = -1,
                           distributional = TRUE)
W <- predict_weights(forest_dist, Xtest)
stopifnot(nrow(W) == 10, ncol(W) == n)
stopifnot(all(abs(rowSums(W) - 1) < 1e-6))
cat("Weight matrix dims:", dim(W), "\n")
cat("Row sums (should be 1):", round(rowSums(W), 4), "\n")

# Weighted conditional mean
Y_hat <- W %*% Y
cat("Weighted conditional mean (first 3 rows):\n"); print(head(Y_hat, 3))

# ── 8. sample_conditional() ───────────────────────────────────────────────────
cat("\n--- 8. sample_conditional() ---\n")
draws <- sample_conditional(forest_dist, x_new = Xtest[1, ], size = 200L)
stopifnot(nrow(draws) == 200, ncol(draws) == k)
stopifnot(all(abs(rowSums(draws) - 1) < 1e-6))
cat("Conditional mean from draws:\n"); print(colMeans(draws))

# ── 9. OOB weight matrix (distributional + OOB) ───────────────────────────────
cat("\n--- 9. OOB weight matrix ---\n")
forest_full <- DirichletRF(X, Y, num.trees = 50, num.cores = -1,
                           distributional = TRUE, replace = TRUE,
                           sample.fraction = 1.0, compute.oob = TRUE)
W_oob <- forest_full$oob$weights
stopifnot(!is.null(W_oob), nrow(W_oob) == n, ncol(W_oob) == n)
cat("OOB weight matrix dims:", dim(W_oob), "\n")

cat("\n=== All checks passed ===\n")

