# ── Importance comparison: Gain, Split Count, Permutation ─────────────────────
# Assumes DirichletRF and simulate_dirichlet_data are already defined/loaded.

library(ggplot2)
library(dplyr)
library(tidyr)




# Function to simulate Dirichlet-distributed data
simulate_dirichlet_data <- function(n_samples, n_features = 10, n_categories = 3, seed) {
  set.seed(seed)
  
  # Initialize feature matrix
  X <- matrix(0, nrow = n_samples, ncol = n_features)
  colnames(X) <- paste0("X", 1:n_features)
  
  # Generate categorical and continuous features
  for (col in 1:n_features) {
    X[, col] <- sample(1:5, n_samples, replace = TRUE)  # Categorical features
  }
  X[, 1] <- runif(n_samples)  # Continuous feature
  X[, 2] <- runif(n_samples)
  X[, 3] <- runif(n_samples)
  
  # Initialize alpha matrix
  alpha <- matrix(0, nrow = n_samples, ncol = n_categories)
  
  # Function to assign values based on quantiles
  assign_based_on_quantile <- function(x, quantiles = c(0.3, 0.6, 0.8), values = c(2, 3, 4)) {
    q <- quantile(x, probs = quantiles)
    result <- rep(1, length(x))
    result[x < q[1]] <- values[1]
    result[x >= q[1] & x < q[2]] <- values[2]
    result[x >= q[2] & x <= q[3]] <- values[3]
    return(result)
  }
  
  # Assign alpha values based on transformations of X
  alpha[, 1] <- assign_based_on_quantile(2 + 2 * sin(X[, 1]) + X[, 2]^3)
  alpha[, 2] <- assign_based_on_quantile(1 + 2.5 * exp(X[, 3]) + X[, 1]^2)
  alpha[, 3] <- assign_based_on_quantile(1 + (1 + X[, 2])^2 + X[, 3]^4)
  
  # Function to generate Dirichlet-like samples
  dirichlet_like_sample <- function(alpha_row) {
    samples <- sapply(alpha_row, function(a) max(0.001, rnorm(1, mean = max(0.1, a), sd = 0.5)))
    return(samples / sum(samples))
  }
  
  # Generate Y values
  Y <- t(apply(alpha, 1, dirichlet_like_sample))
  
  return(list(X = X, Y = Y, alpha = alpha))
}



# ── 1. Simulate data ───────────────────────────────────────────────────────────
dat <- simulate_dirichlet_data(n_samples = 500, n_features = 10,
                               n_categories = 3, seed = 42)
X <- dat$X
Y <- dat$Y

# ── 2. Fit forest ──────────────────────────────────────────────────────────────
forest <- DirichletRF(
  X               = X,
  Y               = Y,
  num.trees       = 500,
  num.cores       = -1,
  replace         = TRUE,
  sample.fraction = 0.70,
  compute.oob     = TRUE,
  est.method      = "mom"
)

# ── 3. Extract importance measures ────────────────────────────────────────────
imp_gain <- importance(forest)
imp_perm <- permutation_importance(
  forest, X,
  loss             = "aitchison",
  num.permutations = 10,
  seed             = 42L
)


# ──4. Importance plots (separate, natural scales) ────────────────────────────────
imp_all <- imp_gain %>%
  left_join(imp_perm %>% select(feature, importance, importance_scaled), by = "feature") %>%
  mutate(feature = factor(feature, levels = rev(imp_gain$feature)))

p_gain <- ggplot(imp_all, aes(x = gain_normalised, y = feature)) +
  geom_col(fill = "#534AB7", width = 0.6) +
  labs(title = "Gain (normalised)", x = NULL, y = NULL) +
  theme_minimal(base_size = 12) +
  theme(panel.grid.major.y = element_blank(),
        panel.grid.minor   = element_blank())

p_count <- ggplot(imp_all, aes(x = count, y = feature)) +
  geom_col(fill = "#1D9E75", width = 0.6) +
  labs(title = "Split count", x = NULL, y = NULL) +
  theme_minimal(base_size = 12) +
  theme(panel.grid.major.y = element_blank(),
        panel.grid.minor   = element_blank())

p_perm <- ggplot(imp_all, aes(x = importance, y = feature,
                              fill = importance > 0)) +
  geom_col(width = 0.6) +
  scale_fill_manual(values = c("TRUE" = "#D85A30", "FALSE" = "#B4B2A9"),
                    guide = "none") +
  geom_vline(xintercept = 0, linewidth = 0.4, linetype = "dashed") +
  labs(title = "Permutation importance (Aitchison)", x = NULL, y = NULL) +
  theme_minimal(base_size = 12) +
  theme(panel.grid.major.y = element_blank(),
        panel.grid.minor   = element_blank())

library(patchwork)
p_gain + p_count + p_perm +
  plot_annotation(title = "Feature importance — Dirichlet Random Forest")

