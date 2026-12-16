# Draft: Sections 3.2 and 4.2 (Dimensionality Reduction)

> **Draft for Mat to revise, drafted with Claude (Opus 5.5) on Dec 9, 2026.** Rewrite in your own voice before it goes
> into the report, and cover it in the report's AI statement. Every number below comes from
> `notebooks/har-baseline-dimreduction.ipynb` (run Dec 9, 2026) and its CSVs in `notebooks/results/`.
> Open items for you and Clayton are listed at the end.

---

## 3.2 Dimensionality Reduction

**Projection methods.** Two dimensionality reduction techniques are compared against the correlation pruning of
Section 3.1. Principal Component Analysis (PCA) is a linear projection onto the *k* orthogonal directions of greatest
variance; it is applied to standardized features, since the HAR features share a [-1, 1] range but not a common
variance (Section 2). Uniform Manifold Approximation and Projection (UMAP) is a nonlinear method that builds a
nearest-neighbor graph of the training windows and embeds it in *k* dimensions while preserving local neighborhoods
(`n_neighbors = 15`, `min_dist = 0.0`). Both reducers are fit on the training set only; test windows are mapped
with the fitted projection, so no information from the unseen subjects enters the reduction. UMAP is unsupervised
here, and its mapping of new points is approximate.

**Sweep design.** PCA is evaluated at *k* = 2, 5, 10, 20, 30, 50, 75, 100, 150 and 200 components, and UMAP at
*k* = 2, 5, 10, 20 and 50 dimensions. For direct comparison, correlation pruning is re-run in the same pipeline at
thresholds 0.98 to 0.70 (347 down to 107 features). At every size, the same three model families as Section 3.1 are
trained on the reduced data: logistic regression, an RBF-kernel support vector machine, and a random forest.

**Evaluation.** Each reduced model is scored by macro-F1 on the nine unseen test subjects and compared with the same
model on all 561 features using McNemar's exact test. Because the sweep makes 63 such comparisons, p-values are
also reported with a Holm correction across the whole sweep. Cross-validation is not repeated inside the sweep;
for the full-feature baselines it is grouped by subject (`StratifiedGroupKFold`), so that no volunteer contributes
windows to both a training and a validation fold. Ungrouped five-fold cross-validation overstates performance on
this dataset (0.986 macro-F1 for logistic regression, against 0.935 grouped and 0.955 on the test subjects),
because windows from the same person, which overlap by 50%, land on both sides of a split.

---

## 4.2 Dimensionality Reduction

**Variance structure.** On standardized training features, 63 principal components capture 90% of the variance,
102 capture 95%, and 179 capture 99%. The 561-feature space is therefore highly compressible in the variance
sense, consistent with the collinearity found in Section 4.1.

**PCA.** Variance retained does not translate directly into class separation (Figure 4). With 2 components, all three
models fall to a macro-F1 between 0.519 and 0.554; at 50 components, logistic regression and the SVM recover to 0.913
and 0.916; at 100 components, 0.933 and 0.938. Only one PCA configuration is statistically indistinguishable from
its full-feature model: the RBF SVM at 200 components (macro-F1 0.951 against 0.953, McNemar p = 0.096). Logistic
regression remains significantly worse at 200 components (0.945, p < 0.001), even after Holm correction. The random
forest responds worst to PCA and never recovers, reaching only 0.892 at 200 components against 0.925 on the raw
features. Tree ensembles split on one feature at a time, and PCA replaces the original, individually informative
features with rotated combinations of all of them.

**UMAP.** UMAP behaves in the opposite way. At very low dimension it far outperforms PCA: with 2 dimensions, the SVM and
random forest reach macro-F1 of 0.824 and 0.827, compared with 0.554 and 0.520 for two principal components.
However, UMAP plateaus early: the SVM and random forest stay between 0.86 and 0.87 from 5 to 50 dimensions, and
every UMAP configuration is significantly worse than its full-feature baseline. Logistic regression benefits least
from UMAP (0.591 at 2 dimensions), as the embedding separates activities into nonlinear clusters that a linear
boundary cannot divide. Two-dimensional embeddings of the test windows (Figure 5) show the difference. Both methods
separate moving from non-moving postures almost perfectly (99.8% agreement for a 15-nearest-neighbor classifier in
the 2-D space). Within those groups, UMAP isolates LAYING (92% of its windows recovered) and largely separates the
three walking activities, whereas in the PCA projection the three non-moving postures overlap heavily and WALKING
mixes with WALKING_DOWNSTAIRS. SITTING and STANDING overlap under both methods, mirroring the dominant error of the
full-feature models.

**Comparison with correlation pruning.** The comparison at matched size depends on the model. For the RBF SVM the two
methods reach the same macro-F1, but pruning is less often significantly different from the full model: at about 150
dimensions the pruned SVM (145 features, 0.946, p = 0.065) is indistinguishable from its baseline while the PCA SVM
(150 components, 0.946, p < 0.001) is not. For the random forest, pruning is far better (0.937 at 145 features
against 0.883 at 150 components). For logistic regression, PCA is slightly better at that size (0.945 against
0.932), although both are significantly worse than the full model. Table 1 lists
the smallest representation per method and model that is not significantly worse than the full feature set.

**Table 1.** Smallest representation not significantly worse than the full 561 features (McNemar, α = 0.05).

| Method              | Model               | Size | Test macro-F1 | Δ vs. full | McNemar p | Holm p |
|---------------------|---------------------|-----:|--------------:|-----------:|----------:|-------:|
| Correlation pruning | Logistic regression |  347 |         0.954 |     −0.001 |     0.864 |  1.000 |
| Correlation pruning | RBF SVM             |  145 |         0.946 |     −0.007 |     0.065 |  0.521 |
| Correlation pruning | Random forest       |  107 |         0.944 |     +0.019 |    <0.001 |  0.002 |
| PCA                 | RBF SVM             |  200 |         0.951 |     −0.003 |     0.096 |  0.521 |
| PCA                 | Logistic regression |    — |             — |          — |         — |      — |
| PCA                 | Random forest       |    — |             — |          — |         — |      — |
| UMAP                | all three models    |    — |             — |          — |         — |      — |

A dash means every size tested was significantly worse than the full feature set. The random forest's pruned model
is significantly *better* than its own baseline (+0.019), as in Section 4.1.

**Efficiency.** The practical difference between the methods is what a phone must still compute. Correlation pruning
removes features outright, so a pruned model never computes the 214 to 454 dropped features, including
FFT-based features that duplicate time-domain ones. PCA and UMAP, by contrast, still require all 561 features
before projecting them; they shrink only the classifier's input. Prediction cost also depends on the model more than
on the input size: logistic regression predicts 1,000 windows in about 1 to 8 ms at any size tested, while the RBF
SVM takes about 140 to 660 ms, driven by its number of support vectors. These timings come from a laptop, not a phone,
so only their relative sizes are meaningful.

---

## Notes for Mat (not report text)

- **Figures.** Figure 4 is `notebooks/figures/03_reduction_sweep.png`. Figure 5 currently exists only as interactive
  HTML (`05_embedding_pca.html`, `05_embedding_umap.html`); a static PNG still needs exporting for the PDF.
- **Model settings differ between 3.1 and 3.2.** Clayton's pruning (4.1) uses RandomForest(100 trees, max_depth=20)
  and SVC with default C=1; this notebook uses 300 trees and C=10. That is why the pruning numbers here differ
  slightly from 4.1 (e.g. random forest at 347 features: 0.941 here, 0.934 in 4.1). Pick one setting and use it in
  both sections, or say in 3.2 that the sweep re-runs pruning with the baseline settings.
- **UMAP timing is not comparable.** The `predict_ms_per_1k` for UMAP rows excludes the UMAP transform itself (it is
  computed once before timing), so it understates UMAP's real on-device cost. The Efficiency paragraph avoids quoting
  those numbers.
- **Holm changes three calls** that sit near p = 0.05: pruned logistic regression at 202 features (p = 0.005 →
  0.055), pruned random forest at 145 (better, p = 0.012 → 0.117) and pruned SVM at 107 (worse, p = 0.007 → 0.080).
  Table 1 uses the uncorrected test, matching Section 4.1; mention the correction in one sentence either way.
- **Raw-signal baseline (notebook section 4) did not run**, because the Kaggle CSVs have no raw inertial signals. It
  needs the UCI download if you want the "72 cheap statistics" comparison in the Discussion.
- **Report fixes outside these sections:** test set is 2,947 rows (report says 2,497); 4.1 has "r > 98" for r > 0.98.
