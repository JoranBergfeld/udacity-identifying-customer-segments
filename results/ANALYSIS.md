# Pipeline Configuration Analysis

I ran seven pipeline configurations to understand how parameter choices affect the customer segmentation results. I varied one parameter at a time against the baseline to isolate each effect.

## Configurations Tested

| # | Name | Change from baseline | Why test this |
|---|------|---------------------|---------------|
| 1 | Baseline | — | Default: col=0.20, row=10, PCA=25, K=10 |
| 2 | Relaxed col threshold | col_threshold=0.40 | Keeps ALTER_HH (34.8% missing) — does extra info help? |
| 3 | Strict col threshold | col_threshold=0.15 | Drops KKK, REGIOTYP, W_KEIT_KIND_HH — does removing noise help? |
| 4 | Strict row filter | row_threshold=5 | Keeps only very-complete rows — does cleaner data help? |
| 5 | Fewer PCA components | components=15 (71% var) | Aggressive dimensionality reduction — do I lose signal? |
| 6 | More PCA components | components=35 (91% var) | Preserve more variance — does extra detail help? |
| 7 | More clusters | K=15 | Finer segmentation — do I find more specific segments? |

## How parameters cascade through the pipeline

Understanding which parameters affect which pipeline stages matters because a change early in the pipeline (like column threshold) cascades through every downstream step.

```
column_threshold  -->  which columns survive  -->  feature count  -->  PCA variance curve  -->  cluster shapes
row_threshold     -->  which rows survive      -->  sample size    -->  cluster proportions
PCA components    -->  dimensionality for clustering  -->  cluster geometry
K (clusters)      -->  cluster granularity  -->  proportion differences
```

## Finding 1: The Segmentation Result is incredibly stable

The most striking finding is how little the core result changes across configurations. In all 10-cluster runs:

- **Overrepresentation magnitude**: +0.260 to +0.267 (range of 0.007)
- **Underrepresentation magnitude**: -0.097 to -0.099 (range of 0.002)

The cluster labels differ (cluster "4" in baseline vs cluster "9" in config 2 vs cluster "1" in config 3), but that's expected — K-Means assigns labels arbitrarily. The same group of people is being identified every time.

This stability tells me the customer/population difference is a real, strong signal in the data — not an artifact of any particular preprocessing choice. If the result were fragile, I'd see the overrepresentation magnitude swing wildly as I changed parameters. It doesn't.

## Finding 2: Column threshold changes the feature space, not the answer

### Config 2 — Relaxed threshold (0.40): keeps ALTER_HH

Keeping ALTER_HH (birthdate of head of household, 34.8% missing) adds one column, giving 65 features instead of 64.

- **Rows change slightly**: More NaNs per row means more rows exceed the row threshold. I go from 783,017 to 782,298 cleaned population rows (0.1% fewer).
- **PCA variance drops**: 25 components capture 83.7% instead of 84.2%. The extra column adds dimensionality without concentrating variance.
- **ALTER_HH appears in cluster interpretation**: It shows up at rank 3 in both the over- and underrepresented cluster feature lists, between MIN_GEBAEUDEJAHR and WOHNDAUER_2008.
- **Segmentation result**: +0.2617 overrepresentation — virtually identical to baseline (+0.2619).

ALTER_HH is correlated with existing age-related features (ALTERSKATEGORIE_GROB, JUGENDJAHRE_DECADE). Adding it provides redundant information. The 34.8% missing rate introduces imputation noise that slightly dilutes PCA variance. Net effect: negligible.

### Config 3 — Strict threshold (0.15): drops KKK, REGIOTYP, W_KEIT_KIND_HH

Dropping three additional columns reduces to 61 features.

- **Rows change slightly**: Fewer NaN-contributing columns means fewer rows exceed the threshold. I go from 783,017 to 783,828 (+0.1%).
- **PCA variance increases**: 25 components capture 85.2% instead of 84.2%. Fewer columns means the same components explain a larger share.
- **Lost features**: KKK (purchasing power), REGIOTYP (neighborhood typology), and W_KEIT_KIND_HH (likelihood of children) are no longer available for cluster interpretation.
- **Segmentation result**: +0.2599 overrepresentation — nearly identical to baseline.

KKK and REGIOTYP carry geographic/economic information that is partially captured by other features (CAMEO_INTL_WEALTH, HH_EINKOMMEN_SCORE, ORTSGR_KLS9). Losing them doesn't materially change the clustering. However, their loss does reduce interpretability — I can no longer say anything specific about purchasing power or neighborhood type for each cluster.

### Takeaway on column threshold

The 0.20 threshold sits in a natural gap in the missing-proportion distribution (between 34.8% for ALTER_HH and 17.7% for KKK/REGIOTYP). This gap means the threshold is not a knife-edge decision. Anywhere between 0.15 and 0.40 produces functionally identical segmentation.

## Finding 3: Stricter row filtering amplifies the signal

Config 4 (row_threshold=5) is the most aggressive row filter, dropping 144,125 population rows (vs 108,204 in baseline) and 57,003 customer rows (vs 51,947 in baseline). Only rows with 5 or fewer missing values survive.

- **Stronger overrepresentation**: +0.2674 vs +0.2619 baseline (+2.1%)
- **Stronger underrepresentation**: -0.0989 vs -0.0972 baseline (+1.7%)
- **Same feature profiles**: The over/underrepresented clusters have the same top features in the same order.

Rows with many missing values are ambiguous — their imputed values are guesses that pull them toward the population median. These "blurred" rows dilute cluster boundaries. Removing them leaves behind cleaner data where real demographic patterns are more pronounced.

The trade-off is that I discard 36,000 more rows (5% of the original data). If the high-missing rows were systematically different from the low-missing rows (which Step 1.1.3 in the notebook investigates via distribution comparisons), this could introduce selection bias. The signal amplification suggests the removed rows were mostly noise, not a distinct demographic subgroup — but this should be verified in the notebook's discussion.

## Finding 4: PCA component count barely matters in this range

### Config 5 — 15 components (71% variance)

Retaining only 71% of variance means discarding 29% of the information. Yet the overrepresentation is +0.2656 — within 1.4% of baseline.

The customer/population difference is captured by the top principal components. Components 1-3 alone explain 40% of variance and encode the rural/urban, age/generation, and gender dimensions that distinguish the customer base. Components 16-25 add diminishing fine-grained detail that doesn't change which people cluster together.

### Config 6 — 35 components (91% variance)

Retaining 91% of variance adds 10 more components of fine detail. Overrepresentation is +0.2616 — within 0.1% of baseline.

The additional components capture high-frequency variation (small correlations between specific features) that adds dimensionality without sharpening cluster boundaries. K-Means in higher dimensions suffers from the curse of dimensionality: distances become more uniform, making clusters less distinct. The extra variance is real but not clusterable.

### Takeaway on PCA components

Anywhere between 15 and 35 components produces functionally identical segmentation for this dataset. The 25-component choice (84.2% variance) is safely in the middle. Going below ~10 components (62% variance) would likely start degrading results, but I didn't test that.

## Finding 5: More Clusters Split the Signal, They Don't Improve It

Config 7 (K=15) produces 15 clusters instead of 10.

- **Peak overrepresentation drops**: +0.2464 vs +0.2619 (6% lower)
- **Peak underrepresentation weakens**: -0.0714 vs -0.0972 (27% weaker)
- **More clusters are "neutral"**: Clusters 4, 12, and 14 have differences near zero (+0.001 to +0.015), meaning they look roughly the same in both populations.
- **Underrepresented signal fragments**: Instead of one strongly underrepresented cluster, the signal spreads across clusters 1 (-0.067), 8 (-0.071), 13 (-0.064), 11 (-0.061), and 7 (-0.055).

With K=10, one large overrepresented cluster captures the full target audience (~34% of customers). With K=15, that cluster gets subdivided into a dominant segment (~25%) and smaller splinter segments. The largest piece is still clearly overrepresented, but some of the customer base "leaks" into adjacent clusters that also contain non-customers, diluting the per-cluster signal.

The underrepresentation is even more affected because the non-target audience is inherently more diverse (they are "everyone who is not the target"). More clusters split this diverse group into fragments, none of which is as strongly underrepresented as the single K=10 cluster.

If the goal were to find sub-segments within the target audience (e.g., distinguishing young urban customers from older suburban customers), more clusters would help. For the simpler question "who is overrepresented?", fewer clusters produce a cleaner answer.

### Takeaway on cluster count

K=10 produces clearer, more actionable segments for the mail-order targeting use case. K=15 adds granularity but dilutes the signal. The "right" K depends on the business question.

## The Consistent Customer Profile

Across all 7 configurations, the overrepresented cluster (target audience) has the same demographic profile:

| Feature | Direction | Meaning |
|---------|-----------|---------|
| MIN_GEBAEUDEJAHR | ~1993 | Newer buildings |
| KBA13_ANZAHL_PKW | ~687 | More cars in the area |
| WOHNDAUER_2008 | ~8.5 | Long-term residents (7-10 years) |
| SEMIO_VERT | ~6.2 | Low dreamful/sensual affinity (scale is inverted: 1=high, 7=low) |
| SEMIO_LUST | ~5.3 | Low sensual-mindedness |
| ORTSGR_KLS9 | ~5.3 | Mid-size community (20K-50K inhabitants) |
| SEMIO_SOZ | ~5.3 | Low social-mindedness |
| SEMIO_KULT | ~4.9 | Average cultural-mindedness |
| SEMIO_FAM | ~4.8 | Average family-mindedness |
| FINANZ_MINIMALIST | ~4.8 | Low financial minimalism (= some financial interest) |

And the underrepresented cluster (non-target) is:

| Feature | Direction | Meaning |
|---------|-----------|---------|
| KBA13_ANZAHL_PKW | ~519 | Fewer cars in the area |
| ANZ_HAUSHALTE_AKTIV | ~15 | Many households in building (urban apartments) |
| SEMIO_PFLICHT | ~6.2 | Low dutifulness |
| SEMIO_KAEM | ~6.1 | Low combative attitude |
| SEMIO_DOM | ~6.1 | Low dominance |
| SEMIO_RAT | ~6.1 | Low rationality |
| HH_EINKOMMEN_SCORE | ~5.6 | Lower household income |

Note: The SEMIO personality features use an inverted scale where 1 = highest affinity and 7 = lowest affinity. So the "target audience" scoring ~5-6 on SEMIO_VERT/LUST/SOZ means they have *low* affinity for these traits, while scoring ~4.8 on FINANZ_MINIMALIST means *low* financial minimalism (i.e., they have some financial engagement).

## Summary Table

| Config | Pop Rows | Features | PCA Var | Over-rep | Under-rep |
|--------|----------|----------|---------|----------|-----------|
| 1. Baseline | 783,017 | 64 | 84.2% | +0.2619 | -0.0972 |
| 2. col=0.40 | 782,298 | 65 | 83.7% | +0.2617 | -0.0984 |
| 3. col=0.15 | 783,828 | 61 | 85.2% | +0.2599 | -0.0969 |
| 4. row=5 | 747,096 | 64 | 84.2% | **+0.2674** | **-0.0989** |
| 5. PCA=15 | 783,017 | 64 | 71.0% | +0.2656 | -0.0974 |
| 6. PCA=35 | 783,017 | 64 | 91.3% | +0.2616 | -0.0971 |
| 7. K=15 | 783,017 | 64 | 84.2% | +0.2464 | -0.0714 |

The baseline defaults are well-chosen. No parameter variation materially changes the answer. The customer segment signal is robust.
