# Assignment 1: User Authentication using Biometric Features

## Implementation Overview

This project evaluates the performance of a biometric system given a dataset of 100 users, each with 10 biometric feature vectors (144 features per vector). As per the assignment specifications, the first 5 samples are used for enrollment (training) and the remaining 5 samples are used for testing.

The `main.py` script performs the following steps:
1. **Enrollment**: Calculates a single representative template per user by averaging the 5 enrollment feature vectors.
2. **Evaluation Setup**: Generates genuine and imposter testing comparisons. There are 500 test samples (5 per user × 100 users) and 100 templates, leading to:
   - 500 Genuine Comparisons (test sample compared against its true user's template).
   - 49,500 Imposter Comparisons (test sample compared against all other templates).
3. **Distance Metrics**: Two distance metrics are implemented to compute match scores:
   - Euclidean Distance
   - Cosine Similarity (using `1 - scipy.spatial.distance.cosine` to calculate similarity).

## Metrics Computed & Plots Generated

The code evaluates the biometric system and generates separate plots for each requirement:
- **A. Genuine Distribution** & **B. Imposter Distribution**: Generated as overlapping histograms for Euclidean and Cosine distances (`euclidean_distribution.png`, `cosine_distribution.png`).
- **C. FAR Plot** & **D. FRR Plot**: Plotted across a continuum of thresholds (`euclidean_far_frr.png`, `cosine_far_frr.png`).
- **E. Receiver Operating Characteristics (ROC)**: Plotted as True Acceptance Rate (TAR) vs. False Acceptance Rate (FAR) on a logarithmic scale (`euclidean_roc.png`, `cosine_roc.png`).
- **F. Equal Error Rate (EER) and Decidability Index (d')**: The metrics are printed to standard output upon running the script. EER is found by minimizing the absolute difference between FAR and FRR across thresholds. The Decidability Index ($d'$) is computed based on the difference in means of the distributions relative to their standard deviations.

## Conclusion

Based on the computed values for this dataset:
- **Cosine Similarity** yields a higher Decidability Index and a lower Equal Error Rate compared to Euclidean Distance.
- A higher decidability index means the system using Cosine Similarity separates the genuine and imposter distributions much better, resulting in fewer classification errors.
- **Therefore, Cosine Similarity performs the best as the matching distance criteria.**
