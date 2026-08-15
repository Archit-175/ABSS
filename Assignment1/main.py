import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import euclidean, cosine

# 1. Load the data
print("Loading biometric data...")
# The data has 144 features (rows) and 1000 samples (columns). We transpose (.T) so rows are samples.
with open('biomet_data.csv', 'r') as f:
    raw_data = np.array(f.read().split(), dtype=float)
data = raw_data.reshape(144, 1000).T 

num_users = 100
samples_per_user = 10
train_samples_per_user = 5
test_samples_per_user = 5
num_features = 144

# 2. Split data and create templates
templates = []
test_samples = []

print("\n[STEP 2] Creating user templates...")
print("  Formula: Template = (1/N) x sum(x_i)  where N=5 training samples per user")
for i in range(num_users):
    # Extract the 10 samples for the current user
    user_samples = data[i * samples_per_user : (i + 1) * samples_per_user]
    
    # The first 5 are for enrollment (training)
    user_train = user_samples[:train_samples_per_user]
    # The last 5 are for testing
    user_test = user_samples[train_samples_per_user:]
    
    # Average the 5 training samples to create a single template for this user
    # Formula: Template = (1/N) * Σ xᵢ  where N = 5 (mean of all training vectors)
    user_template = np.mean(user_train, axis=0)
    
    templates.append(user_template)
    test_samples.extend(user_test)

templates = np.array(templates)      # Shape will be (100, 144)
test_samples = np.array(test_samples) # Shape will be (500, 144)

print(f"Created {templates.shape[0]} templates.")
print(f"Collected {test_samples.shape[0]} test samples.")

print("\n[STEP 3] Calculating matching distances...")
print("  Euclidean Formula : d(x,y) = sqrt( sum( (x_i - y_i)^2 ) )  --> Accept if d <= threshold")
print("  Cosine Formula    : s(x,y) = (x . y) / (||x|| * ||y||)     --> Accept if s >= threshold")
euc_genuine = []
euc_imposter = []
cos_genuine = []
cos_imposter = []

# test_samples has shape (500, 144)
# templates has shape (100, 144)
# True user for test sample `i` is `i // test_samples_per_user`
for i, test_sample in enumerate(test_samples):
    true_user = i // test_samples_per_user
    
    for j, template in enumerate(templates):
        template_user = j
        
        # Formula: d(x,y) = sqrt( Σ (xᵢ - yᵢ)² )  — straight-line distance in 144-D space
        # Accept if d <= threshold (lower distance = more similar)
        d_euc = euclidean(test_sample, template)
        
        # Formula: s(x,y) = (x · y) / (||x|| * ||y||)  — cosine of angle between vectors
        # scipy cosine() returns cosine DISTANCE = 1 - similarity, so we subtract from 1
        # Accept if s >= threshold (higher similarity = more similar, max = 1.0)
        s_cos = 1 - cosine(test_sample, template)
        
        if true_user == template_user:
            euc_genuine.append(d_euc)
            cos_genuine.append(s_cos)
        else:
            euc_imposter.append(d_euc)
            cos_imposter.append(s_cos)

euc_genuine = np.array(euc_genuine)
euc_imposter = np.array(euc_imposter)
cos_genuine = np.array(cos_genuine)
cos_imposter = np.array(cos_imposter)

print(f"Genuine comparisons: {len(euc_genuine)}")
print(f"Imposter comparisons: {len(euc_imposter)}")

def calculate_metrics(genuine_scores, imposter_scores, thresholds, metric_type="distance"):
    far = []
    frr = []
    
    for t in thresholds:
        if metric_type == "distance":
            # Accept if distance <= threshold (lower = more similar)
            false_accepts = np.sum(imposter_scores <= t)  # imposters wrongly accepted
            false_rejects = np.sum(genuine_scores > t)    # genuines wrongly rejected
        else:
            # Accept if similarity >= threshold (higher = more similar)
            false_accepts = np.sum(imposter_scores >= t)  # imposters wrongly accepted
            false_rejects = np.sum(genuine_scores < t)    # genuines wrongly rejected
        
        # Formula: FAR(t) = false_accepts / total_imposter_comparisons
        far.append(false_accepts / len(imposter_scores))
        # Formula: FRR(t) = false_rejects / total_genuine_comparisons
        frr.append(false_rejects / len(genuine_scores))
        
    return np.array(far), np.array(frr)

def calculate_d_prime(genuine_scores, imposter_scores):
    # Formula: d' = |μ_genuine - μ_imposter| / sqrt( (σ²_genuine + σ²_imposter) / 2 )
    # Higher d' = better separation between genuine and imposter distributions
    mu_g, sigma_g = np.mean(genuine_scores), np.std(genuine_scores)
    mu_i, sigma_i = np.mean(imposter_scores), np.std(imposter_scores)
    
    d_prime = np.abs(mu_g - mu_i) / np.sqrt((sigma_g**2 + sigma_i**2) / 2)
    return d_prime

def find_eer(far, frr, thresholds):
    # EER is the threshold where FAR == FRR (both errors are equal)
    # Formula: EER ≈ (FAR[t*] + FRR[t*]) / 2  where t* = argmin|FAR - FRR|
    diff = np.abs(far - frr)
    min_idx = np.argmin(diff)
    eer = (far[min_idx] + frr[min_idx]) / 2
    return eer, thresholds[min_idx]

# Define thresholds
euc_min, euc_max = min(np.min(euc_genuine), np.min(euc_imposter)), max(np.max(euc_genuine), np.max(euc_imposter))
euc_thresholds = np.linspace(euc_min, euc_max, 1000)

cos_min, cos_max = min(np.min(cos_genuine), np.min(cos_imposter)), max(np.max(cos_genuine), np.max(cos_imposter))
cos_thresholds = np.linspace(cos_min, cos_max, 1000)

print("\n[STEP 4] Calculating FAR and FRR across all thresholds...")
print("  FAR(t) = (imposters accepted at t)  / total imposter comparisons")
print("  FRR(t) = (genuines  rejected at t)  / total genuine  comparisons")
euc_far, euc_frr = calculate_metrics(euc_genuine, euc_imposter, euc_thresholds, metric_type="distance")
cos_far, cos_frr = calculate_metrics(cos_genuine, cos_imposter, cos_thresholds, metric_type="similarity")

euc_eer, euc_eer_thresh = find_eer(euc_far, euc_frr, euc_thresholds)
cos_eer, cos_eer_thresh = find_eer(cos_far, cos_frr, cos_thresholds)

euc_d_prime = calculate_d_prime(euc_genuine, euc_imposter)
cos_d_prime = calculate_d_prime(cos_genuine, cos_imposter)

print("\n[STEP 5] Computing EER and Decidability Index...")
print("  EER Formula : EER = (FAR[t*] + FRR[t*]) / 2   where t* = argmin|FAR - FRR|")
print("  d'  Formula : d'  = |mean_genuine - mean_imposter| / sqrt( (std_genuine^2 + std_imposter^2) / 2 )")

print("\n" + "="*50)
print("  RESULTS SUMMARY")
print("="*50)
print("\n--- Euclidean Distance ---")
print(f"  EER                  : {euc_eer:.4f}  ({euc_eer*100:.2f}%)")
print(f"  EER Threshold        : {euc_eer_thresh:.4f}")
print(f"  Decidability Index d': {euc_d_prime:.4f}")

print("\n--- Cosine Similarity ---")
print(f"  EER                  : {cos_eer:.4f}  ({cos_eer*100:.2f}%)")
print(f"  EER Threshold        : {cos_eer_thresh:.4f}")
print(f"  Decidability Index d': {cos_d_prime:.4f}")

print("\n--- Conclusion ---")
if cos_eer < euc_eer and cos_d_prime > euc_d_prime:
    print("  Cosine Similarity is BETTER: lower EER and higher d'")
else:
    print("  Euclidean Distance is BETTER: lower EER and higher d'")

print("\nGenerating combined plot...")

fig, axes = plt.subplots(2, 4, figsize=(24, 10))
fig.suptitle("Biometric System Evaluation", fontsize=16, fontweight='bold')

sort_idx_euc = np.argsort(euc_far)
sort_idx_cos = np.argsort(cos_far)

# ── Row 1: Euclidean Distance ─────────────────────────────────────────────────

# (A) Euclidean Distribution
axes[0, 0].hist(euc_genuine, bins=50, alpha=0.5, color='g', label='Genuine', density=True)
axes[0, 0].hist(euc_imposter, bins=50, alpha=0.5, color='r', label='Imposter', density=True)
axes[0, 0].set_title("Euclidean Dist Distributions")
axes[0, 0].set_xlabel("Distance")
axes[0, 0].set_ylabel("Frequency")
axes[0, 0].legend()

# (B) Euclidean FAR & FRR
axes[0, 1].plot(euc_thresholds, euc_far, 'r', label='FAR')
axes[0, 1].plot(euc_thresholds, euc_frr, 'b', label='FRR')
axes[0, 1].set_title("FAR and FRR (Euclidean)")
axes[0, 1].set_xlabel("Threshold")
axes[0, 1].set_ylabel("Error Rate")
axes[0, 1].legend()

# (C) Euclidean ROC — Linear scale
axes[0, 2].plot(euc_far[sort_idx_euc], (1 - euc_frr)[sort_idx_euc], 'b', linewidth=2, label='ROC')
axes[0, 2].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (EER line)')
axes[0, 2].scatter([euc_eer], [1 - euc_eer], color='red', zorder=5, label=f'EER={euc_eer*100:.1f}%')
axes[0, 2].set_title("ROC Curve – Linear (Euclidean)")
axes[0, 2].set_xlabel("False Acceptance Rate (FAR)")
axes[0, 2].set_ylabel("True Acceptance Rate (TAR = 1-FRR)")
axes[0, 2].set_xlim([0, 1])
axes[0, 2].set_ylim([0, 1])
axes[0, 2].legend(fontsize=8)
axes[0, 2].grid(True)

# (D) Euclidean ROC — Log scale
axes[0, 3].plot(euc_far[sort_idx_euc], (1 - euc_frr)[sort_idx_euc], 'b', linewidth=2, label='ROC')
axes[0, 3].scatter([euc_eer], [1 - euc_eer], color='red', zorder=5, label=f'EER={euc_eer*100:.1f}%')
axes[0, 3].set_title("ROC Curve – Log Scale (Euclidean)")
axes[0, 3].set_xlabel("False Acceptance Rate (FAR) [log]")
axes[0, 3].set_ylabel("True Acceptance Rate (TAR = 1-FRR)")
axes[0, 3].set_xscale("log")
axes[0, 3].legend(fontsize=8)
axes[0, 3].grid(True, which='both')

# ── Row 2: Cosine Similarity ──────────────────────────────────────────────────

# (E) Cosine Distribution
axes[1, 0].hist(cos_genuine, bins=50, alpha=0.5, color='g', label='Genuine', density=True)
axes[1, 0].hist(cos_imposter, bins=50, alpha=0.5, color='r', label='Imposter', density=True)
axes[1, 0].set_title("Cosine Sim Distributions")
axes[1, 0].set_xlabel("Similarity")
axes[1, 0].set_ylabel("Frequency")
axes[1, 0].legend()

# (F) Cosine FAR & FRR
axes[1, 1].plot(cos_thresholds, cos_far, 'r', label='FAR')
axes[1, 1].plot(cos_thresholds, cos_frr, 'b', label='FRR')
axes[1, 1].set_title("FAR and FRR (Cosine)")
axes[1, 1].set_xlabel("Threshold")
axes[1, 1].set_ylabel("Error Rate")
axes[1, 1].legend()

# (G) Cosine ROC — Linear scale
axes[1, 2].plot(cos_far[sort_idx_cos], (1 - cos_frr)[sort_idx_cos], 'b', linewidth=2, label='ROC')
axes[1, 2].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (EER line)')
axes[1, 2].scatter([cos_eer], [1 - cos_eer], color='red', zorder=5, label=f'EER={cos_eer*100:.1f}%')
axes[1, 2].set_title("ROC Curve – Linear (Cosine)")
axes[1, 2].set_xlabel("False Acceptance Rate (FAR)")
axes[1, 2].set_ylabel("True Acceptance Rate (TAR = 1-FRR)")
axes[1, 2].set_xlim([0, 1])
axes[1, 2].set_ylim([0, 1])
axes[1, 2].legend(fontsize=8)
axes[1, 2].grid(True)

# (H) Cosine ROC — Log scale
axes[1, 3].plot(cos_far[sort_idx_cos], (1 - cos_frr)[sort_idx_cos], 'b', linewidth=2, label='ROC')
axes[1, 3].scatter([cos_eer], [1 - cos_eer], color='red', zorder=5, label=f'EER={cos_eer*100:.1f}%')
axes[1, 3].set_title("ROC Curve – Log Scale (Cosine)")
axes[1, 3].set_xlabel("False Acceptance Rate (FAR) [log]")
axes[1, 3].set_ylabel("True Acceptance Rate (TAR = 1-FRR)")
axes[1, 3].set_xscale("log")
axes[1, 3].legend(fontsize=8)
axes[1, 3].grid(True, which='both')

plt.tight_layout()
plt.savefig("biometric_evaluation_plots.png", dpi=150)
plt.close()

print("Saved combined plot: biometric_evaluation_plots.png")


