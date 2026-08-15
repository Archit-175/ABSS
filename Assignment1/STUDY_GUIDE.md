# Biometric System Evaluation: Study Guide & Explanations

This guide is to help you prepare for your evaluation and viva. It explains all the steps we took in the code, showing the exact python code for each step, and defines the key terminologies.

## The Overall Goal
The goal of this assignment is to take biometric data, train a system to recognize users, and then mathematically evaluate how good that system is at accepting the right people (genuines) and rejecting the wrong people (imposters).

## Key Terminologies to Know
- **Feature Vector**: A list of numbers representing a biometric trait (e.g., the 144 numbers in our dataset).
- **Template**: The mathematical average of a user's enrollment samples. It's their registered identity.
- **Genuine Attempt**: When a user tries to authenticate as themselves.
- **Imposter Attempt**: When a user tries to authenticate as someone else.
- **Threshold**: The cutoff score. For Euclidean distance, if the score is *below* the threshold, you grant access. If it's *above*, you deny access.
- **FAR (False Acceptance Rate)**: The percentage of imposter attempts that mistakenly got accepted. (Security risk).
- **FRR (False Rejection Rate)**: The percentage of genuine attempts that mistakenly got rejected. (User annoyance).
- **ROC Curve (Receiver Operating Characteristics)**: A plot showing the trade-off between FAR and TAR (True Acceptance Rate, which is 1 - FRR). A curve hugging the top-left corner is best.
- **EER (Equal Error Rate)**: The point where FAR exactly equals FRR. It's a single number used to compare systems. **Lower EER is better.**
- **Decidability Index (d')**: A measure of how well separated the genuine curve and imposter curve are. If they overlap a lot, d' is small. If they are far apart, d' is large. **Higher d' is better.**

## Code Walkthrough & Explanations

Here is a step-by-step explanation of the `main.py` code.

### 1. Loading the Data
```python
# The data has 144 features (rows) and 1000 samples (columns). We transpose (.T) so rows are samples.
with open('biomet_data.csv', 'r') as f:
    raw_data = np.array(f.read().split(), dtype=float)
data = raw_data.reshape(144, 1000).T 
```
**What this does**: We read the CSV file. Since the file contains 144 features × 1000 samples separated by whitespace/newlines, we split all numbers into a single array and reshape it to (144, 1000). We then transpose it (`.T`) so that every row represents a single biometric sample (1000 rows, 144 columns).

### 2. Enrollment (Creating Templates) & Splitting Data
```python
for i in range(num_users):
    # Extract the 10 samples for the current user
    user_samples = data[i * samples_per_user : (i + 1) * samples_per_user]
    
    # The first 5 are for enrollment (training)
    user_train = user_samples[:train_samples_per_user]
    # The last 5 are for testing
    user_test = user_samples[train_samples_per_user:]
    
    # Average the 5 training samples to create a single template for this user
    user_template = np.mean(user_train, axis=0)
    
    templates.append(user_template)
    test_samples.extend(user_test)
```
**What this does**: We loop through all 100 users. For each user, we grab their 10 samples. We split this into 5 for training and 5 for testing. We take the **mean (average)** of the 5 training samples to create their registered biometric "Template". 

### 3. Calculating Distances (Genuine vs Imposter)
```python
for i, test_sample in enumerate(test_samples):
    true_user = i // test_samples_per_user
    
    for j, template in enumerate(templates):
        template_user = j
        
        d_euc = euclidean(test_sample, template)
        s_cos = 1 - cosine(test_sample, template)
        
        if true_user == template_user:
            euc_genuine.append(d_euc)
            cos_genuine.append(s_cos)
        else:
            euc_imposter.append(d_euc)
            cos_imposter.append(s_cos)
```
**What this does**: We compare every test sample (500 total) to every template (100 total), resulting in 50,000 comparisons. For each comparison, we calculate the Euclidean distance and Cosine Similarity. If the test sample belongs to the template owner (`true_user == template_user`), we store it in the **Genuine** list. Otherwise, it goes to the **Imposter** list.

*(Note: Scipy's `cosine` function calculates cosine distance, so we subtract it from 1 to get Cosine Similarity).*

### 4. Calculating FAR and FRR
```python
def calculate_metrics(genuine_scores, imposter_scores, thresholds, metric_type="distance"):
    far, frr = [], []
    for t in thresholds:
        if metric_type == "distance":
            # Accept if distance <= threshold
            false_accepts = np.sum(imposter_scores <= t)
            false_rejects = np.sum(genuine_scores > t)
        else:
            # Accept if similarity >= threshold
            false_accepts = np.sum(imposter_scores >= t)
            false_rejects = np.sum(genuine_scores < t)
            
        far.append(false_accepts / len(imposter_scores))
        frr.append(false_rejects / len(genuine_scores))
    return np.array(far), np.array(frr)
```
**What this does**: We create a range of 1000 thresholds from the minimum score to the maximum score. For every single threshold `t`, we count how many imposters were accidentally accepted (`false_accepts`) and how many genuines were accidentally rejected (`false_rejects`). We divide by the total number of attempts to get the FAR and FRR rates.

### 5. Calculating EER and Decidability Index (d')
```python
def find_eer(far, frr, thresholds):
    # Find where difference between FAR and FRR is smallest
    diff = np.abs(far - frr)
    min_idx = np.argmin(diff)
    eer = (far[min_idx] + frr[min_idx]) / 2
    return eer, thresholds[min_idx]

def calculate_d_prime(genuine_scores, imposter_scores):
    mu_g, sigma_g = np.mean(genuine_scores), np.std(genuine_scores)
    mu_i, sigma_i = np.mean(imposter_scores), np.std(imposter_scores)
    
    d_prime = np.abs(mu_g - mu_i) / np.sqrt((sigma_g**2 + sigma_i**2) / 2)
    return d_prime
```
**What this does**: 
- **EER**: To find where FAR equals FRR, we find the threshold index where the absolute difference `|FAR - FRR|` is the smallest. The EER is the average of FAR and FRR at that exact point.
- **d'**: We calculate the mean (`mu`) and standard deviation (`sigma`) of the genuine and imposter scores. Then we plug them into the standard Decidability Index formula to measure separation.

## Results & Plots

All results are saved in a single combined plot file: `biometric_evaluation_plots.png`.  
It contains a **2×3 grid** of subplots:

| | Euclidean Distance (Top Row) | Cosine Similarity (Bottom Row) |
|---|---|---|
| **Distribution** | Genuine vs Imposter histogram | Genuine vs Imposter histogram |
| **FAR & FRR** | Error rates vs threshold | Error rates vs threshold |
| **ROC Curve** | TAR vs FAR (log scale) | TAR vs FAR (log scale) |

## Which is better: Euclidean or Cosine?
In our results, **Cosine Similarity** performed better. You can tell the evaluator this is because:
1. It has a **lower EER** (8.36% vs 11.48%) — fewer authentication errors overall.
2. It has a **higher Decidability Index (d')** (1.93 vs 1.76) — the genuine and imposter score distributions overlap less, making it easier to distinguish between true users and imposters.

---

## Formulas Used (Must Know for Viva)

### Template Creation
```
Template = (1/N) × Σ xᵢ       where N = 5 training samples
```
This is simply the element-wise average of the 5 enrollment feature vectors.

### Euclidean Distance
```
d(x, y) = √( Σᵢ (xᵢ - yᵢ)² )
```
- Measures the straight-line distance between two feature vectors in 144-dimensional space.
- **Accept** if `d ≤ threshold` (smaller distance = more similar)

### Cosine Similarity
```
s(x, y) = (x · y) / (||x|| × ||y||)   =   1 - cosine_distance
```
- Measures the cosine of the angle between two vectors. Ignores magnitude.
- Range: 0 to 1 (1 = identical direction = same person)
- **Accept** if `s ≥ threshold` (larger similarity = more similar)

### FAR and FRR
```
FAR(t) = (Number of imposters accepted at threshold t) / (Total imposter comparisons)
FRR(t) = (Number of genuines rejected at threshold t) / (Total genuine comparisons)
```

### EER (Equal Error Rate)
```
EER = value of FAR (= FRR) at the threshold where |FAR - FRR| is minimum
EER ≈ (FAR[t*] + FRR[t*]) / 2    where t* = argmin|FAR - FRR|
```

### Decidability Index (d')
```
d' = |μ_genuine - μ_imposter| / √( (σ²_genuine + σ²_imposter) / 2 )
```
Where:
- `μ` = mean of the score distribution
- `σ` = standard deviation of the score distribution

---

## Evaluation Results Summary

| Metric | Euclidean Distance | Cosine Similarity |
|---|---|---|
| Genuine Comparisons | 500 | 500 |
| Imposter Comparisons | 49,500 | 49,500 |
| EER | 11.48% | **8.36% ✅** |
| EER Threshold | 429.58 | 0.979 |
| Decidability (d') | 1.76 | **1.93 ✅** |

**Conclusion:** Cosine Similarity is the better metric for this biometric dataset.

---

## Likely Viva Questions & Answers

| Question | Answer |
|---|---|
| Why average the training samples? | Averaging 5 samples reduces noise and gives a more stable, representative identity template |
| What does a threshold do? | It is the cutoff score — scores on one side mean Accept, the other means Reject |
| What is the FAR vs FRR trade-off? | Stricter threshold → FAR↓ but FRR↑ (more secure but annoying). Looser → FAR↑ but FRR↓ (convenient but risky) |
| Why is EER a useful metric? | It gives a single comparable number — the point where security risk equals user inconvenience |
| Why is cosine better here? | Its genuine and imposter distributions overlap less (higher d'), giving lower errors at the EER point |
| Why log scale on ROC x-axis? | To zoom into very low FAR values (e.g., 0.0001) which matter most in security applications |
| How many total comparisons? | 500 test samples × 100 templates = 50,000 total (500 genuine + 49,500 imposter) |
| What does d' = 0 mean? | The genuine and imposter distributions completely overlap — the system is useless |
| What does d' → ∞ mean? | Perfect separation — system never makes a mistake |
