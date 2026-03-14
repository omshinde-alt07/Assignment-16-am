# Hypothesis Testing Assignment

## Part A --- Concept Application

### Business Question

Does a new website checkout design increase average order value (AOV)?

### Hypotheses

H0: μ_treatment − μ_control = 0\
H1: μ_treatment − μ_control \> 0

One-tailed test (we only care if AOV increases).

### Significance Level

α = 0.05\
Common standard balancing false positives vs statistical power.

### Test Choice

Two-sample t-test because: - Comparing means of two independent groups -
Sample size moderate - Data assumed approximately normal

### Data Simulation

``` python
import numpy as np

np.random.seed(0)

control = np.random.normal(50,10,200)
treatment = np.random.normal(54,10,200)
```

### Run Test

``` python
from scipy.stats import ttest_ind

stat,p = ttest_ind(treatment, control, alternative="greater")

print("t statistic:",stat)
print("p-value:",p)
```

Decision: Reject H0 if p \< 0.05.

### Confidence Interval

``` python
import numpy as np
import scipy.stats as stats

diff = np.mean(treatment) - np.mean(control)

se = np.sqrt(np.var(control)/len(control) + np.var(treatment)/len(treatment))

ci = stats.norm.interval(0.95, loc=diff, scale=se)

print(ci)
```

### Effect Size (Cohen's d)

``` python
pooled_std = np.sqrt((np.var(control)+np.var(treatment))/2)
cohen_d = diff/pooled_std
print(cohen_d)
```

### Stakeholder Interpretation

1.  We tested whether the new checkout design increases order value.
2.  The experiment compared customers using the old vs new checkout.
3.  Statistical testing indicates whether the observed difference is
    likely due to chance.
4.  The confidence interval shows the plausible range of improvement.
5.  Effect size indicates whether the improvement is practically
    meaningful.

------------------------------------------------------------------------

# Part B --- Multiple Comparison Problem

If we run 20 tests with α=0.05:

Probability of at least one false positive:

P = 1 − (1 − 0.05)\^20

``` python
1 - (1-0.05)**20
```

Simulation:

``` python
import numpy as np

false_positive = 0
sim=100000

for _ in range(sim):
    tests = np.random.rand(20)
    if np.any(tests < 0.05):
        false_positive += 1

false_positive/sim
```

### Bonferroni Correction

Adjusted α:

α_corrected = 0.05 / 20 = 0.0025

------------------------------------------------------------------------

# Part C --- Interview Ready

### Q1 Difference between p-value and confidence interval

p-value: probability of observing data as extreme as current if H0 true.

Confidence interval: range of parameter values consistent with the data.

CI provides magnitude + uncertainty, while p-value only gives
significance.

### Q2 A/B Test Function

``` python
from scipy.stats import shapiro, ttest_ind, mannwhitneyu
import numpy as np

def ab_test(control,treatment,alpha=0.05):

    normal_control = shapiro(control).pvalue > alpha
    normal_treat = shapiro(treatment).pvalue > alpha

    if normal_control and normal_treat:
        stat,p = ttest_ind(treatment,control)
    else:
        stat,p = mannwhitneyu(treatment,control)

    diff = np.mean(treatment) - np.mean(control)

    pooled = np.sqrt((np.var(control)+np.var(treatment))/2)
    effect = diff/pooled

    se = np.sqrt(np.var(control)/len(control) + np.var(treatment)/len(treatment))

    ci = (diff - 1.96*se, diff + 1.96*se)

    return {
        "statistic":stat,
        "p_value":p,
        "reject_H0":p<alpha,
        "effect_size":effect,
        "ci_95":ci
    }
```

### Q3 Questions Before Shipping

1.  Is the effect practically meaningful for revenue?
2.  Was the test duration long enough to avoid seasonality?
3.  Did all user segments benefit equally?

------------------------------------------------------------------------

# Part D --- AI Augmented Task

### Prompt

Explain Type I and Type II errors in a fraud detection system.

### Example Explanation

Type I Error: Legitimate transaction flagged as fraud.

Consequences: - Customer frustration - Payment declines

Type II Error: Fraudulent transaction not detected.

Consequences: - Financial loss - Chargebacks

Balancing them involves adjusting decision thresholds.

Precision-recall tradeoff mirrors Type I vs Type II errors.

### Evaluation

The explanation correctly links false positives to precision and false
negatives to recall.
