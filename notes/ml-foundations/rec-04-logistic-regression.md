# Recording 04: Logistic Regression (Geometric and Probabilistic Views)

**Course:** Learnbay / Learnvista GenAI, ML and DL basics module.
**LMS title:** "4" (video entry, no descriptive title in the LMS).
**Status:** full transcript read (about 104,000 characters, including the cut section around 142:04–143:04, which was re-read in full). The opening 5 minutes are doubts about the previous class. The closing 10 minutes are doubts and logistics. Neither is course content.

> **Legend.** ⚠️ **GAP** marks a topic the course introduced but did not finish, or one needed for interviews that was not covered. **Correction or clarification** marks a statement in the lesson that is wrong or needs a qualifier.

---

## 1. What logistic regression is for

Logistic regression is a classification algorithm. It predicts a category, usually one of two (binary classification), such as placed or not placed, or male or female. Despite the name, it is not a regression on the output. It is a linear model whose output is passed through a function that maps values into the range 0 to 1, which is then read as a probability.

**Correction or clarification (linear separability).** The lesson said logistic regression requires the data to be linearly separable. That is wrong. Logistic regression works on data that is not separable: it fits the best probability boundary it can, and the classes can overlap. Separable data is a special case where the weights can grow without limit unless regularisation is applied.

**Correction or clarification (binary only).** The lesson said the algorithm is for two classes. Binary logistic regression is the basic form. Multiclass problems are handled with one-vs-rest or with softmax (multinomial logistic regression). Softmax is not covered in the lesson (see the gap list).

**Correction or clarification (numerical data).** The lesson said logistic regression "goes bad" on numerical data. The inputs of logistic regression are numerical features. What must be categorical is the target.

```mermaid
flowchart LR
    X[Input features x] --> LIN[Linear score: w transposed x plus w0]
    LIN --> SIG[Sigmoid: squashes to 0 to 1]
    SIG --> P[Probability p of class 1]
    P --> T{Threshold, usually 0.5}
    T -->|p at or above 0.5| C1[Class 1]
    T -->|p below 0.5| C0[Class 0]
```

---

## 2. Equation of a line, a plane and a hyperplane

The lesson rewrote the familiar form y = m·x + c as the general form a·x + b·y + c = 0. Both describe the same line. The general form has no special role for the output y, so every input is treated the same. The lesson then renamed the coefficients as weights w₁, w₂ and w₀ (bias).

For many input features, the equation becomes:

w₁x₁ + w₂x₂ + … + wₙxₙ + w₀ = 0, written compactly as wᵀx + w₀ = 0.

Terminology used by the lesson:
- In one input dimension, the boundary is a point. In two dimensions it is a **line**. In three dimensions it is a **plane**. Beyond three it is a **hyperplane**.
- The number of dimensions equals the number of input columns (features), not the number of rows.
- The weights are called weights because a larger absolute weight means the feature has more influence on the decision.

**Correction or clarification (the bias term).** The lesson said the intercept has no axis attached to it. The intercept is the value when every input is zero, so it does not multiply any input. That is what makes it a separate term.

**Correction or clarification (distance and the boundary).** The lesson's intuition is that a boundary that separates the classes should keep points far from it. Mathematically, the signed distance from a point x to the hyperplane wᵀx + w₀ = 0 is (wᵀx + w₀) divided by the length of w. The sign tells which side of the boundary the point is on.

---

## 3. Geometric view: sign of the score

Suppose points of class +1 lie on one side of a boundary and points of class −1 lie on the other. For a new point:
- If wᵀx > 0, predict class +1.
- If wᵀx < 0, predict class −1.

The lesson also used labels +1 and −1 (instead of 1 and 0) because they make the sign rule clean.

**Mathematical objective (margin form).** Multiplying the label y by the score wᵀx gives a single expression:

- y · wᵀx > 0 means the point is correctly classified.
- y · wᵀx < 0 means the point is misclassified.

Training is about making this product large and positive for all points.

```mermaid
flowchart TD
    S[Compute score wT x] --> M[Multiply by label y]
    M --> Q{Sign of y times score}
    Q -->|positive| OK[Correct classification]
    Q -->|negative| BAD[Misclassification]
```

**Correction or clarification (argmax wording).** The lesson wrote the objective as argmax of y·wᵀx. Maximising this raw product is unbounded and is not the usual training objective. The logistic objective is a sum of losses that you minimise (argmin), covered in section 5. The lesson's sign-flip step is a shortcut; the standard form is the minimisation of log-loss.

---

## 4. Outliers and why the sigmoid is used

The lesson showed that one point with a very large score (for example a wᵀx of 100) on the wrong side can dominate the sum of y·wᵀx. A linear score can take any value, so one outlier can swamp the rest of the data and pull the boundary.

The sigmoid function fixes the output range:

σ(z) = 1 / (1 + e^(−z))

As z goes to minus infinity, σ(z) goes to 0. As z goes to plus infinity, σ(z) goes to 1. The lesson made this point with the limits.

The sigmoid does three jobs in this lesson:
1. It maps any real score into (0, 1), which can be read as a probability.
2. It compresses large values, so extreme scores have a bounded effect on the output.
3. Its shape is smooth and differentiable, so gradient descent can be used.

**Correction or clarification (robust to outliers).** The lesson claimed the sigmoid makes the model robust to outliers. Compression limits how far an extreme score moves the output, which reduces the outlier's influence on the prediction. However, the log-loss used for training is not bounded: a confidently wrong prediction produces a very large loss. The loss is therefore sensitive to confidently wrong outliers, even though the output is bounded. Keep the two ideas separate in an interview answer.

---

## 5. Logistic loss and log-loss

Using σ(y·wᵀx) gives the per-point loss in its logistic form:

L = log(1 + e^(−y·wᵀx))

Training minimises the sum of this loss over all training rows. The loss is:
- Large and positive when y·wᵀx is large and negative (confident and wrong).
- Small when y·wᵀx is large and positive (confident and right).
- Smooth everywhere, so gradient descent works.

The probabilistic form is the **binary cross-entropy** (log-loss), written for one row with label y in {0, 1} and predicted probability p:

L = −[ y · log(p) + (1 − y) · log(1 − p) ]

For a row with y = 1, the second term is zero and the loss is −log(p). For a row with y = 0, the first term is zero and the loss is −log(1 − p). The two forms give the same training objective, which the lesson stated without derivation.

**Correction or clarification (SVM).** The lesson said SVM "was built on top of" logistic regression. That is incorrect. The support vector machine is a separate model with its own hinge-loss objective and margin maximisation. The two share the idea of a linear boundary, nothing more.

**Correction or clarification (minus sign).** The lesson explained the minus sign as "it's a loss value". The reason is that log of a probability (between 0 and 1) is negative, so the leading minus makes the loss positive.

⚠️ **GAP: gradient of the log-loss.** The lesson said the loss is differentiable and gradient descent can be applied. The gradient itself (for example, that its derivative with respect to w is the sum of (p − y)·x) was not derived. This is needed for an interview.

---

## 6. Probabilistic view: odds and logit

The lesson derived the probability form in steps:

```mermaid
sequenceDiagram
    participant L as Linear score
    participant S as Sigmoid
    participant O as Odds
    participant G as Logit
    L->>S: wT x plus w0
    S-->>O: p = sigmoid of score
    O->>O: odds = p divided by (1 minus p)
    O->>G: take natural log of odds
    G-->>G: logit = log(odds) = wT x plus w0
```

- **Odds** are the probability of an event divided by the probability of it not happening.
- Taking the natural log of the odds gives the **logit**, which equals the linear score wᵀx + w₀.

So logistic regression is a linear model in the log-odds space. This is the source of the interpretation "a one-unit increase in feature j multiplies the odds by e^(wⱼ)", which is a standard interview point and was not stated in the lesson.

**Threshold.** The probability is turned into a class by a threshold, usually 0.5. A probability at or above the threshold is class 1 and below it is class 0.

**Correction or clarification (domain knowledge for the threshold).** The lesson said the threshold requires domain knowledge. The default 0.5 is a convention. The threshold can be tuned to trade off false positives against false negatives, and the right value depends on the cost of each error. Domain knowledge helps set it, but it is not required to compute the model.

**Correction or clarification (the diabetes example).** The lesson's example maps a weight of 75 kg to a probability of 0.5. That is an illustration of how the boundary sits on the feature axis, not a clinical rule.

---

## 7. Geometric and probabilistic: which is which

- **Geometric view:** the boundary is a hyperplane, a point's side is its sign, and its distance from the boundary is its confidence. This view explains why points near the boundary are the hardest.
- **Probabilistic view:** the sigmoid gives a probability, the logit gives the linear score in log-odds, and the loss is cross-entropy.

The lesson stated that logistic regression is distance-based and that this was a common question in earlier years. The defensible statement is that the geometric view uses signed distance from the boundary, while the probabilistic view uses log-odds.

---

## 8. Linear regression and logistic regression: the same machinery

Both models compute a linear score wᵀx + w₀. The difference is the output:
- Linear regression outputs the score itself, a continuous value.
- Logistic regression passes the score through the sigmoid to get a probability, then applies a threshold to get a class.

The lesson said the two are "exactly the same" in the calculation of weights. That is only partly true: the training objective differs (squared error versus log-loss), so the weights are fitted differently.

```mermaid
flowchart TD
    FEATS[Features x] --> SCORE[Linear score wT x plus w0]
    SCORE --> LR[Linear regression: output is the score, a number]
    SCORE --> LG[Logistic regression: sigmoid gives probability]
    LG --> CLS[Threshold gives class]
```

---

## 9. Concept summary

1. Logistic regression is a classifier. It uses a linear score and the sigmoid to produce a probability.
2. The decision boundary is a line in 2D, a plane in 3D, and a hyperplane beyond that.
3. The sign of the score (or the sign of y times the score) says whether a point is correct.
4. The sigmoid maps the score into (0, 1) and limits the effect of extreme values.
5. Training minimises log-loss (binary cross-entropy), which equals the logistic loss.
6. The logit equals the linear score, so the model is linear in log-odds.
7. The default threshold is 0.5 and can be tuned to the cost of errors.

---

## 10. Self-test

1. Is logistic regression for regression or classification?
2. Does logistic regression need linearly separable data?
3. What does the sigmoid of a very large positive score approach?
4. Why does the binary cross-entropy give zero for the term that does not match the label?
5. What is the logit, and what does it equal in logistic regression?
6. Is the default decision threshold a law of the algorithm?

**Answer key**

1. Classification.
2. No. It fits the best probability boundary even when classes overlap.
3. One.
4. For a row with y = 1, the term multiplied by (1 − y) is zero. Likewise for y = 0 with the other term.
5. The logit is the natural log of the odds, and it equals the linear score wᵀx + w₀.
6. No. 0.5 is a convention. The threshold can be set for the cost of each error.

---

## 11. Gaps (not covered or deferred)

- ⚠️ **GAP: gradient of the log-loss** (derivation and the update rule, see section 5).
- ⚠️ **GAP: multiclass logistic regression** (softmax, one-vs-rest).
- ⚠️ **GAP: regularisation** (L1 and L2 for logistic regression). It is also the fix for separable data.
- ⚠️ **GAP: classification metrics** (confusion matrix, precision, recall, F1, ROC-AUC). These are needed to judge a classifier and were not covered in this recording.
- ⚠️ **GAP: coding** (scikit-learn `LogisticRegression`, `predict_proba`, thresholding). The lesson deferred code to the next class.
- ⚠️ **GAP: odds ratio interpretation of coefficients** (see section 6).

---

## 12. Coverage checklist

- [x] Binary classification and the decision boundary.
- [x] General form of a line, plane and hyperplane, and the weight and bias terms.
- [x] Geometric view (sign of score, margin intuition).
- [x] Outliers and the sigmoid (with the robustness correction).
- [x] Logistic loss, mathematical objective, and binary cross-entropy.
- [x] Probabilistic view (odds, logit, threshold).
- [x] Comparison with linear regression (with the training objective correction).
- [ ] Gradient derivation (⚠️ GAP).
- [ ] Multiclass, regularisation, metrics, coding (⚠️ GAP).
