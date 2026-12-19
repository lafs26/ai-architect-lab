# Recording 02: ML Foundations, from Data Preparation to Linear Regression

**Course:** Learnbay / Learnvista GenAI, ML and DL basics module.
**LMS title:** 2- Machine_Learning_Foundations_From_Data_Prep_to_Linear_Regression (video and PDF).
**Date:** second session of the ML module (a Saturday, after recording 1). Confirm the exact date in the LMS.
**Status:** full transcript read (121,062 characters).

> **Legend.** ⚠️ **GAP** marks a topic introduced but not finished, or one the course needs later. **Correction or clarification** marks a statement in the lesson that is wrong or needs a qualifier.

---

## 1. Recap and the plan for this session

The session opened with a recap of recording 1: the ML life cycle, EDA (univariate, bivariate, multivariate), and automated profiling. The day's plan was to clean the loan dataset (missing values, encoding, outliers, scaling), to handle class imbalance, and then to learn linear regression from first principles.

Supervised learning has classification and regression. A third learning family, reinforcement learning, was mentioned as a learner's question. The lesson said it is used less in this course. Semi-supervised learning was named but not explained.

⚠️ **GAP: reinforcement and semi-supervised learning.** Named only. Neither is needed for the GenAI track, but the course notes should mention what each is.

---

## 2. Preparing data for a model

Machine learning models need numbers and complete rows. Three steps prepare the loan dataset: fill the missing values, convert text categories to numbers, and treat outliers. Scaling follows.

```mermaid
flowchart LR
    RAW[Raw dataset with missing values and text] --> IMP[Impute missing values]
    IMP --> ENC[Encode text categories]
    ENC --> OUT[Treat outliers]
    OUT --> SC[Scale numeric columns]
    SC --> SPLIT[Train and test split]
    SPLIT --> MODEL[Model training]
```

### 2.1 Missing values

A missing value is a blank cell (NaN, meaning "not a number", or null). It is not the same as an empty string. The fill value depends on the column type and on outliers:

| Column type | Outliers present? | Fill with |
|---|---|---|
| Numerical | No | mean |
| Numerical | Yes | median (not sensitive to outliers) |
| Categorical | any | mode (most frequent value) |

Mean is the balance point and is pulled by outliers. Median is the middle value and is not. Mode works for categories.

The lesson used `SimpleImputer` from scikit-learn. The pattern is: create the imputer with a strategy, `fit` it on the column, then `transform` the column to fill the blanks. The fill applies to one column only. Filling a whole dataset with one value would damage other columns.

**Correction or clarification (fit and transform).** The lesson described `fit` as "please fit on this" and `transform` as "do the filling". `fit` computes the statistic (the mean, median or mode) from the data. `transform` applies it. Fitting on the training data only and then transforming the test data is the rule that prevents leakage. The lesson did not state that rule.

⚠️ **GAP: data leakage.** Fitting imputers and scalers on the full dataset before splitting leaks test information into training. Recording 10 and the later modelling sessions should revisit this.

### 2.2 Encoding categories

Machine learning algorithms are mathematical functions and cannot take strings such as "Male" or "Graduate". Encoding converts each category to an integer. The lesson used `LabelEncoder` on every column of object type.

```mermaid
flowchart TD
    S[Text column: Male, Female] --> L[LabelEncoder]
    L --> N[Integers: 1 for one class, 0 for the other]
```

**Correction or clarification (label encoding and order).** `LabelEncoder` assigns integers in alphabetical order. For a nominal column (gender, neighbourhood) that gives the model a false order, for example Female < Male. For a nominal column, one-hot encoding is the usual choice. Recording 10 covers one-hot against label encoding. Use `LabelEncoder` for the target column only, or for ordinal columns.

The lesson also applied `LabelEncoder` to the `Loan_ID` column. That column is an identifier, which should be dropped, not encoded.

### 2.3 Outliers with the IQR method

The interquartile range (IQR) is the 75th percentile minus the 25th percentile. The fences are:

- Lower fence = Q1 − 1.5 × IQR
- Upper fence = Q3 + 1.5 × IQR

Values outside the fences are outliers. The lesson's treatment was capping: values above the upper fence are replaced by the upper fence, and values below the lower fence by the lower fence. The lesson used `np.where`, which is vectorised, instead of a loop.

**Correction or clarification (capping).** Capping is one of several treatments. The other options are removing the rows, transforming the column (log), or keeping the outliers when they are genuine. The lesson said outliers "should be investigated" before treatment. That is the right first step.

⚠️ **GAP: outlier decision rules.** The lesson did not discuss when the 1.5 multiplier is wrong for skewed data. Recording 11 covers trimming and capping in more depth.

### 2.4 Feature scaling

Columns in very different ranges (annual income in lakhs, age in tens, CGPA in single digits) make some algorithms unstable and slow to converge. Scaling brings columns to a comparable range.

`StandardScaler` computes z = (x − mean) ÷ standard deviation. After scaling, each column has mean 0 and standard deviation 1.

**Correction or clarification (what StandardScaler does).** The lesson said the scaler "squishes" data between −3 and +3. Standard scaling does not bound the values. It centres each column at 0 and sets its standard deviation to 1. Values beyond ±3 are possible. The bounded transform is `MinMaxScaler`, which maps values to 0 to 1.

**Correction or clarification (the "99.9%" claim).** The lesson said a standard scaler works "99.9% of the time". Scaling is a choice that depends on the algorithm. Distance-based and gradient-based methods need it. Tree-based methods do not. Treat "always scale" as wrong.

---

## 3. Class imbalance and SMOTE

When one class is much more frequent than the other, a random train and test split can leave the minority class underrepresented in training. The loan dataset has 422 approved loans against 192 rejected. A model trained on that data learns to predict the majority class.

The lesson presented three remedies:

1. **Stratified splitting.** The split keeps the class ratio in both sets.
2. **Random oversampling.** Copies of minority rows are added.
3. **SMOTE (Synthetic Minority Oversampling Technique).** New minority rows are synthesised between existing minority points.

### 3.1 How SMOTE creates a new row

For a minority point P, SMOTE finds its nearest minority neighbours using Euclidean distance. It picks one neighbour N and creates a synthetic point:

new point = P + r × (N − P), where r is a random number between 0 and 1.

Worked example from the lesson: P = (20, 100), neighbour N = (22, 105), r = 0.5.
- Distance check: √((22 − 20)² + (105 − 100)²) = √29 ≈ 5.39.
- New point: (20 + 0.5 × 2, 100 + 0.5 × 5) = (21, 102.5).

```mermaid
flowchart TD
    P[Pick a minority row P] --> NN[Find k nearest minority neighbours by Euclidean distance]
    NN --> PICK[Pick one neighbour N]
    PICK --> R[Draw r between 0 and 1]
    R --> NEW[New row = P + r times N minus P]
    NEW --> ADD[Add to the training set]
```

**Correction or clarification (SMOTE and the lesson's example).** The lesson called the new point "not a copy". That is correct: it is a new point on the line segment between two minority points. The lesson also said SMOTE is applied to the output column. It is applied to the features with the label kept. The "output column" in the lesson refers to the label that defines the classes.

**Correction or clarification (the Shanghai example in recording 1).** Not in this recording. Ignore.

⚠️ **GAP: SMOTE must be applied after the train and test split.** Applying it before the split leaks synthetic copies of test rows into training. The lesson did not state this rule. Apply resampling to the training fold only.

⚠️ **GAP: SMOTE and time or leakage in other data types.** Not covered.

---

## 4. Train and test split

The data is divided into a training set (about 70 to 80 percent) and a test set (about 20 to 30 percent). A `random_state` value makes the random split repeatable. The lesson's answer to a student's question: the same seed reproduces the same split.

**Correction or clarification (ratio).** The lesson gave a range of 70 to 80 percent for training. The common default is 80 percent training and 20 percent test. Either is acceptable. Pick one and state it.

---

## 5. Linear regression: the idea

Linear regression fits a straight line through data to predict a continuous output from one or more inputs.

For one input x, the model is:

y = m·x + c

- **m** is the slope, also called the weight (or coefficient).
- **c** is the intercept (or bias). It is the value of y when x is zero.

The purpose of the algorithm is to find m and c that make the line fit the data best.

The lesson introduced the idea with a plot of IQ against marks. A line through the known points predicts the marks for a new IQ. The slope is the rate of change: for every 10 points of IQ, marks rise by 5.

```mermaid
flowchart LR
    X[Input x] --> F[Line: y = m x + c]
    M[Slope m] --> F
    C[Intercept c] --> F
    F --> Y[Predicted y]
```

### 5.1 Best fit and error

Among several candidate lines, the best fit line is the one with the smallest error. The error for one point is the actual value minus the predicted value. The total error is measured by a loss function. The lesson used squared error, which avoids cancelling positive and negative errors and gives a smooth curve.

Loss = Σ (yᵢ − ŷᵢ)²

The squared error is differentiable everywhere, which gradient-based methods need. The absolute error is not differentiable at zero. The lesson's explanation: a graph of the absolute error has a corner at zero, so calculus cannot be applied at that point.

---

## 6. Ordinary least squares (OLS)

OLS computes m and c directly with closed-form formulas, without iteration.

- Slope: m = Σ (xᵢ − x̄)(yᵢ − ȳ) ÷ Σ (xᵢ − x̄)²
- Intercept: c = ȳ − m·x̄

**Correction or clarification (the slope formula).** The lesson wrote the slope formula as a sum of "yᵢ minus ŷ, Ȳ, yᵢ minus average". The standard formula is the one above: the sum of products of deviations from the means, divided by the sum of squared deviations of x. Use the standard formula in notes and interviews.

The worked example: CGPA 8, 9 and 10 give salaries 90k, 95k and 100k. OLS gives a slope of 5k per CGPA point and an intercept, so salary = 5k × CGPA + intercept. A CGPA of 7.5 then gives the prediction.

---

## 7. Gradient descent

Gradient descent reaches the same m and c iteratively. It starts from a random line and moves the parameters a small step at a time in the direction that reduces the loss.

The update rule for the intercept (the lesson's example) is:

c_new = c_old − η × (∂L/∂c)

- η (eta) is the **learning rate**, or step size.
- ∂L/∂c is the slope of the loss with respect to c. The slope tells the algorithm which way is downhill.

```mermaid
sequenceDiagram
    participant G as Gradient descent
    participant L as Loss function
    G->>G: start with random m and c
    G->>L: compute loss on training data
    L->>G: gradient with respect to m and c
    G->>G: update m and c by minus eta times gradient
    G->>G: repeat until the change is negligible (convergence)
```

**Learning rate.** A small rate converges slowly and safely. A large rate can overshoot the minimum and oscillate, or never converge. The learning rate is a **hyperparameter**: a setting chosen by the practitioner, not learned from the data.

**Convergence** is reached when the parameters stop changing meaningfully, which means the loss is at or near its minimum.

**Correction or clarification (gradient descent and LLMs).** The lesson drew a parallel between editing a prompt and gradient descent. The analogy is a loose one. Prompt editing does not compute gradients or change model weights. Gradient descent updates weights of a model during training. Keep the two apart in notes.

**Correction or clarification (weights stored in the browser).** Near the end, the lesson suggested the trained weights of ChatGPT or Claude can be found in browser memory or the task manager. That is wrong. Those models run on remote servers. The browser stores cookies, cache and local data for the web page, not model weights. Ignore this claim.

⚠️ **GAP: gradient descent variants.** Batch, stochastic and mini-batch gradient descent, and optimisers such as Adam and RMSProp, were named but not explained. The deep learning recordings should cover them.

---

## 8. Evaluation metrics for regression

| Metric | What it measures | Notes |
|---|---|---|
| R² (R-squared) | share of variance in y explained by the model | between 0 and 1 for a good linear fit; closer to 1 is better |
| Adjusted R² | R² penalised for the number of inputs | penalises irrelevant columns |
| MAE | mean of absolute errors | easy to explain; not differentiable at zero, so not used directly in gradient descent |
| MSE | mean of squared errors | used as the loss in gradient descent |
| RMSE | square root of MSE | in the same units as y, so easier to explain |

**Correction or clarification (adjusted R²).** The formula is:

adjusted R² = 1 − (1 − R²) × (n − 1) ÷ (n − p − 1)

where n is the number of rows and p the number of inputs. The lesson's worked example with R² = 0.9, n = 10 and p = 5 gives:

1 − (0.1 × 9 ÷ 4) = 1 − 0.225 = 0.775

The lesson's spoken version wrote "1 minus 0.9 squared" and mixed up the bracket. Use the correct form above.

**Correction or clarification (R² is not always between 0 and 1).** The lesson said R² "lies between 0 and 1". On training data with least squares and an intercept, it does. On test data, or for models without an intercept, R² can be negative. Note this for evaluation on the test set.

**Concept:** RMSE is the standard deviation of the errors. The lesson's comparison with variance and standard deviation (recording 1, section 8) applies directly.

---

## 9. Concept summary

1. Impute missing numerics with mean (no outliers) or median (outliers). Impute categories with mode. Fit on training data only.
2. Encode text categories to numbers. Prefer one-hot for nominal columns.
3. Treat outliers with the IQR fences after you have investigated them. Capping is one option.
4. Scale numeric columns, with StandardScaler (mean 0, standard deviation 1) when the algorithm needs it.
5. For class imbalance, use stratified splitting, oversampling or SMOTE on the training set only.
6. Linear regression fits y = m·x + c. OLS computes m and c in closed form. Gradient descent reaches them iteratively with a learning rate.
7. Evaluate with R², adjusted R², MAE, MSE and RMSE.

---

## 10. Self-test

1. Why is median used instead of mean for a numeric column with outliers?
2. What is the difference between `fit` and `transform` in an imputer?
3. Why does label encoding of a nominal column mislead a model?
4. Compute the IQR fences for Q1 = 10 and Q3 = 20.
5. For SMOTE with P = (20, 100), N = (22, 105) and r = 0.25, what is the new point?
6. What does the learning rate control in gradient descent?
7. Why is adjusted R² smaller than R² when extra irrelevant columns are added?

**Answer key**

1. The median is the middle value and is not pulled by outliers. The mean is.
2. `fit` computes the statistic from the data. `transform` applies it to fill or scale the values.
3. The integers imply an order (for example, Female < Male) that does not exist, which the model can misread.
4. IQR = 10. Lower fence = 10 − 15 = −5. Upper fence = 20 + 15 = 35.
5. (20 + 0.25 × 2, 100 + 0.25 × 5) = (20.5, 101.25).
6. The size of each parameter update. Too large overshoots the minimum; too small converges slowly.
7. Adjusted R² penalises the number of inputs, so an irrelevant input raises R² slightly but lowers adjusted R².

---

## 11. Hands-on exercises

**Exercise 1 (45 minutes): cleaning.** Take a dataset with missing values. Impute numeric columns with mean or median depending on outliers, and categorical columns with mode. Fit the imputer on the training set and transform both sets.

**Exercise 2 (30 minutes): encoding.** Encode one nominal column with one-hot encoding and one ordinal column with an ordered mapping. Explain why `LabelEncoder` would be wrong for the nominal column.

**Exercise 3 (60 minutes): OLS by hand.** For five points (x, y), compute m and c with the formulas in section 6. Check your result with `sklearn.linear_model.LinearRegression`.

**Exercise 4 (60 minutes): gradient descent.** Implement gradient descent for y = m·x + c with mean squared error. Try learning rates 0.001, 0.01 and 0.5. Record which converge.

---

## 12. Coverage checklist

- [x] Imputation rules and `SimpleImputer` fit and transform.
- [x] Encoding with `LabelEncoder` (with the order correction).
- [x] IQR outlier fences and capping with `np.where`.
- [x] StandardScaler (with the bounded-range correction).
- [x] Class imbalance, stratified split, random oversampling and SMOTE.
- [x] Train and test split and `random_state`.
- [x] Linear regression equation, best fit line and loss.
- [x] OLS formulas (with the corrected slope formula).
- [x] Gradient descent, learning rate and convergence.
- [x] Regression metrics (R², adjusted R², MAE, MSE, RMSE).
- [ ] Reinforcement and semi-supervised learning (⚠️ GAP).
- [ ] Data leakage rules (⚠️ GAP).
- [ ] Gradient descent variants and Adam (⚠️ GAP).
- [ ] Exact session date (confirm in the LMS).
