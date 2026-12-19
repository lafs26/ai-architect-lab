# Recording 03: Linear Regression, Practical Implementation, Overfitting and Underfitting

**Course:** Learnbay / Learnvista GenAI, ML and DL basics module.
**LMS title:** 3- Linear_Regression_and_Learner_Feedback_Session (video). A PDF titled "3- Linear_Regression" sits alongside it.
**Date:** 12 July 2026 (per the Drive folder "ML Basics", 12th July 2026).
**Status:** full transcript read (130,532 characters). About the first 40 minutes are an operations briefing about the class format and feedback. Those minutes are not course content and are not in these notes.

> **Legend.** ⚠️ **GAP** marks a topic introduced but not finished, or one the course needs later. **Correction or clarification** marks a statement in the lesson that is wrong or needs a qualifier.

---

## 1. Recap: the linear regression idea

Linear regression predicts a continuous output y from one or more inputs x by fitting a line:

y = m·x + c

- **m** is the slope, which is the rate of change of y with respect to x. In machine learning vocabulary, m is a **weight** (coefficient).
- **c** is the intercept, the value of y when x is zero. In machine learning vocabulary, c is the **bias**.

Other notations (b, w₀, β₀) are synonyms. The model learns m and c from the training data, and the prediction is then made by substituting new inputs into the line.

The lesson's worked example: IQ 100 gives 80 marks, IQ 110 gives 85, IQ 120 gives 90. Each 10-point rise in IQ adds 5 marks, so the slope is 5 ÷ 10 = 0.5 and an IQ of 130 predicts 95 marks.

```mermaid
flowchart LR
    X[Input x] --> EQ[Line: y = m x + c]
    M[Weight m, learned] --> EQ
    C[Bias c, learned] --> EQ
    EQ --> YH[Predicted y]
```

---

## 2. Error and best fit

The **error** for one row is the difference between the actual value and the predicted value. The best fit line is the line whose total error is smallest. The lesson's analogy: a weather forecast of rain that does not come is a forecast error.

Two algorithms find the best fit line:
1. **Ordinary least squares (OLS)** computes m and c directly with closed-form formulas.
2. **Gradient descent** starts from a random line and reduces the error step by step.

```mermaid
flowchart TD
    D[Training data] --> OLS[OLS: closed-form m and c]
    D --> GD[Gradient descent: start with random m and c]
    GD --> UPD[Update m and c to reduce the loss]
    UPD --> CONV[Stop at convergence]
    OLS --> LINE[Best fit line]
    CONV --> LINE
```

**Correction or clarification (prediction as probability).** The lesson said a prediction "is a probability". A regression prediction is an estimated number. It is not a probability. Probabilities belong to classification (recording 4 covers logistic regression).

---

## 3. Ordinary least squares formulas

The slope and intercept of the least squares line are:

- Slope: m = Σ (xᵢ − x̄)(yᵢ − ȳ) ÷ Σ (xᵢ − x̄)²
- Intercept: c = ȳ − m·x̄

The lesson's worked example used CGPA against salary (10 gives 100k, 9 gives 90k, 8 gives 80k). The slope is 10k per CGPA point and the intercept makes the line pass through the data, so the prediction for CGPA 7 is 70k.

**Correction or clarification (slope formula).** The lesson wrote the slope formula in spoken form. Use the standard form above.

**Correction or clarification (the intercept as a fixed rule).** The lesson said that in OLS the constant c is "set to one" so that bias is adjusted automatically. That is wrong. The intercept is computed from the data by the fit. It is not set to one. Initial values only matter for iterative methods such as gradient descent.

---

## 4. Gradient descent

Gradient descent updates the parameters in the direction that reduces the loss.

The update rule for the intercept:

c_new = c_old − η × (∂L / ∂c)

and similarly for m. The loss used is the mean squared error. Squared error is used because it is differentiable everywhere, which the absolute error is not at zero.

```mermaid
sequenceDiagram
    participant GD as Gradient descent
    participant LF as Loss
    GD->>GD: choose random m and c
    GD->>LF: compute loss on training rows
    LF-->>GD: gradient with respect to m and c
    GD->>GD: update each parameter by minus eta times gradient
    GD->>GD: repeat until values stop changing
```

- **Learning rate (η)** controls the step size. Too large and the updates overshoot, possibly never converging. Too small and convergence is slow. It is a **hyperparameter**.
- **Convergence** is reached when the parameters stop changing meaningfully.

The lesson said that a large learning rate means the model "will not converge at all" and that a small rate "will converge". Both statements are generalisations. Convergence depends on the loss surface and the learning rate together.

⚠️ **GAP: gradient descent variants.** Batch, stochastic (SGD) and mini-batch gradient descent were named but not compared. The lesson gave SGDRegressor as a homework tool (section 9).

---

## 5. Practical: linear regression with scikit-learn

The lesson used an advertising dataset: TV, radio and newspaper spending against sales. The steps:

```mermaid
flowchart TD
    LOAD[Read CSV] --> DROP[Drop the unnamed index column]
    DROP --> XY[Split into inputs X and output y]
    XY --> SPLIT[train_test_split with train_size 0.7 and random_state 5]
    SPLIT --> FIT[LinearRegression.fit on training data]
    FIT --> COEF[Read coef_ and intercept_]
    COEF --> PRED[predict on test inputs]
    PRED --> EVAL[r2_score on test predictions]
```

Key points from the practical:
- `X` is the input (TV, radio, newspaper). `y` is the output (sales). Keep them as separate objects.
- `train_test_split` takes a fraction for training. With 200 rows and `train_size=0.7`, there are 140 training rows and 60 test rows.
- `fit` is the step where the algorithm computes the coefficients and intercept from the training data.
- `predict` substitutes each test row into the fitted equation to produce a prediction.
- `r2_score` compares predictions with the actual test values.

Fitted results from the lesson's run:
- With TV only, the equation was approximately sales = 0.0535 × TV + 6.745.
- With TV, radio and newspaper, the intercept was about 2.97, and the coefficients were positive for TV and radio and negative for newspaper.
- The R² on the test set for the three-input model was about 0.87.

**Correction or clarification (negative newspaper coefficient).** The lesson concluded that spending on newspaper reduces sales. A negative coefficient in a multiple regression means the newspaper column's effect is negative *with TV and radio held fixed*. Correlation in the data can differ from that effect. Do not state a causal conclusion from one dataset.

**Correction or clarification (R² as "87 percent good").** The lesson said the model is "87 percent good". R² is the share of the variance in the test output that the model explains. It is not a percentage of correctness.

**Correction or clarification (train and test assumption).** The lesson described the test output as "stored someplace else" to check the model. The correct statement: test rows are held out from training, so their outputs are not used to fit the coefficients. Only then does the score measure generalisation.

⚠️ **GAP: dimension and plotting.** The lesson could only plot one input against the output. Plotting with three inputs needs more than two dimensions, which the lesson stated is outside a two-dimensional chart.

---

## 6. Random state and reproducibility

`random_state` seeds the random split. The same seed reproduces the same training and test rows on every run.

**Correction or clarification (zero is a valid seed).** The lesson said any value except zero or "false" can be used. In scikit-learn, `random_state=0` is valid. Any integer, including zero, works. The lesson's remark about "false" is incorrect.

**Correction or clarification (random seed of a random state).** The lesson said `random_state` is a wrapper on top of a random seed. Both describe the same idea (a fixed starting point for the random generator).

---

## 7. Overfitting and underfitting

These are the two ways a model can fail to generalise.

- **Underfitting:** the model is too simple, and it performs poorly on both training and test data. Both errors are high.
- **Overfitting:** the model memorises the training data, so training error is low but test error is high.
- **Good fit:** training and test performance are both good and close to each other.

The lesson's classroom analogy: a student who memorises the textbook answers (overfitting) fails conceptual questions. A student who studies too little (underfitting) fails both.

```mermaid
flowchart LR
    LOW[Low model complexity] --> UF[Underfitting: high train error and high test error]
    MID[Balanced complexity] --> GF[Good fit: low train error and low test error]
    HIGH[High model complexity] --> OF[Overfitting: low train error and high test error]
```

The lesson's rule of thumb: compare training and test scores. A large gap is a warning.

**Correction or clarification (R² thresholds).** The lesson wrote a sample rule: R² above 0.6 is a good model and above 0.95 is a better one. No fixed threshold applies across tasks. The acceptable level depends on the use case and on the baseline. The lesson said the same, and then wrote the thresholds anyway. Use a baseline comparison (for example, predicting the mean) rather than a fixed cut-off.

**Correction or clarification (deep learning always overfits).** The lesson said "in deep learning you'll always face overfitting". Deep models can overfit, and regularisation and early stopping are used to control it. Overfitting is not guaranteed.

**Correction or clarification (generalisation for LLMs).** The lesson said a general-purpose LLM should be a "good fit", not overfit to one user. That is the correct principle. The lesson's analogy of an LLM trained on one person is an illustration of overfitting, and it is accurate as an illustration.

⚠️ **GAP: how to fix overfitting and underfitting.** The lesson said tuning would be covered in logistic regression. Regularisation (ridge, lasso, elastic net) was named and deferred. Cross-validation was named in an earlier recording and also deferred.

---

## 8. Concept summary

1. Linear regression fits y = m·x + c. The coefficient m is the weight and c is the intercept (bias).
2. OLS gives m and c directly. Gradient descent reaches them by repeated updates scaled by the learning rate.
3. The loss is squared error. Its gradient is what drives the updates.
4. `train_test_split` separates training and test rows. `random_state` makes the split repeatable.
5. `fit` computes coefficients from training rows. `predict` applies the equation to new rows.
6. R² measures the share of variance explained on held-out data.
7. A model is underfitting when both errors are high and overfitting when the training error is much lower than the test error.

---

## 9. Self-test

1. In y = m·x + c, which term is the weight and which is the bias?
2. What does the learning rate control in gradient descent?
3. Why does the practical hold out a test set?
4. With 200 rows and `train_size=0.7`, how many rows are in the test set?
5. A model has training R² 0.95 and test R² 0.65. Is it underfitting or overfitting?
6. Is `random_state=0` valid in scikit-learn?

**Answer key**

1. m is the weight (slope). c is the bias (intercept).
2. The size of each parameter update in gradient descent.
3. To measure how well the model generalises to rows it did not see in training.
4. 60 rows (30 percent of 200).
5. Overfitting. The training error is much lower than the test error.
6. Yes. Any integer seed works, including zero.

---

## 10. Homework from the session

- Fit the same data with `SGDRegressor` from `sklearn.linear_model` and compare its coefficients with `LinearRegression`.
- Plot the fitted line for one input against the output and the test predictions.
- Print the four split arrays (X_train, X_test, y_train, y_test) and check their shapes.

---

## 11. Coverage checklist

- [x] Linear regression equation, weight and bias.
- [x] Error and best fit line.
- [x] OLS (with the slope formula correction).
- [x] Gradient descent, learning rate and convergence.
- [x] Practical with `train_test_split`, `fit`, `predict`, `r2_score`.
- [x] Random state (with the zero correction).
- [x] Overfitting and underfitting.
- [ ] Gradient descent variants (⚠️ GAP).
- [ ] Regularisation and cross-validation (⚠️ GAP, deferred).
- [ ] Logistic regression (recording 4 and later).
