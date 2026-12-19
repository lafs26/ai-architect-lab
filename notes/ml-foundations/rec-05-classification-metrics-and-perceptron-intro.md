# Recording 05: Classification Evaluation Metrics, Logistic Regression Practical, and Perceptron / MLP Introduction

**Course:** Learnbay / Learnvista GenAI, ML and DL basics module.
**LMS title:** 5- Machine_Learning_Evaluation_and_Neural_Networks_Intro (video). A PDF with the same title sits alongside it.
**Status:** full transcript read (about 129,000 characters). The first 10 minutes are administrative and the last 15 are doubts, both summarised only where they add content. Personal remarks made by the instructor and social commentary used as examples are left out.

> **Legend.** ⚠️ **GAP** marks a topic introduced but not finished, or one needed for interviews that was not covered. **Correction or clarification** marks a statement in the lesson that is wrong or needs a qualifier. **Added explanation** marks material written for revision that the lesson did not teach. It is kept apart from taught content.

---

## 1. Confusion matrix

For a binary classifier, every prediction falls into one of four cells. Convention used in the course: 1 is the positive class and 0 is the negative class.

|                    | Predicted 1 (positive) | Predicted 0 (negative) |
|--------------------|------------------------|------------------------|
| **Actual 1**       | True positive (TP)     | False negative (FN)    |
| **Actual 0**       | False positive (FP)    | True negative (TN)     |

- **TP:** actual positive, predicted positive.
- **TN:** actual negative, predicted negative.
- **FP:** actual negative, predicted positive (a false alarm).
- **FN:** actual positive, predicted negative (a miss).

The lesson used a medical screening example: an FN is a patient with the disease who is told they are healthy, and an FP is a healthy patient told they are sick.

**Correction or clarification (FN described as "good").** One exchange in the lesson described a false negative as "a positive, which is a good thing". A false negative is an error: the actual class is positive and the model got it wrong. The word "false" always marks an error.

```mermaid
flowchart TD
    P[Prediction] --> Q{Predicted class}
    Q -->|1| R{Actual class}
    Q -->|0| S{Actual class}
    R -->|1| TP[True positive]
    R -->|0| FP[False positive]
    S -->|1| FN[False negative]
    S -->|0| TN[True negative]
```

---

## 2. Metrics built from the matrix

**Accuracy** = (TP + TN) ÷ (TP + TN + FP + FN). It is the share of all predictions that are correct.

**Precision** = TP ÷ (TP + FP). Of all the rows predicted positive, how many really are. The denominator is the predicted positives. Precision matters most when false positives are costly.

**Recall (sensitivity, true positive rate)** = TP ÷ (TP + FN). Of all the actual positives, how many the model found. The denominator is the actual positives. Recall matters most when false negatives are costly.

**Specificity** = TN ÷ (TN + FP). The recall of the negative class.

**False positive rate (FPR)** = FP ÷ (FP + TN) = 1 − specificity.

**F1 score** = 2 × precision × recall ÷ (precision + recall). This is the harmonic mean of precision and recall. The harmonic mean is pulled towards the smaller of the two values, so F1 is high only when both are high.

```mermaid
flowchart LR
    CM[Confusion matrix] --> ACC[Accuracy: all correct over all]
    CM --> PREC[Precision: TP over predicted positives]
    CM --> REC[Recall: TP over actual positives]
    CM --> SPEC[Specificity: TN over actual negatives]
    PREC --> F1[F1: harmonic mean of precision and recall]
    REC --> F1
    REC --> TPR[TPR equals recall]
    SPEC --> FPR[FPR equals 1 minus specificity]
```

**Correction or clarification (accuracy conditions).** The lesson said accuracy is unreliable under two conditions: class imbalance, and "when the probability goes 0.5". The second condition is not a property of accuracy. A probability of 0.5 means the model is uncertain about a row, which affects which class it chooses, but it does not make accuracy misleading. The reliable point is class imbalance: a model that always predicts the majority class can score high accuracy while learning nothing.

**Correction or clarification (the inverse relationship).** The lesson said that if precision goes up, false positives go down, and the reverse. That holds only for a fixed number of predicted positives. Changing the classification threshold changes TP, FP, FN and TN together, so the two metrics can move in any direction.

**Correction or clarification (F1 as an average).** The lesson called F1 a mean and stated that it lies between precision and recall. That is true for the harmonic mean, and it is always at most the arithmetic mean of the two values.

**Added explanation (macro, micro and weighted averages).** For more than two classes, the per-class precision, recall and F1 can be combined in three ways. Macro averages the class scores with equal weight. Weighted averages them by the number of actual rows in each class. Micro pools all TP, FP and FN across classes before computing the metric; for single-label multiclass problems micro-F1 equals accuracy. The lesson left the difference between macro and weighted as homework.

---

## 3. Practical: confusion matrix and classification report

The worked example used a dataset of users with gender, age, estimated salary and a purchased flag. The steps:

```mermaid
flowchart TD
    D[Load CSV] --> DROP[Drop identifier and gender columns]
    DROP --> XY[Inputs age and salary, output purchased]
    XY --> SPLIT[train_test_split]
    SPLIT --> SCALE[StandardScaler: fit on train, transform on test]
    SCALE --> FIT[LogisticRegression.fit]
    FIT --> PRED[predict on test]
    PRED --> CM[confusion_matrix and classification_report]
```

Key practical points:
- A correlation heatmap was used to check the relation between inputs and the output. A strong correlation between two inputs (multicollinearity) is a warning sign. A low correlation with the output means a column adds little.
- `StandardScaler` computes z = (x − mean) ÷ standard deviation for each column. It centres the data to mean 0 and standard deviation 1. It does not bound values to a range (that is `MinMaxScaler`).
- **Fit and transform:** `fit` computes the mean and standard deviation from the training data. `transform` applies those stored values. Use `fit_transform` on the training set and `transform` on the test set. Fitting the test set would leak test information into training.
- `confusion_matrix(y_test, y_pred)` and `classification_report(y_test, y_pred)` produce the matrix and the per-class scores.

**Correction or clarification (what the run showed).** The lesson's first run predicted 1 for almost every row. The confusion matrix showed no true negatives. Accuracy was about 30 percent. The lesson then restarted the kernel and reported a different run with accuracy about 85 percent and ROC AUC about 83 percent. The lesson attributed the first result to a back-end fault. The two runs are not reconciled. The 85 percent figures should not be quoted as a validated result, and the first run's all-ones predictions are the lesson's most useful debugging example: they show how a wrong fit or feature set looks in a confusion matrix.

**Correction or clarification (random_state = 0).** The lesson said zero is "false" and not a valid seed. In scikit-learn, `random_state=0` is valid and is the same as any other integer seed. This matches the correction made in recording 3.

⚠️ **GAP: the choice of classification threshold.** The default threshold is 0.5. Metrics at other thresholds were not shown, and the precision–recall trade-off was not plotted.

---

## 4. ROC curve and AUC

The receiver operating characteristic (ROC) curve plots TPR (recall) against FPR at many thresholds. The area under it (AUC) summarises the model across all thresholds.

- A random classifier gives a diagonal line, with AUC = 0.5.
- A curve above the diagonal is better than random. A curve below it is worse.

**Correction or clarification (AUC below 0.5).** The lesson said any AUC below 0.5 is a bad model and that 0.1 to 0.3 is "always bad". An AUC below 0.5 means the model ranks positives below negatives, so inverting its scores would give an AUC above 0.5. It signals a problem with the labels or the model's direction, not that a good classifier is impossible. The "0.7 is good" rule of thumb was also presented as practical guidance. It depends on the use case, as the lesson itself said.

**Correction or clarification (integration).** The lesson said AUC is "calculated using integration". In practice, the curve is built from points at each threshold and its area is computed with the trapezoidal rule, which is a numerical integration. Libraries do this directly, so you do not integrate symbolically.

```mermaid
flowchart LR
    S[Model scores for each row] --> T[Sweep threshold from high to low]
    T --> P[At each threshold compute TPR and FPR]
    P --> C[Plot ROC curve]
    C --> A[Area under curve by trapezoids]
```

The lesson described ensembles (random forest, AdaBoost, gradient boosting, XGBoost) as a group of models. That is a fair description of the idea of ensembles. The ROC curve applies to them as well as to logistic regression.

---

## 5. Perceptron

A perceptron is a single computing unit. It takes inputs x₁ … xₙ, multiplies each by a weight, adds a bias, and passes the sum through an activation function.

z = w₁x₁ + w₂x₂ + … + wₙxₙ + b

y_hat = f(z)

The lesson used the identity function for f. With the identity, the perceptron is exactly a linear regression. With the sigmoid, it is exactly a logistic regression.

```mermaid
flowchart LR
    X1[x1] -->|w1| SUM[Sum plus bias b]
    X2[x2] -->|w2| SUM
    XN[xn] -->|wn| SUM
    SUM --> ACT[Activation f]
    ACT --> Y[Output y_hat]
```

**Correction or clarification (identity and step functions).** The lesson's identity-activation perceptron is linear regression, as the lesson said. The classic perceptron (Rosenblatt) uses a step activation: it outputs 1 if z is at least 0 and 0 otherwise. The perceptron learning rule updates weights only on misclassified rows. Both are "perceptrons"; the lesson presented only the first form.

**Correction or clarification (biological analogy).** The lesson presented the perceptron as a direct analogy of a neuron. It is a loose analogy. A neuron is far more complex than a weighted sum with an activation.

**Correction or clarification (Hinton and GPUs).** The lesson credited Geoffrey Hinton with solving the training problem that stalled deep learning, and attributed that solution to GPUs. Hinton's work, including backpropagation and later deep-learning methods, is separate from GPU hardware, which made training at scale practical. The lesson's quotation about LLMs being a black box was not verified against a source and is not reproduced here.

---

## 6. Multilayer perceptron (MLP)

A single perceptron can only draw one boundary, so it cannot separate data that is not linearly separable (the XOR-like case shown in the lesson). An MLP stacks perceptrons in layers:

- The **input layer** holds the features.
- One or more **hidden layers** hold perceptrons. Each hidden perceptron sees all the outputs of the previous layer.
- The **output layer** gives the prediction.

```mermaid
flowchart LR
    subgraph Input
        I1((x1))
        I2((x2))
        I3((x3))
        I4((x4))
    end
    subgraph Hidden1[Hidden layer, 3 neurons]
        H1((h1))
        H2((h2))
        H3((h3))
    end
    subgraph Hidden2[Hidden layer, 2 neurons]
        G1((g1))
        G2((g2))
    end
    subgraph Output
        O((y))
    end
    I1 --> H1
    I1 --> H2
    I1 --> H3
    I2 --> H1
    I2 --> H2
    I2 --> H3
    I3 --> H1
    I3 --> H2
    I3 --> H3
    I4 --> H1
    I4 --> H2
    I4 --> H3
    H1 --> G1
    H1 --> G2
    H2 --> G1
    H2 --> G2
    H3 --> G1
    H3 --> G2
    G1 --> O
    G2 --> O
```

**Parameter count.** The lesson's example has four inputs, hidden layers of three and two neurons, and one output. Every weight is counted as one parameter and every neuron has one bias:

- Layer 1: 4 × 3 weights + 3 biases = 15
- Layer 2: 3 × 2 weights + 2 biases = 8
- Output layer: 2 × 1 weights + 1 bias = 3
- Total: 26

**Correction or clarification (the stacking argument).** The lesson showed two perceptrons combined to form a non-linear boundary and concluded that combining perceptrons "can classify anything". This omits the essential condition. Stacking layers that have only linear activations collapses to a single linear map, which is just one perceptron again. Non-linear activation functions between layers are what allow an MLP to fit non-linear boundaries. With enough hidden units, one hidden layer with a non-linear activation can approximate many functions (the universal approximation result), but that is a theorem about capacity, not a guarantee of good training.

**Correction or clarification (large parameter counts).** The lesson quoted parameter counts for named LLMs (for example 1.8 billion for ChatGPT-4 and 7 billion or 2.8 trillion for other models) and used them to argue about compute. These figures are not verified in the lesson and are not reproduced in these notes. Quote a published model card if you need one in an interview.

**Correction or clarification (hidden-layer size).** The lesson said the number of perceptrons determines the number of biases, and that the number of hidden neurons is a free architectural choice. Both are right. The lesson also said adding more perceptrons improves accuracy. That does not hold in general: more capacity can overfit, as recording 3 showed.

---

## 7. Forward propagation and training (introduced, not finished)

The lesson said the weights of an MLP start random and are updated by gradient descent (the process, called backpropagation, computes the gradient layer by layer). The lesson did not derive forward propagation or backpropagation, and it deferred both to the next session.

⚠️ **GAP: forward propagation** (computing each layer from the one before, with activations).

⚠️ **GAP: backpropagation** (chain rule through the layers, and how the gradient for each weight is computed).

⚠️ **GAP: activation functions** other than identity and sigmoid, in particular ReLU and softmax for multiclass outputs.

⚠️ **GAP: deep-learning hyperparameters** (number of layers and neurons, learning rate, epochs). The lesson said hyperparameter tuning would come later.

---

## 8. Concept summary

1. The confusion matrix has TP, TN, FP and FN. Every classification metric is a ratio of these four counts.
2. Precision uses predicted positives in its denominator. Recall uses actual positives. F1 is their harmonic mean.
3. Accuracy misleads under class imbalance.
4. ROC plots TPR against FPR over thresholds, and AUC summarises it. AUC 0.5 is random.
5. Standard scaling fits on training data only, to avoid leakage.
6. A perceptron is a weighted sum with a bias and an activation. With identity activation it is linear regression; with sigmoid it is logistic regression.
7. Stacking perceptrons needs non-linear activations to model non-linear boundaries.

---

## 9. Self-test

1. What is the difference between a false negative and a false positive?
2. Which denominator does precision use, and which does recall use?
3. Why is F1 a harmonic mean rather than an arithmetic mean?
4. A model has accuracy 0.95 on a dataset where 95 percent of rows are one class. What should you check?
5. What does an ROC AUC of 0.5 indicate?
6. Why must `StandardScaler` be fitted on the training data only?
7. Why do stacked layers without a non-linear activation add no power?

**Answer key**

1. A false negative is an actual positive predicted negative. A false positive is an actual negative predicted positive.
2. Precision: predicted positives (TP + FP). Recall: actual positives (TP + FN).
3. It is pulled towards the smaller of precision and recall, so it is high only when both are high.
4. Check the confusion matrix and the recall or F1 for the minority class, since the model may be predicting the majority class throughout.
5. The model's scores rank no better than chance. A value below 0.5 means the ranking is inverted.
6. Fitting on test data leaks test information into the training statistics, which inflates the measured performance.
7. The composition of linear maps is a linear map, so the network computes the same function as one layer.

---

## 10. Homework from the session

- Create a heatmap of the correlation matrix for the dataset.
- Create an ROC curve and compute its AUC.
- Explain the difference between macro, micro and weighted averages for the classification report.

---

## 11. Coverage checklist

- [x] Confusion matrix and the four outcomes.
- [x] Accuracy, precision, recall, specificity, FPR, F1.
- [x] Class imbalance caution (accuracy correction noted).
- [x] ROC curve and AUC (with corrections on AUC below 0.5 and integration).
- [x] Logistic regression practical with scaling and fit/transform.
- [x] Perceptron as a weighted sum with activation.
- [x] MLP architecture and parameter counting.
- [ ] Macro, micro and weighted averages (⚠️ homework, added explanation above).
- [ ] Forward propagation, backpropagation, activation functions (⚠️ GAP).
- [ ] Threshold selection and precision–recall curve (⚠️ GAP).
