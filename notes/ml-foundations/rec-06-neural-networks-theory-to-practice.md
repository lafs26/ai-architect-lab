# Recording 06: Neural Networks, Forward and Backward Propagation, and a Keras Regression Model

**Course:** Learnbay / Learnvista GenAI, ML and DL basics module.
**LMS title:** 6- Neural_Networks_From_Theory_to_Practice (video). A PDF with the same title sits alongside it.
**Date:** the session is marked "26" in the chat, with no month given in the transcript. Confirm the date from the Drive folder.
**Status:** full transcript read (about 116,000 characters). The opening section is doubts and admin. The closing section is the Colab setup and a poll. Neither is course content beyond what is written below.

> **Legend.** ⚠️ **GAP** marks a topic introduced but not finished, or one needed for interviews that was not covered. **Correction or clarification** marks a statement in the lesson that is wrong or needs a qualifier. **Added explanation** marks material written for revision that the lesson did not teach.

---

## 1. Recap: the perceptron as a building block

A perceptron computes z = Σ wᵢxᵢ + b and then an activation y = f(z). With the identity activation it is linear regression. With the sigmoid it is logistic regression. A single perceptron draws one boundary, so it fails on data that is not linearly separable. Stacking perceptrons in layers (a multilayer perceptron, MLP) is the step that lets a network represent more complex functions.

**Correction or clarification (the activation matters).** The lesson's stacking argument needs non-linear activations between layers. Without them the whole network is one linear map (see recording 5). The lesson introduced this point only indirectly, through the sigmoid and ReLU discussion later in the session.

---

## 2. Counting parameters in a fully connected network

The lesson's network: four inputs, a hidden layer of three perceptrons, a hidden layer of two, and one output. Each layer is dense (fully connected) to the next.

- Layer 1: inputs × neurons + neurons = 4 × 3 + 3 = 15
- Layer 2: 3 × 2 + 2 = 8
- Output layer: 2 × 1 + 1 = 3
- Total: 26 trainable parameters

Notation used in the lesson: w^k_ij is the weight in layer k from neuron j of the previous layer to neuron i of layer k. The bias for neuron i in layer k is b^k_i. Outputs are written O^k_i (or A^k_i in the research-paper style).

```mermaid
flowchart LR
    X[Input vector x] --> L1[Layer 1: W1 times x plus b1, then activation]
    L1 --> L2[Layer 2: W2 times a1 plus b2, then activation]
    L2 --> L3[Output: W3 times a2 plus b3, then sigmoid for binary]
    L3 --> YH[y_hat]
```

**Added explanation (matrix form).** Stacking the neurons of one layer as a matrix lets all the neurons be computed at once with a single matrix multiply and a bias vector. The lesson showed the transpose needed to make the shapes line up (the weight matrix is arranged so that each row holds one neuron's weights). The vectorised form is the reason libraries are fast.

---

## 3. Forward propagation

Forward propagation is the sequence of layer computations from the input to the output. Each layer's output is the input of the next layer:

a⁰ = x
a¹ = f(W¹ a⁰ + b¹)
a² = f(W² a¹ + b²)
y_hat = σ(W³ a² + b³)

The lesson wrote this compactly and called it forward propagation. The point to remember for interviews is that forward propagation only computes outputs. It does not change any weight.

```mermaid
sequenceDiagram
    participant X as Input x
    participant L1 as Layer 1
    participant L2 as Layer 2
    participant O as Output
    participant LS as Loss
    X->>L1: a0 = x
    L1->>L2: a1 = f(W1 a0 + b1)
    L2->>O: a2 = f(W2 a1 + b2)
    O->>LS: y_hat, compare with y
```

---

## 4. One epoch and backward propagation

The lesson's cycle: forward pass, loss, then the weights are updated by gradient descent using the gradients from the backward pass.

**Correction or clarification (epoch).** The lesson said "an epoch is one forward and one backward pass" and also "epoch is iteration only". Both are incomplete. An epoch is one full pass over the training dataset. Within an epoch, the data is usually split into mini-batches, and each batch gives one forward pass, one backward pass and one weight update. So one epoch contains many iterations when the batch size is smaller than the dataset.

**Correction or clarification (early stopping).** The lesson said gradient descent stops "when the weights stop changing" and that callbacks decide when to stop. Early stopping as used in Keras monitors a validation metric (for example validation loss) and stops when it no longer improves for a set number of epochs (the patience). It does not monitor the weights.

```mermaid
flowchart LR
    F[Forward pass: compute y_hat] --> LO[Compute loss L]
    LO --> B[Backward pass: gradients dL/dW and dL/db]
    B --> U[Update each weight and bias with gradient descent]
    U --> F
```

### 4.1 The small network worked by hand

The lesson used two inputs, two hidden neurons and one output with MSE loss. The gradient of the loss with respect to each parameter is found by the chain rule along the path from the loss back to that parameter. For example, for an output weight:

∂L/∂W²₁₁ = (∂L/∂y_hat) × (∂y_hat/∂W²₁₁)

For a weight in the first layer, the path goes through the second layer:

∂L/∂W¹₁₁ = (∂L/∂y_hat) × (∂y_hat/∂a²₁) × (∂a²₁/∂a¹₁) × (∂a¹₁/∂W¹₁₁)

The update rule is the one from linear regression:

W_new = W_old − η × ∂L/∂W

**Added explanation (memoisation).** The terms (∂L/∂y_hat) and the other shared factors are reused for many weights. Storing them once and reusing them is the reason backpropagation is efficient. The lesson called this memoisation. In standard usage it is caching of intermediate values.

**Correction or clarification (parallelism).** The lesson said all weights update simultaneously because "we are using all the cores" of the CPU. The parallel work happens inside the matrix operations (vectorised computation on CPU or GPU). Each weight's gradient is computed from shared intermediate values, and the updates can then be applied together.

**Correction or clarification (the "memory" figure).** The lesson said backpropagation needs "480 bytes" of memory. No such figure is given for the general case and it is not reproduced here.

---

## 5. Activation functions and vanishing gradients

The sigmoid squashes its input into (0, 1). Its derivative is at most 0.25 and becomes very small when the input is large in magnitude. In a deep network the gradient is a product of many such factors, so it shrinks layer by layer. This is the vanishing gradient problem. The lesson described it as "a very small change in the update".

**Added explanation (sigmoid derivative).** σ′(z) = σ(z)(1 − σ(z)). At z = 0 this is 0.25. For large |z| it approaches 0.

The lesson said tanh and sigmoid "stopped" deep learning until ReLU appeared. That is an overstatement. Vanishing gradients were the main obstacle, and the remedies were a combination of ReLU, better weight initialisation, normalisation and residual connections. ReLU, f(z) = max(0, z), has derivative 1 for positive inputs, so gradients do not shrink on that path.

**Correction or clarification (dying ReLU).** Neurons whose input is always negative output 0 and receive zero gradient, so they can stop learning. This is the "dying ReLU" problem, which the lesson named without explanation.

⚠️ **GAP: activation functions beyond sigmoid and ReLU.** Softmax (for multiclass outputs), tanh (derivative and range), leaky ReLU and GELU were named but not covered.

⚠️ **GAP: weight initialisation.** The lesson said weights start random and did not explain why. Schemes such as Xavier/Glorot and He initialisation set the scale of the random values to keep gradients stable.

---

## 6. Loss for classification and regression

For regression, the lesson used MSE (mean squared error) with a linear output.

For binary classification with one sigmoid output, the matching loss is binary cross-entropy (log-loss), as recording 4 derived. The lesson said "if yes or no, change it to sigmoid" but did not change the loss.

**Correction or clarification (the loss must match the output).** The lesson changed only the output activation for the classification case. The loss must change as well: MSE on a sigmoid output trains poorly because its gradient is small when the output is confidently wrong. Use binary cross-entropy for two classes and categorical cross-entropy with softmax for more than two.

---

## 7. Keras regression model

The model in the practical (a placement or admissions dataset with about 400 rows and nine columns after dropping the serial number) has:

- Dense layer, 7 neurons, input dimension 7, ReLU activation
- Dense layer, 7 neurons, ReLU activation
- Dense layer, 1 neuron, linear activation (the output)

Parameter count (Keras reports the same numbers):
- Layer 1: 7 × 7 + 7 = 56
- Layer 2: 7 × 7 + 7 = 56
- Output: 7 × 1 + 1 = 8
- Total: 120

The model is compiled with `loss='mean_squared_error'` and `optimizer='adam'`, then fitted with `model.fit(X_train, y_train, epochs=…)`.

```mermaid
flowchart LR
    IN[7 input features] --> D1[Dense 7, ReLU]
    D1 --> D2[Dense 7, ReLU]
    D2 --> OUT[Dense 1, linear]
    OUT --> MSE[MSE loss]
    MSE --> ADAM[Adam optimiser updates weights]
```

**Correction or clarification (Adam).** The lesson called Adam "super improved gradient descent" and "state of the art". Adam keeps running averages of the gradient (momentum) and of its square, and it scales each parameter's step size by those averages. It is an adaptive method, and it is a common default, but "state of the art" is not a fixed claim. Other optimisers (SGD with momentum, RMSprop, AdamW) are used depending on the task.

**Correction or clarification (`loss` and `val_loss`).** The lesson said "val loss is training error, loss is testing error". This is wrong. In Keras, `loss` is the training loss averaged over each epoch. `val_loss` is the loss on the validation split (rows held out from training). The test set is kept for a final check and is not used during fitting. Use `validation_split` or a validation set to see overfitting.

**Correction or clarification (epochs).** The lesson showed that after about 10 epochs the validation and training losses stopped separating, and suggested setting the epoch count to 10. That is a reasonable reading of one run, but it is not an optimal number. Early stopping with patience is the usual method.

**Correction or clarification (more neurons means more accuracy).** The lesson said increasing neurons or layers can improve accuracy and that "more is not always better" in the same breath. Both are true; capacity without regularisation overfits.

**Correction or clarification (no underfitting in deep learning).** The lesson said deep learning has "no underfitting problem". A network with too few units or too few epochs can underfit. Overfitting is the more common issue in practice, but underfitting is possible.

**Scaling.** The lesson used MinMaxScaler, with the formula (x − min) ÷ (max − min), and recommended scaling for neural networks. Fit the scaler on the training data and transform the test data, as in recording 5.

⚠️ **GAP: model evaluation in Keras.** `model.evaluate` on a test set, and choosing the metric (for example MAE alongside MSE) for a regression model, were not covered.

---

## 8. Sequential models and the Keras API

- `Sequential` is a stack of layers, one after another. The lesson mentioned the functional API as an alternative and deferred it.
- `Dense` is a fully connected layer.
- `Flatten` converts a multi-dimensional input (for example an image) into a vector. It was named for the next session (MNIST digit classification).

The lesson used Colab with a GPU runtime. The GPU speeds up the matrix multiplications. The Keras API is built on TensorFlow.

---

## 9. Perceptron in practice (a correction)

The lesson said perceptrons are "never used" in machine learning. The statement is too strong. The perceptron is still implemented in scikit-learn as `Perceptron`, it is historically important, and it is the root of modern neural networks. What the lesson meant is that a single perceptron is not a strong classifier for non-linear data, which is correct.

---

## 10. Interpretability and monitoring (discussion only)

The session discussed whether neural-network decisions can be explained. The lesson's point is that individual weights are hard to interpret, while outputs for given inputs can be checked and monitored. Monitoring and observability are important in production. These are discussion points, not taught methods, and are not summarised further here.

---

## 11. Concept summary

1. A multilayer perceptron applies dense layers with non-linear activations, each layer feeding the next.
2. Forward propagation computes the output. Backpropagation computes gradients with the chain rule, reusing shared terms.
3. One epoch is one pass over the training data. It contains one or more mini-batch updates.
4. Sigmoid saturates and its gradient shrinks, which causes vanishing gradients in deep stacks. ReLU reduces this.
5. The loss must match the output: MSE for regression, cross-entropy for classification.
6. In Keras, `loss` is the training loss and `val_loss` is the validation loss.
7. Early stopping monitors a validation metric and stops when it stops improving.

---

## 12. Self-test

1. How many parameters does a dense layer with 7 inputs and 7 neurons have?
2. What is one epoch?
3. Why does a sigmoid in a deep network slow learning?
4. What does `val_loss` measure in Keras?
5. Which loss goes with a single sigmoid output for binary classification?
6. Why does stacking layers without an activation add no power?

**Answer key**

1. 7 × 7 weights plus 7 biases = 56.
2. One full pass over the training dataset.
3. Its derivative is at most 0.25 and small for large inputs, so the product of gradients across layers shrinks.
4. The loss on the held-out validation split.
5. Binary cross-entropy (log-loss).
6. The composition of linear maps is a linear map.

---

## 13. Coverage checklist

- [x] Perceptron to MLP, layer notation, parameter counts (26 and 120).
- [x] Forward propagation.
- [x] Backpropagation with the chain rule and shared-term reuse.
- [x] Epoch (with the correction).
- [x] Sigmoid and ReLU; vanishing gradient.
- [x] MSE loss and Adam optimiser (with corrections).
- [x] Keras model building, compile and fit; `loss` versus `val_loss` (corrected).
- [ ] Softmax and multiclass cross-entropy (⚠️ GAP).
- [ ] Weight initialisation, regularisation, dropout (⚠️ GAP).
- [ ] Mini-batches, batch size and early stopping in code (⚠️ GAP, partly deferred).
- [ ] MNIST digit classification, Flatten, CNN (deferred to the next session).
