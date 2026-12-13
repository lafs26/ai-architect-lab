# Revision Notes: LSTM Spam Classifier to Attention and Transformers

**Covers:** the two Learnbay GenAI recordings dated 25 Sep 2026 (LMS lists the date as 25 Sep; player titles read 26 Sep). Matching Drive folders: "26th sep -LSTM" and "26thsep - GENAI INTRO". Drive contents not yet read; these notes are from the transcripts.

**Format:** each topic has a flow or sequence diagram, then a short explanation. Diagrams are Mermaid and render on GitHub. Items marked **Deeper** go beyond the class and are for interview depth.

---

## 1. The big picture

Language models moved through three eras: statistical models over word counts, deep sequence models (RNN, LSTM), and transformer-based large language models. The chain below is the order the concepts build on each other.

```mermaid
flowchart LR
    A[Bag of Words<br/>counts] --> B[TF-IDF<br/>weighted counts]
    B --> C[Word2Vec<br/>dense vectors]
    C --> D[Embedding layer<br/>learned in the model]
    D --> E[RNN<br/>sequential, limited memory]
    E --> F[LSTM<br/>gated memory]
    F --> G[Attention<br/>weights words by relevance]
    G --> H[Self-attention<br/>every word relates to every word, in parallel]
    H --> I[Multi-head attention<br/>several relations at once]
    I --> J[Transformer<br/>architecture built on attention]
    J --> K[LLMs<br/>large transformers, pretrained]
```

The thread running through all of it: a model can only work with numbers, so text must be turned into vectors. Each step changes how those vectors capture meaning.

---

## 2. Text representation

Models need numbers, not words. Bag of words counts how often each vocabulary word appears and ignores order. TF-IDF scales those counts so that words common across all documents count for less. Word2Vec learns a dense vector for each word from the words around it, so similar words get similar vectors. An embedding layer does the same job inside a network: it maps each word ID to a vector whose values are learned during training for the task.

**Deeper.** Bag-of-words and TF-IDF vectors are sparse, with one dimension per vocabulary word. Word2Vec and embeddings are dense, usually tens to hundreds of dimensions. A learned embedding adapts to the task; a pretrained one carries general meaning.

---

## 3. Preprocessing pipeline (spam classifier)

Labels become 0 (ham) and 1 (spam). Null rows are dropped. The message text is X and the label is y. The data is split 80/20 into training and test sets before any text fitting, so the test set never influences the vocabulary.

```mermaid
flowchart LR
    R[Raw messages + labels] --> L[Encode labels<br/>spam=1, ham=0]
    L --> N[Drop nulls]
    N --> S[Split 80/20<br/>train | test]
    S --> T[Fit tokenizer<br/>on TRAIN text only]
    T --> Q[Text to sequences<br/>both sets]
    Q --> P[Pad to length 50]
```

**Deeper.** Fitting any preprocessing step on the full dataset leaks test information. The order is: split, fit on training data, transform both sets with the fitted object.

---

## 4. Tokenizer: building the vocabulary

The tokenizer reads the training text and builds a dictionary. Each word gets an integer ID. It keeps only the 5,000 most frequent words (num_words=5000). It also records how often each word appears. Words outside the vocabulary have no ID.

```mermaid
flowchart TD
    A[Training text] --> B[Count word frequencies]
    B --> C[Keep top 5,000 words]
    C --> D[Assign integer IDs<br/>word_index]
    D --> E[Vocabulary ready]
```

**Deeper.** Production systems use subword tokenizers (byte-pair encoding, WordPiece). Rare words split into pieces, so the vocabulary has fixed size and unseen words can still be represented. The tokenizer is part of the model: serve with the same vocabulary it was trained with.

---

## 5. Text to sequences and padding

Each sentence is converted to a list of word IDs using the vocabulary. LSTMs need equal-length inputs, so each sequence is padded with zeros to length 50. Sequences longer than 50 are truncated. Pre-padding puts the zeros at the front, so real tokens sit at the end, closest to where the final state is read.

```mermaid
flowchart LR
    S1["'I will call'"] --> I1["[1, 30, 19]"]
    I1 --> P1["[0 0 ... 0, 1, 30, 19]<br/>length 50"]
```

Padding carries no meaning. It only makes the shapes match.

**Deeper.** Truncation discards information silently, so measure how many messages exceed the limit before choosing it. Zeros are real inputs unless masked (see section 7).

---

## 6. The model: Embedding, LSTM, Dense

The model is a stack of layers. The sequence passes through each in turn.

```mermaid
flowchart LR
    X[Padded IDs<br/>length 50] --> E[Embedding<br/>5000 words to 32-dim vectors]
    E --> L[LSTM<br/>32 memory units]
    L --> D[Dense 1 unit<br/>sigmoid]
    D --> P[Spam probability 0 to 1]
    P --> T{Above 0.5?}
    T -->|yes| SP[Spam]
    T -->|no| HM[Ham]
```

**Embedding.** Input dimension 5,000 must equal the vocabulary size. Output dimension 32 is the vector length per word. The 32 values are learned during training.

**LSTM.** Reads the sequence one step at a time, updating a memory at each step. Its gates decide what to forget and what to write. Thirty-two units is a balanced default: more units add capacity but also computation and overfitting risk.

**Dense with sigmoid.** One output between 0 and 1, read as the spam probability. The 0.5 threshold is a convention; the right cut-off depends on the cost of each kind of error.

**Deeper: LSTM gates.** Forget gate decides how much old memory to keep. Input gate decides how much new information to write. Output gate decides how much memory to expose. Each is a sigmoid over a learned combination of the current input and the previous state. The cell state is a separate memory path, which is why LSTMs keep long-range information better than plain RNNs.

---

## 7. Training and evaluation

Training runs for five epochs. Each epoch is a full pass over the training set, with weights updated in batches. The sequence of one training step is below.

```mermaid
sequenceDiagram
    participant D as Training data
    participant M as Model
    participant L as Loss
    participant O as Adam optimiser
    loop each batch, each epoch
        D->>M: padded sequences
        M->>M: forward pass, probability per message
        M->>L: predictions vs labels
        L->>O: gradient of loss
        O->>M: update weights
    end
    Note over M: Epoch 1 accuracy about 89.7%, final about 99.5%
```

The model is compiled with binary cross-entropy loss, which fits a two-class sigmoid output. Adam adapts the learning rate for each parameter. Test accuracy was about 98%.

**Deeper: what 98% does not tell you.** Spam is usually imbalanced, so a model that always says ham can score high. Report precision (of messages flagged spam, how many were spam), recall (of real spam, how much was caught), F1, and a confusion matrix. Choose the threshold from the cost of false positives (legitimate mail sent to spam) against false negatives (spam reaching the inbox). A large gap between training and test accuracy signals overfitting; dropout after the LSTM, or early stopping, counters it.

**Deeper: masking.** Zero padding passes through the layers as real input. Setting mask_zero=True tells the layers to skip those positions, saving computation and avoiding the zeros influencing the state.

---

## 8. Why the LSTM was replaced

The RNN had limited memory. The LSTM fixed much of that with gates. But LSTM processes text one word at a time, so it cannot run in parallel. As data and texts grew, three problems appeared: training slowed, context from early words was lost over long inputs, and computation and GPU cost rose. The bottleneck was sequential processing under growing data, not the LSTM's accuracy on short inputs.

```mermaid
flowchart LR
    W1[word 1] --> S1[state 1] --> W2[word 2] --> S2[state 2] --> W3[word 3] --> S3[state 3] --> OUT[output]
```

Each step waits for the one before. Parallel hardware sits idle.

---

## 9. Attention

Attention lets the model read the whole input and weight each word by how relevant it is to the current task, instead of compressing everything into one memory. In "The movie was very good", "movie" and "good" get high weights, "very" a medium one, and "the" a low one. Words such as "the", "and" and "was" carry little information and get small weights.

The weights come from Query, Key and Value. Each word produces a query ("what am I looking for?"), a key ("what do I offer?") and a value ("what information do I pass on?"). The query is compared with every key; the scores are normalised with softmax; the output is the weighted sum of the values.

```mermaid
sequenceDiagram
    participant Q as Query of word i
    participant K as Keys of all words
    participant S as Softmax
    participant V as Values of all words
    Q->>K: dot product with each key
    K->>S: raw scores, scaled by sqrt of key dimension
    S->>V: attention weights summing to 1
    V->>Q: weighted sum of values = output for word i
```

**Deeper.** The formula is softmax(QKᵀ / √d_k) V. Dividing by √d_k keeps the dot products from growing large, which would push softmax into regions with tiny gradients. Q, K and V are learned linear projections of each word's embedding.

---

## 10. Self-attention

In self-attention the queries, keys and values all come from the same sentence. Every word attends to every other word, including itself, and all words are processed at once. This removes the sequential bottleneck of recurrent models.

Example: "The animal didn't cross the road because it was tired." For "it", self-attention scores "animal" high (around 90%) and "road" much lower (around 50 to 60%), so "it" resolves to "animal".

```mermaid
flowchart TD
    S["Sentence: The animal didn't cross the road because it was tired"] --> E[Embed every word]
    E --> QKV[Each word gets Q, K, V]
    QKV --> SC[Every word scores every other word, in parallel]
    SC --> W[Weights per word]
    W --> O[Context-aware vector for every word]
```

**Deeper.** In decoder LLMs, self-attention is masked so each word sees only earlier words, which makes next-token generation possible. Encoders such as BERT attend in both directions. Cross-attention lets a decoder attend to encoder output.

---

## 11. Multi-head attention

Multi-head attention runs several self-attention operations at once, each with its own Q, K and V projections. Different heads can capture different relations, such as grammar, position or meaning. Their outputs are concatenated and projected back to the model width.

```mermaid
flowchart LR
    X[Input embeddings] --> H1[Head 1<br/>Q K V]
    X --> H2[Head 2<br/>Q K V]
    X --> H3[Head 3<br/>Q K V]
    H1 --> C[Concatenate]
    H2 --> C
    H3 --> C
    C --> P[Linear projection] --> O[Output]
```

---

## 12. The transformer

The transformer is the architecture; self-attention is the mechanism; LLMs are large trained transformers. A transformer stacks blocks. Each block has self-attention, a feed-forward network, residual connections and layer normalisation.

```mermaid
flowchart TD
    IN[Tokens] --> EMB[Embedding + positional encoding]
    EMB --> ATT[Multi-head self-attention]
    ATT --> ADD1[Add and normalise]
    ADD1 --> FF[Feed-forward network]
    FF --> ADD2[Add and normalise]
    ADD2 --> OUT[Next block, or output head]
```

**Deeper.** Self-attention alone ignores order; "dog bites man" and "man bites dog" look identical to it. Positional encoding adds order information to the embeddings. Encoder-only models (BERT-style) suit understanding; decoder-only models (GPT-style) suit generation; encoder-decoder models suit translation.

---

## 13. From pretraining to a usable LLM

Pretraining teaches general language by predicting tokens over very large text. Decoders predict the next token; encoders predict masked tokens. Fine-tuning adapts the pretrained model to a narrower task with labelled data. Instruction tuning and reinforcement learning from human feedback turn a base model into an assistant. Most engineers use a pretrained model through an API, adding prompting, retrieval or fine-tuning, rather than training from scratch.

```mermaid
flowchart LR
    D[Very large text] --> PT[Pretraining<br/>next-token prediction]
    PT --> BASE[Base model]
    BASE --> FT[Fine-tuning<br/>labelled task data]
    FT --> IT[Instruction tuning<br/>and feedback]
    IT --> APP[Assistant model used via API]
```

---

## 14. How an LLM generates text

Generation is a loop: tokenise the prompt, predict a distribution over the next token, choose one, append it, and repeat until a stop condition.

```mermaid
sequenceDiagram
    participant U as User prompt
    participant T as Tokenizer
    participant M as LLM
    participant S as Sampler
    U->>T: text
    T->>M: token IDs
    M->>S: probability per candidate token
    S->>M: chosen token appended to context
    M->>S: next distribution (repeat)
    S->>U: decoded text
```

Example: "I like to drink ___ every evening" gives coffee, tea and milk high probability; the context decides the ranking. Temperature controls randomness: low values give steadier output, which suits evaluation.

**Deeper: known failure modes.** Hallucination (fluent but wrong answers). Knowledge cutoff (no knowledge of events after training). Privacy (data sent to a hosted API). Bias from training data. Mitigations: retrieval (RAG) with citations, output checks and evaluation sets, redaction before sending data, and cost limits, since API usage is metered by tokens.

---

## 15. Setup troubleshooting as a decision flow

```mermaid
flowchart TD
    A[Import fails] --> B{Error or warning?}
    B -->|warning, import works| C[Ignore]
    B -->|module not found| D[pip install, restart kernel]
    B -->|kernel crashes| E[Check Python version<br/>use a separate environment]
    E --> F[Switch notebook to new kernel<br/>open a fresh notebook]
    D --> G{Still failing?}
    G -->|pandas mismatch| H[Install compatible pandas]
    G -->|Colab| I[Restart runtime, re-import]
```

**Deeper.** Record working Python and package versions. Pin them in a requirements file and use one environment per project.

---

## 16. Interview checklist

- Why LSTM was replaced: sequential processing and memory limits did not scale with data. LSTM itself was not wrong.
- Tokenizer gives IDs; embedding gives learned vectors. They are different steps.
- Padding makes lengths equal; truncation discards information.
- Attention weights words by relevance; self-attention relates every word to every other in parallel.
- Transformer is the architecture; self-attention is the mechanism; LLMs are large trained transformers.
- BERT is for understanding (encoder); GPT is for generation (decoder).
- Pretraining versus fine-tuning; hallucination, cutoff and privacy as the main risks.
- Evaluate beyond accuracy: precision, recall, F1, threshold choice.

---

## 17. Open items

- Confirm the date (25 Sep in the LMS list; 26 Sep in player titles).
- Read the Drive folders "26th sep -LSTM" and "26thsep - GENAI INTRO" once signed in to Google, to add exact code lines.
- Next class (multi-head attention, positional encoding, QKV in depth) needs its notes.
