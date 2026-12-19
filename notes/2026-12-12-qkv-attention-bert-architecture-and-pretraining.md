# 12 Dec 2026: Query, Key, Value, Contextual Embeddings, and BERT Architecture and Pre-training

**Lesson date:** 12 Dec 2026 (the lesson's own date reference, and the Drive folder "12th dec QKV & BERT")
**LMS recording:** 41 (transcript read to the end, 113,626 characters)
**Follows:** notes/2026-12-05-transformers-autoregressive-vs-autoencoding-and-attention-history.md (recording 40)
**Covers:** static versus contextual embeddings; the query, key and value (QKV) matrices; dot-product attention scores, softmax weights, and the contextual output; why QKV is used; learned parameters; BERT base and large; the three BERT embeddings (token with WordPiece, segment, position); masked language modelling with the 80/10/10 rule; next sentence prediction; the transformer evaluation metrics were deferred to 13 Dec.

> **Legend.** ⚠️ **GAP** marks an important topic this lesson did not cover or left open. **Correction or clarification** marks a statement in the lesson that is wrong, loose, or needs a qualifier.
> **Transcript note:** the auto-generated transcript mis-hears some words ("halogenation" for "hallucination" was a side comment). The lesson's arithmetic example was garbled in the room; the corrected version is in §6.

---

## 1. Static and contextual embeddings

- **Static embedding:** the vector looked up for a token from the embedding table. Every occurrence of the same spelling gets the same vector. The word "python" in "python is a programming language" and in "the python is crawling" starts with the same vector.
- **Contextual embedding:** the vector a token has after it passes through attention layers, which mix in information from the other tokens. The same word gets different vectors in different sentences.

```mermaid
flowchart LR
    T[Token: python] --> S[Static embedding lookup: same vector everywhere]
    S --> A[Self-attention: mix in context from other tokens]
    A --> C1[Contextual vector: animal sense]
    A --> C2[Contextual vector: programming sense]
```

**Correction or clarification (the word "python" in the room).** The lesson's first example used the two sentences "He got bit by a python" and "Python is my favorite programming language". That is a sound example. The lesson also wrote "python is crawling", which is the same word used for a snake. Keep the examples apart in your notes.

**Correction or clarification (where the static vector ends).** The lesson described the static embedding as "the original actual embedding of the word". Strictly, it is the input vector before the first attention layer. It is not the final meaning of the token.

---

## 2. Query, key and value

Each token gets three vectors, computed from its current embedding by multiplying with three learned weight matrices:

```
q_i = x_i W_Q      k_i = x_i W_K      v_i = x_i W_V
```

The lesson's gloss:
- **Query:** what this token is looking for ("who bit the man?" asks for the subject of "bit").
- **Key:** what each token offers, the features it can be matched on.
- **Value:** the information that is passed on once a token has been selected.

The lesson's multiple-choice analogy: the query is the question, the keys are the options, and the value is the chosen answer's content.

**Correction or clarification (where Q, K and V come from).** The lesson said the Q, K and V "boxes" are updated by backpropagation. That is right for the weight matrices W_Q, W_K and W_V, which are parameters. The vectors q, k and v are not parameters. They are computed for each token, in each forward pass, from that token's embedding. Keep the two apart.

**Correction or clarification (the matrices are per head).** The lesson described one set of three matrices. In multi-head attention, each head has its own W_Q, W_K and W_V.

---

## 3. Attention scores, softmax, and the contextual output

For one token and one head, the steps are:

1. Compute the dot product of the query with each key. This gives a raw score for every token in the sequence.
2. Scale the scores by the square root of the key dimension (the lesson did not cover this step).
3. Pass the scores through softmax. This turns them into weights between 0 and 1 that sum to 1.
4. Multiply each weight by its value vector and sum. The result is the new contextual vector for the token.

```mermaid
sequenceDiagram
    participant X as Token embeddings x1..xn
    participant P as Projections (W_Q, W_K, W_V)
    participant S as Scores (Q times K transpose)
    participant W as Softmax weights
    participant O as Contextual output
    X->>P: x_i times W_Q, W_K, W_V
    P->>S: q_i dot k_j for every j
    S->>W: scale, then softmax per row
    W->>O: sum of weight times v_j
    O-->>X: new contextual vector for each token
```

The lesson's worked example: "Python executes quickly" and "Python crawls quickly" with made-up attention weights. The same word, Python, received a different share of attention in each sentence (50 percent and 40 percent, in the lesson's numbers), which is why its contextual vector differs.

**Correction or clarification (the example numbers).** The weights in the lesson were invented to show the idea (for example, 0.5, 0.3 and 0.2). The lesson said this itself. Do not quote them as results.

**Correction or clarification ("every word is processed in parallel").** The lesson said every word is processed in parallel. True for one layer. Layers still run one after another, so the depth is sequential even though the tokens within a layer are parallel.

⚠️ **GAP: the scaling factor.** The lesson omitted the division by the square root of the key dimension. Without it, the dot products grow with dimension and softmax saturates, which weakens gradients. The formula is `Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V`. This is the form to write in an interview.

---

## 4. Why QKV rather than one matrix

The lesson's reasons:
- Separate projections let the model learn different relations (syntactic, semantic) in different spaces.
- Several heads, each with its own projections, learn different patterns in parallel.
- A single fixed embedding comparison would give one fixed way of relating tokens.

The point to say in an interview: QKV turns one embedding into three roles, so that matching (query against key) and content (value) can be learned separately.

---

## 5. Where the learned parameters sit

The lesson's answer to "what is the 110 million?": the total learned parameters of the BERT base model. These include:
- the token, segment and position embedding tables,
- the W_Q, W_K and W_V matrices in every head of every layer,
- the output projection and the feedforward weights,
- biases and layer normalisation parameters.

The lesson's notebook analogy: an empty notebook that fills up as the model trains. The parameters start random (or near zero) and are updated by gradient descent and backpropagation.

**Correction or clarification (the feedforward and output projections).** The lesson mentioned QKV and the embedding tables, and only briefly mentioned the feedforward network. Both the output projection after the heads and the two feedforward matrices are parameters. In BERT base they are a large share of the 110 million.

**Correction or clarification ("parameters are weights, not words").** The lesson's correction stands: a parameter is a number that is learned, not a word.

---

## 6. BERT base and BERT large

| | BERT base | BERT large |
|---|---|---|
| Encoder layers | 12 | 24 |
| Attention heads per layer | 12 | 16 |
| Hidden size (vector dimension per token) | 768 | 1024 |
| Parameters (lesson's figures) | 110 million | 340 million |

**Correction or clarification (layers and heads are separate).** The lesson said "12 attention heads means 12 layers stacked on top of each other". That is wrong. 12 is the number of layers and also the number of heads per layer. Layers are stacked. Heads run in parallel inside a layer. The two numbers are both 12 in BERT base, which is why the mix-up is easy.

**Correction or clarification (the MLM arithmetic).** In the room the lesson said that 15 percent of 1,000 tokens is 850. That is wrong. 15 percent of 1,000 is 150. Of those 150, 80 percent (120) are replaced with the mask token, 10 percent (15) are replaced with a random token, and 10 percent (15) are left unchanged.

---

## 7. BERT input: three embeddings

BERT adds three embeddings for each token and sums them to form the input.

```mermaid
flowchart TD
    subgraph Sentence
        A["I am learning GenAI."]
        B["BERT is powerful."]
    end
    A --> T[WordPiece tokens with special tokens]
    B --> T
    T --> TE[Token embedding: vocabulary lookup]
    T --> SE[Segment embedding: sentence A or B]
    T --> PE[Position embedding: order in the sequence]
    TE --> SUM[Sum of the three]
    SE --> SUM
    PE --> SUM
    SUM --> ENC[12 or 24 encoder layers]
```

**Special tokens.** `[CLS]` is added at the start of the input. Its final hidden state is commonly used for classification. `[SEP]` marks the end of each sentence.

**WordPiece.** A subword tokenizer with a vocabulary of about 30,000 pieces. A word that is in the vocabulary stays whole. A word that is not is split into known pieces, and the continuation pieces are marked with `##`. The lesson's example: "pretraining" splits into "pre", "train" and "##ing". The lesson's "un + happiness" example is illustrative.

**Correction or clarification (the marking of subwords).** The lesson wrote the continuation marker as a hash or slash. The BERT convention is two hash signs, `##`.

**Correction or clarification (WordPiece and stemming).** The lesson compared WordPiece to stemming and lemmatisation. They are related but not the same. Stemming and lemmatisation reduce a word to a base form using rules or a dictionary. WordPiece splits words into pieces learned from a corpus, and the pieces need not be linguistic morphemes.

**Correction or clarification (positional embeddings in BERT).** The lesson described positional encoding in general. BERT uses learned position embeddings, one vector per position up to a maximum length (512). The original transformer used fixed sinusoidal encodings. Name this difference if asked.

**Segment embedding.** Adds a vector for sentence A or sentence B. It lets the model tell two sentences apart in a pair.

⚠️ **GAP: the sequence length limit.** BERT's learned positions stop at 512 tokens. The lesson did not say what happens to longer inputs (they are truncated or chunked). This matters for RAG chunk sizes.

---

## 8. Masked language modelling (MLM)

BERT is pre-trained on two objectives. The first is MLM:
1. Select 15 percent of the input tokens.
2. Of the selected tokens, replace 80 percent with `[MASK]`, replace 10 percent with a random token, and leave 10 percent unchanged.
3. Train the model to predict the original token at every selected position.

```mermaid
sequenceDiagram
    participant In as Input tokens
    participant Sel as Select 15 percent
    participant Rule as 80 / 10 / 10 rule
    participant Model as BERT encoder
    participant Loss as Prediction loss
    In->>Sel: pick 15 percent of positions
    Sel->>Rule: 80 percent to [MASK]
    Sel->>Rule: 10 percent to random token
    Sel->>Rule: 10 percent unchanged
    Rule->>Model: masked input (both directions visible)
    Model->>Loss: predict original token at each selected position
```

The lesson's reasons for the 80/10/10 split:
- The 80 percent teaches the model to fill gaps.
- The 10 percent random teaches it to cope with wrong words.
- The 10 percent unchanged teaches it to predict even when the token is visible, which stops the model relying on the presence of `[MASK]`.

**Correction or clarification (the reason for the unchanged 10 percent).** The lesson's explanation is right in outline. The stronger reason is that `[MASK]` never appears during fine-tuning or inference, so the model must not learn to depend on it alone.

**Correction or clarification (the lesson's example of random tokens).** The lesson's example "Python is a X Y A B C language" is an extreme random replacement. In training, the random token is drawn from the vocabulary, so it is a real word or subword. The point stands.

⚠️ **GAP: how the loss is computed.** The lesson did not say that the loss is computed only on the selected 15 percent, which is why MLM is slower to learn than next-token prediction.

---

## 9. Next sentence prediction (NSP)

The second pre-training objective is binary. The model receives two sentences, with `[SEP]` between them, and predicts whether sentence B follows sentence A in the original text. In the lesson's example, "I went to the restaurant. I ordered a pizza." is a positive pair, and "I went into the restaurant. The river is flowing." is a negative pair.

**Correction or clarification (the activation function).** The lesson said BERT's activation moved from sigmoid to ReLU to GELU. The part that is correct: BERT uses GELU in its feedforward layers. The sigmoid and ReLU part is not a history of BERT. The original transformer used ReLU. NSP uses a classifier on the `[CLS]` output, not a sigmoid.

**Correction or clarification (NSP's status).** The lesson presented NSP as a standard part of BERT. Later work (RoBERTa, 2019) found that dropping NSP did not hurt and sometimes helped. Name this if the interviewer asks about BERT's training.

⚠️ **GAP: the BERT fine-tuning recipe.** The lesson planned to fine-tune BERT in the next session. It did not show how the `[CLS]` vector is used for classification, or how the classifier head is added.

---

## 10. Concept summary

1. A static embedding is the input vector for a token. A contextual embedding is the output after attention.
2. Q, K and V are computed from each token using three learned matrices, one set per head.
3. Attention = softmax of scaled query-key scores, used to weight the values. Include the square-root scaling.
4. BERT base has 12 layers and 12 heads per layer, with hidden size 768 and about 110 million parameters. BERT large has 24 layers, 16 heads and hidden size 1024, with about 340 million.
5. BERT's input is the sum of token, segment and position embeddings. Tokens come from WordPiece with `[CLS]` and `[SEP]`.
6. MLM selects 15 percent of tokens, with an 80/10/10 replacement rule.
7. NSP predicts whether sentence B follows sentence A.
8. BERT is an encoder model and is bidirectional, so it is suited to understanding tasks, not open-ended generation.

---

## 11. Self-test

1. What is the difference between a static and a contextual embedding?
2. Which of Q, K and V are parameters, and which are computed per token?
3. What does softmax do to the attention scores?
4. Why do we scale the dot products?
5. What is the difference between layers and heads in BERT base?
6. What are the three embeddings BERT adds, and what does each encode?
7. How does WordPiece handle a word missing from its vocabulary?
8. In MLM, what do the 80, 10 and 10 percent stand for?
9. Why are 10 percent of the selected tokens left unchanged?
10. What does NSP predict?

**Answer key**

1. A static embedding is the lookup vector, the same for each occurrence of a token. A contextual embedding is the vector after attention, which depends on the surrounding tokens.
2. W_Q, W_K and W_V are parameters. q, k and v are computed per token.
3. It turns the scores into weights between 0 and 1 that sum to 1.
4. Large dot products push softmax into a region with very small gradients. Dividing by the square root of the key dimension keeps the scores in a useful range.
5. Layers are stacked (12 in base). Heads run in parallel inside each layer (12 in base).
6. Token embedding (the vocabulary entry), segment embedding (which sentence), position embedding (where in the sequence).
7. It splits the word into smaller known pieces, marking continuation pieces with `##`.
8. 80 percent are replaced with `[MASK]`, 10 percent with a random token, and 10 percent are unchanged.
9. So that the model does not learn to depend on the `[MASK]` token, which does not appear at inference time.
10. Whether sentence B follows sentence A in the original text.

---

## 12. Hands-on exercises

**Exercise 1: Attention by hand (30 minutes).** Take three tokens with 2-dimensional embeddings. Compute Q, K and V with fixed matrices, then the scaled scores, softmax weights and contextual vectors.
- Pass: you can name the source of every number at each step.

**Exercise 2: Static versus contextual (20 minutes).** Load a BERT model. Get the vector for "python" in two sentences and compare them with cosine similarity. Compare with a static embedding table.
- Pass: you can show the contextual vectors differ and the static ones do not.

**Exercise 3: WordPiece (20 minutes).** Tokenize five words, including two rare ones, with a BERT tokenizer.
- Pass: you can explain each `##` piece.

**Exercise 4: MLM (30 minutes).** Mask 15 percent of a 100-token sentence using the 80/10/10 rule. Count the masked, random and unchanged tokens.
- Pass: for a 100-token input, about 15 positions are selected, about 12 are replaced with `[MASK]`, and about 1 or 2 each are random and unchanged. The exact split depends on the random draw, and you can say why the rule is applied to the selected positions only.

**Exercise 5: Architecture table (20 minutes).** From a BERT model card, write the layer count, head count, hidden size and parameter count for base and large.
- Pass: the numbers match the lesson's table, or you can explain the difference.

---

## 13. Source gaps and open questions

- The lesson date is from the LMS index and the lesson's own reference. Confirm it.
- The lesson said the evaluation metrics for transformers would be covered on 13 Dec. Recording 42.
- The lesson said the QKV slides and the PDF would be uploaded to the Drive folder. Check.
- The lesson's student answer on data exposure (RAG and hosted LLM providers) is covered in §14.
- The lesson gave parameter counts for closed models (for example, estimates in the trillions). These are not disclosed by the vendors. Treat them as unverified and do not cite them.

---

## 14. Data exposure in RAG (a student question)

A student asked whether using a hosted LLM exposes internal data. The lesson's answer, in outline:
- In RAG, the model receives the user question, the retrieved chunks, and the system instruction. Not the whole document store.
- Sending data to a provider does not mean the provider trains on it. This depends on the provider's terms and API settings.
- Protection options the lesson named: access controls, and personal-identifier masking before the data is sent.

⚠️ **GAP: data governance.** The lesson did not cover retention settings, data-processing agreements, on-premises or private-endpoint deployment, or how to check a provider's terms. For a regulated client, these decide whether a hosted model is allowed at all.

---

## 15. Coverage checklist

- [x] Recording 41 transcript read to the end.
- [x] Static and contextual embeddings, with the python example.
- [x] Q, K and V, with the parameter correction.
- [x] Scores, softmax, contextual output, with the scaling gap.
- [x] BERT base and large, with the layer and head correction.
- [x] Three BERT embeddings, WordPiece, with the positional and `##` corrections.
- [x] MLM and the 80/10/10 rule, with the arithmetic correction.
- [x] NSP, with the activation and NSP-status corrections.
- [x] Data exposure question.
- [ ] Transformer evaluation metrics (recording 42, 13 Dec).
- [ ] Slides and interview question sheet in Drive to check.
