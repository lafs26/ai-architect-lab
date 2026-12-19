# 26 Sep 2026: From LSTM to Attention, Transformers and LLMs (GenAI intro)

**Lesson date:** 26 Sep 2026 (morning IST class; the instructor took a break at about 10:15 and wrapped up near 11:40, with the recording running 3 h 32 min)
**LMS recording:** Recording 22, "Generative_AI_and_Transformer_Fundamentals" (duration 3:32:17)
**Drive folder:** "26thsep - GENAI INTRO" (not yet read; see Coverage and gaps)
**Source used:** LMS auto-transcript, timestamped, read in full (730 lines)
**Status:** Concept notes. Transcript errors are corrected quietly where obvious, and every real correction is labelled **Correction**.

---

## 1. Lesson scope and how it fits

This session closed the classical sequence-model story and opened the GenAI track. It covered, in order:

1. Why LSTMs struggled with long text.
2. Attention, and why it helped.
3. Self-attention and the Query, Key, Value (QKV) mechanism.
4. Multi-head attention (introduced, not finished).
5. The Transformer as an architecture, and how it differs from the concepts above.
6. What an LLM is, and why it followed the Transformer.
7. BERT versus GPT (encoder versus decoder, understanding versus generation).
8. Next-word prediction, tokenisation and embeddings at a high level.
9. Pre-training versus fine-tuning, and why most people use pre-trained models.
10. LLM drawbacks: hallucination, safety, privacy, cutoff dates, bias.
11. Course logistics: prompt engineering next, OpenAI API setup.

The instructor said the Transformer internals (encoder and decoder layers, positional encoding, feed-forward blocks, detailed QKV maths) would come later. This session is a map. Treat it as the skeleton for the later lessons.

```mermaid
flowchart LR
    A[ANN and CNN] --> B[RNN]
    B --> C[LSTM]
    C -->|long text fails| D[Attention]
    D -->|sequential, still slow| E[Self-attention]
    E -->|one view only| F[Multi-head attention]
    F --> G[Transformer architecture]
    G --> H[LLMs: GPT, BERT, Gemini, Claude]
```

---

## 2. Why LSTM was not enough

Recurrent networks (RNN, LSTM) read a sentence one token at a time. Each step passes a hidden state forward, so the sentence is compressed into a single running memory.

LSTM improved on the plain RNN with gates that decide what to keep and what to forget. It still had three problems, which the instructor listed as the drawbacks to know:

- **Long-range memory loss.** When a text gets long, the first words lose influence by the time the model reaches the end. Context is lost.
- **Compression pressure.** Everything has to fit into one state, so the model cannot look back directly at an important earlier word.
- **Sequential computation.** Token N cannot be processed until token N-1 is done. Training cannot be parallelised across the sentence, so computation grows with text length.

**Why it matters for an architect:** these three problems are the reason every later design choice exists. When someone asks "why Transformers?", the answer is these three limits.

**Correction or clarification:** the instructor said the LSTM "failed". Its effective context is limited, but it was not a failure at small scale. The instructor said as much later: LSTM worked for most problems until data sizes grew.

---

## 3. Attention

**Concept.** Attention lets a model look back at every input position and weight the positions by relevance to the current step. Instead of squeezing history into one state, the model computes a score for each earlier word and reads a weighted mix of them.

**Why it helped.** Distant words can now connect directly. The model focuses on what matters rather than remembering everything.

**History as taught.** The instructor dated the first attention paper to 2014 (Bahdanau and colleagues) and said it gained little attention until a 2017 paper from Google, "Attention Is All You Need".

**Correction or clarification.** The 2014 paper is Bahdanau, Cho and Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate*. The transcript writes the title as "Attention", which is wrong. The 2014 paper added attention to an RNN encoder-decoder for translation. Its impact was real but not small. The 2017 paper is Vaswani et al. (Google).

**Attention is not yet the Transformer.** Attention was first bolted onto RNN and LSTM models. Those hybrids still processed tokens sequentially, so the gain was limited.

```mermaid
sequenceDiagram
    participant Dec as Decoder step t
    participant Enc as Encoder states h1..hn
    Dec->>Enc: Score each h_i against the current state
    Enc-->>Dec: Scores normalised with softmax
    Dec->>Dec: Weighted sum of h_i = context vector
    Note over Dec: Context chosen per step, not compressed once
```

---

## 4. Self-attention and QKV

**Concept.** In self-attention, every token in a sentence attends to every other token in the same sentence, including itself. The output for each token is a context-aware representation: the token's meaning as shaped by the rest of the sentence.

**The example used.** "The animal didn't cross the road because it was tired." For the word "it", the model should give most weight to "animal". The instructor's illustration gave a high match to "animal" and a low match to "road".

**Query, Key, Value.** Each token is turned into three vectors by learned weight matrices:

| Vector | Question it answers | Analogy used in class |
|---|---|---|
| Query (Q) | What am I looking for? | A search query |
| Key (K) | What information do I offer? | The index entry a document matches against |
| Value (V) | What content should I pass on if I match? | The document content returned |

**The sequence the instructor asked students to remember: ask, match, score, collect.**

1. The query of "it" is compared with the keys of every word.
2. Each match produces a score (a weight).
3. The scores are normalised, usually with softmax, so they sum to 1.
4. The output is the weighted sum of the values.

The standard formula (the one hidden behind the instructor's slide) is:

$$\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V$$

**[Added] Deeper.** The instructor did not show the division by $\sqrt{d_k}$ (the square root of the key dimension). It keeps the dot products from growing too large, which would push softmax into near-zero gradients. You do not need it for the interview, but you should recognise it.

**Correction or clarification.** The transcript says "QKB" in several places. The correct name is QKV (query, key, value). The instructor also said the weights are "learned during training". That is right: the Q, K and V projection matrices are learned. The scores themselves are computed fresh for each input, not stored.

```mermaid
sequenceDiagram
    participant W as Word "it"
    participant All as All words in the sentence
    W->>All: Query: what am I looking for?
    All-->>W: Keys: what does each word offer?
    W->>W: Scores = Q times K (scaled), then softmax
    All-->>W: Values: content of each word
    W->>W: Output = weighted sum of values
```

**Important framing from the lesson.** The model is not told which word is the query. Every word in the input gets its own Q, K and V, and all of them take part. The "it" example is a way to show one row of the attention table, not a manual rule.

**Why parallel matters.** Attention scores for all pairs can be computed together as matrix operations. This removes the sequential bottleneck of RNN and LSTM. The cost, which the instructor flagged, grows with the square of sentence length, because every token looks at every other token.

---

## 5. Multi-head attention (introduced, next lesson in depth)

**Concept.** Instead of one set of Q, K and V, the model runs several attention heads in parallel. Each head has its own projections, so each can learn a different pattern: grammar, position, semantic relation, and so on. The head outputs are concatenated and projected back to the model dimension.

**Instructor's example.** For "The cat sat on the bed as it was tired", different heads might track grammar, word position, semantic meaning, and spelling.

**Two clarifications the instructor made.**

- The head roles are examples. Training decides what each head learns.
- The instructor described self-attention as contained inside multi-head attention. That is conceptually fair: each head is a self-attention block.

**[Added] Deeper.** Multi-head attention with $h$ heads computes $\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$ and then $\text{MultiHead} = \text{Concat}(\text{head}_1,\dots,\text{head}_h)W^O$. Positional encoding was mentioned but deferred. It is required because attention alone does not know word order.

---

## 6. Transformer architecture (overview)

**Concept.** The Transformer, introduced in "Attention Is All You Need" (2017), is a neural network built around self-attention and parallel processing. It has two main stacks:

- **Encoder:** takes the input tokens (with embeddings and positional encoding) and produces contextual representations.
- **Decoder:** generates the output one token at a time, attending both to its own earlier outputs and to the encoder representations.

**Instructor's simplified framing.** The encoder "enhances the input" and the decoder "enhances the output". That is a useful metaphor but not precise. The decoder generates the output token by token and uses masked self-attention so it cannot see future tokens.

**Correction or clarification.** The transcript at one point says the decoder "revises the output". Strictly, the decoder predicts the next token from what it has generated so far plus the encoder's representations. It does not revise a finished output.

**Why the Transformer won.** The instructor listed four benefits:

1. Parallel processing of all tokens.
2. Better long-range context, because every token can see every other token.
3. Faster training.
4. Scale: the architecture grew into the large models used today.

**Attention vs self-attention vs Transformer (the instructor's rule).** This was the one definition the instructor asked everyone to memorise:

- **Attention** is a concept: weight the relevance of other positions.
- **Self-attention** is the concept applied within one sequence.
- **Transformer** is an architecture that uses self-attention (and multi-head attention) as its core.

Interview rule: "Transformer is the architecture; self-attention is the mechanism inside it."

```mermaid
flowchart TB
    IN[Input tokens] --> EMB[Embedding + positional encoding]
    EMB --> ENC[Encoder: self-attention + feed-forward, stacked]
    ENC --> DEC[Decoder: masked self-attention + cross-attention, stacked]
    DEC --> OUT[Output token probabilities]
```

**Deferred to later sessions.** Positional encoding in detail, feed-forward layers, layer normalisation, the complete encoder and decoder block, the QKV maths, and training losses.

---

## 7. BERT versus GPT (encoder versus decoder)

Both come from the Transformer. They use different halves.

| | BERT | GPT |
|---|---|---|
| Built from | Encoder stack | Decoder stack (decoder-only) |
| Developed by | Google (2018) | OpenAI (GPT-1, 2018) |
| Core ability | Understand text | Generate text |
| Typical tasks | Classification, sentiment, search, question answering | Chat, story generation, code generation |
| Expansion | Bidirectional Encoder Representations from Transformers | Generative Pre-trained Transformer |

**Correction or clarification.** The instructor said "Bidirectional Encoder Representation from Transformers". The official name uses "Representations". The instructor also said "BERT ... developed by your Google" and later "developed by your Google and your OpenAI" for BERT and GPT respectively. The correct attribution is BERT to Google and GPT to OpenAI, so the second statement is right and the first is a shorthand.

**The one-line difference the instructor gave.** BERT understands; GPT generates.

**Why it matters.** Most of today's chat assistants are decoder-only generative models, which is why "GPT-style" and "LLM" are used almost interchangeably in conversation.

---

## 8. What an LLM is

**Concept.** A large language model is a Transformer-based neural network trained on very large amounts of text to predict the next token. Its parameters store learned patterns of language, facts and reasoning.

**Core training objective: next-token prediction.** Given tokens 1 to N, the model is trained to predict token N+1. Repeat over huge corpora. The instructor used phone auto-complete as the everyday analogy.

**Three pieces to name when asked about the pipeline (in order):**

1. **Tokenisation:** split text into tokens (words or sub-word pieces).
2. **Embedding:** map each token ID to a dense vector.
3. **Transformer layers:** attention and feed-forward blocks produce a prediction for the next token.

**Correction or clarification.** In the transcript, tokenisation and embedding are described as one step ("embedding is part of tokenisation"). They are separate. Tokenisation turns text into tokens; embedding turns each token into a vector.

**Parameters.** A "7 billion parameter model" has about 7 billion learned numbers (weights). They are not grammar rules and they are not the same as the QKV vectors. The instructor said "more parameters, better learning" is only partly true, because a model can overfit. The instructor cited PaLM (Google) as roughly 540 billion parameters.

**[Added] Deeper.** Parameters are weights in the matrices of the network, including the Q, K and V projections. A forward pass multiplies inputs through these weights. Training adjusts them through backpropagation on a loss (cross-entropy for next-token prediction).

**Old approach vs LLM.** Before LLMs, many NLP systems used hand-written rules or statistical patterns for each question type. They broke when phrasing changed. LLMs generalise across phrasings, and across languages, because they learn patterns rather than fixed rules.

**Classic NLP techniques** (bag of words, TF-IDF, stemming, lemmatisation, stop words, named-entity recognition) are not used directly in LLMs. The instructor said they are handled inside the model. Embeddings replace bag-of-words and TF-IDF as the representation.

```mermaid
sequenceDiagram
    participant U as User text
    participant T as Tokeniser
    participant E as Embeddings
    participant L as Transformer layers
    participant P as Next-token probabilities
    U->>T: "The capital of India is"
    T->>E: Token IDs
    E->>L: Vectors + positional information
    L->>P: Distribution over vocabulary
    P-->>U: Sample next token, append, repeat
```

---

## 9. Pre-training, fine-tuning and building from scratch

**Pre-training.** Training the model on very large data until it learns general language patterns. The loop is: take input, tokenise, embed, compute loss, backpropagate, adjust weights. Repeat over many epochs. Accuracy-style metrics go up and loss goes down.

**Fine-tuning.** Continue training a pre-trained model on a narrower set of examples to adjust its behaviour. The instructor's analogy was tuning an old analogue TV antenna: first get any picture (pre-training), then fine-tune for clarity.

**[Added] Deeper.** Fine-tuning can be full (all weights) or parameter-efficient (for example LoRA, which trains small adapter matrices). Both are covered in the course's fine-tuning section.

**Why most people do not build LLMs from scratch.** Pre-training needs very large compute and data budgets, which only a few organisations have. Most work uses a pre-trained model through an API, with prompting, retrieval or fine-tuning on top.

**Interview answer, as taught.** "Pre-training gives general language ability. Fine-tuning adapts that ability to a task or style."

---

## 10. Generation loop (how an answer is produced)

The model predicts one token, appends it, and predicts again. This is called autoregressive generation. Sampling settings (temperature, top-p) decide which token is picked from the probability distribution. Those settings are covered in the prompt-engineering lessons.

```mermaid
flowchart LR
    P[Prompt tokens] --> M[Model predicts next-token distribution]
    M --> S[Sample one token]
    S --> A{Stop token or length limit?}
    A -- no --> APP[Append token to context] --> M
    A -- yes --> OUT[Final response]
```

---

## 11. LLM drawbacks (as taught, with notes)

| Drawback | What was said | Practical note |
|---|---|---|
| Hallucination | Answers can sound right and be wrong. The instructor pointed to the disclaimer that ChatGPT shows. | Verify facts; use retrieval (RAG) to ground answers. |
| Safety | Guardrails exist, but the instructor described a recent case where a user found a loophole in a conversation. | Guardrails are layered (input and output filters, policy tuning). |
| Privacy | "Nothing is private anymore." | Do not send confidential or personal data without an agreement that covers it. |
| Cutoff date | A model only knows text up to its training cutoff. | Give recent facts through search or retrieval, not from memory. |
| Bias | Training data can carry biases into outputs. | Test outputs on representative inputs; document limits. |
| Context mismatch | Model can misread what the user meant. | Clear prompts and examples. |

**Correction or clarification.** The safety example in class was an anecdote the instructor could not name precisely (country, model, and date were all uncertain). The instructor placed it about six or seven months earlier. Treat it as an illustration of guardrail gaps, not as a verified case.

---

## 12. Course logistics stated in this session

- Prompt engineering starts the following week. The instructor said the first week is concept, then code.
- The course will use OpenAI for most code, with some Gemini. Other providers have similar calls with different names, so the logic transfers.
- An OpenAI API key was to be set up in class if time allowed. The instructor said a small usage budget was enough for practice. This is what the instructor said. Check current pricing before paying.
- The instructor said Gemini's free tier has usage limits that can lock you out for a period. Check current limits in the provider's documentation.
- A student asked about statistics for GenAI roles. The instructor said in-depth statistics is not part of this course and is not typically asked for GenAI roles; it matters more for data analyst and data scientist roles. Prompt engineering, RAG, LangChain, agent topics and fine-tuning were named as the core.
- The instructor said additional architecture references would be added to the Drive folder if found.

---

## 13. Key takeaways (for revision)

1. RNN and LSTM read sequentially and lose long-range context.
2. Attention lets each step look back at all positions with learned weights.
3. Self-attention applies this within one sequence using Query, Key and Value.
4. Multi-head attention runs several self-attention heads in parallel.
5. The Transformer is the architecture that stacks these blocks with parallel processing.
6. LLMs are large Transformers trained on next-token prediction.
7. BERT uses the encoder (understanding). GPT uses the decoder (generation).
8. Pre-training gives general ability. Fine-tuning adapts it.
9. Most builders use pre-trained models through APIs.
10. Hallucination, privacy, cutoff and bias are the drawbacks to name in an interview.

## 14. Self-test (answers at the end)

1. Why did LSTM struggle with long sentences?
2. In self-attention, what does the query represent, and what does the key represent?
3. Write the scaled dot-product attention formula in words.
4. What is the difference between attention, self-attention and the Transformer?
5. Why are Transformers faster to train than RNN or LSTM?
6. Which half of the Transformer does BERT use, and which does GPT use?
7. What is next-token prediction?
8. What is the difference between tokenisation and embedding?
9. What is pre-training, and what is fine-tuning?
10. Name three drawbacks of LLMs and one mitigation for each.

**Answer key**

1. Information is compressed into one recurrent state. Long-range context fades, and sequential processing is slow.
2. The query asks what this token needs. The key describes what each token offers. Their match produces the score.
3. Softmax of (Q times K transposed, divided by the square root of the key dimension), times V.
4. Attention is the general idea of weighting positions. Self-attention applies it within one sequence. The Transformer is an architecture built from self-attention blocks.
5. Attention for all tokens can be computed together as matrix operations, so there is no step-by-step dependency.
6. BERT uses the encoder. GPT uses the decoder.
7. Training a model to predict the next token given all previous tokens, repeated over large data.
8. Tokenisation splits text into tokens. Embedding maps each token to a vector.
9. Pre-training trains broad language ability on large data. Fine-tuning adapts a pre-trained model to a narrower task or style.
10. Hallucination (mitigate with retrieval and verification), privacy (mitigate with data policy), cutoff (mitigate with search or retrieval).

---

## 15. Questions and gaps the source does not fully answer

- How the attention heads are concatenated and projected back (only named, not shown).
- What positional encoding is and why it is needed (deferred).
- The exact encoder and decoder block layout (deferred).
- The precise QKV formula with dimensions (shown briefly on a slide, not worked through).
- The parameter counts quoted for named models (use the model's own paper or card).

---

## 16. Recommended additions (not taught in this session, needed to follow the course)

- **Positional encoding (sinusoidal or learned).** Without it attention ignores word order. Needed before the Transformer block lesson.
- **Layer normalisation and residual connections.** Needed to read any Transformer diagram.
- **Softmax and dot products.** Needed for the QKV formula. Basic linear algebra is enough.
- **Subword tokenisation (BPE, WordPiece).** Explains why "unbelievable" may become several tokens.

---

## 17. Hands-on practice (newly proposed, not done in class)

**Exercise 1: Attention by hand (about 30 minutes).**
- Goal: see how scores become weights.
- Setup: pen and paper, or a spreadsheet.
- Steps: take three tokens with 2-dimensional key vectors. Pick a query. Compute dot products. Apply softmax. Multiply by value vectors and sum.
- Success: weights sum to 1; the highest-scoring key dominates the output.
- Check: compare with a numpy implementation of softmax(QK^T)V on the same numbers.

**Exercise 2: Token counting (about 20 minutes).**
- Goal: see tokenisation.
- Setup: any tokeniser library (for example `tiktoken` for OpenAI-family models).
- Steps: tokenise three sentences, including one with a rare word. Count tokens. Decode each token back.
- Success: you can explain why the rare word splits into several tokens.

**Real-world task (optional): Model-choice note.** Write a one-page note for a fictional team choosing between an encoder model and a decoder model for (a) ticket classification and (b) drafting replies. Justify each choice with the encoder/decoder difference. Hints: classification is an understanding task; drafting is a generation task.

**Solutions and checks:** Exercise 1 is correct if your weights sum to 1 and the largest weight matches the largest dot product. Exercise 2 is correct if the decoded tokens join back to the original text. The task is correct if you choose an encoder for (a) and a decoder for (b), or justify a different choice.

---

## 18. Source materials and access

| Item | Status |
|---|---|
| LMS recording 22 (3:32:17) | Read in full from the transcript (730 timestamped lines). |
| Drive folder "26thsep - GENAI INTRO" | Found through the Drive connector; contents not yet read. |
| Drive folder "26th sep -LSTM" | Found; contents not yet read. Probably the Sep 25 LSTM lab material. |
| Drive folder "27th sep - GENAI INTRO-2" | Found; the next session, not in this document. |
| Existing notes "2026-09-25-two-recordings-lstm-lab-and-genai-intro.md" | Covers the other Sep 25 recordings; not the same class. |

**Date note.** The LMS lists this class under 26 Sep 2026. An earlier index entry tied recording 22 to 25 or 26 Sep. The LMS date and the Drive folder name both point to 26 Sep, so this file uses 26 Sep.

---

## 19. References for external and corrective claims

- Vaswani et al., "Attention Is All You Need" (2017). arXiv:1706.03762. https://arxiv.org/abs/1706.03762
- Bahdanau, Cho and Bengio, "Neural Machine Translation by Jointly Learning to Align and Translate" (2014). arXiv:1409.0473. https://arxiv.org/abs/1409.0473
- Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" (2018). arXiv:1810.04805. https://arxiv.org/abs/1810.04805
- Brown et al., "Language Models are Few-Shot Learners" (GPT-3, 2020). arXiv:2005.14165. https://arxiv.org/abs/2005.14165
- Chowdhery et al., "PaLM: Scaling Language Modeling with Pathways" (2022). arXiv:2204.02311. https://arxiv.org/abs/2204.02311

These IDs come from my knowledge of the papers. I did not re-fetch them in this session, so check the links once before citing them in an interview.

---

## 20. Coverage and gaps checklist

- [x] Recording 22 transcript read in full.
- [x] Dated to 26 Sep 2026.
- [x] Concepts covered: LSTM limits, attention, self-attention, QKV, multi-head (introduction), Transformer overview, BERT vs GPT, LLM definition, tokenisation and embeddings (overview), pre-training and fine-tuning, drawbacks, course logistics.
- [ ] Drive folder "26thsep - GENAI INTRO" contents not yet read.
- [ ] Drive folder "26th sep -LSTM" contents not yet read.
- [ ] Any exercise or code file in those folders not yet reviewed.
- [ ] Positional encoding, feed-forward, and full QKV maths (deferred in class; will be covered later).
- [ ] Transcript errors on names and titles: corrected above where material. Other speech-recognition errors (for example "Cloud" for Claude, "Vasu" for Bahdanau, "Geppetto" for GPT) are interpreted, not quoted.
