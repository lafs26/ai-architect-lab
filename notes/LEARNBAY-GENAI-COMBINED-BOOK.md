# Learnbay GenAI Course: Combined Study Book

**Status:** This book combines the per-session notes for every recording that has been read so far (recordings 21 to 42, 25 Sep to 13 Dec 2026, plus the 25 and 26 Sep notes and the StudyBuddy hands-on guide). Recordings 1 to 20 (Phases A and B, July to 19 Sep) have LMS summaries only and are listed as open gaps in the last chapter. Each chapter keeps the taught content and the added explanation as written in its source note. Corrections are labelled **Correction or clarification**, and important topics the class did not cover are marked ⚠️ **GAP**.

## Contents

1. Revision Notes: LSTM Spam Classifier to Attention and Transformers (`2026-09-25-two-recordings-lstm-lab-and-genai-intro.md`)
2. 26 Sep 2026: From LSTM to Attention, Transformers and LLMs (GenAI intro) (`2026-09-26-genai-intro-attention-to-llms.md`)
3. 3 Oct 2026: OpenAI API Setup and Prompt Engineering Basics (`2026-10-03-openai-api-setup-and-prompt-engineering-basics.md`)
4. 4 Oct 2026: Secure API Keys, First OpenAI Calls, and Model Parameters (`2026-10-04-secure-api-keys-and-first-openai-calls.md`)
5. 10 Oct 2026: Prompt Task Patterns, Roles, and Chain of Thought (`2026-10-10-prompt-task-patterns-roles-and-chain-of-thought.md`)
6. 11 Oct 2026: Gemini API, Closed and Open Domain Prompts, Summarisation, and Data Safety (`2026-10-11-gemini-api-closed-open-domain-and-summarisation.md`)
7. 16 Oct 2026: Chatbot Loop, Memory, System and Assistant Roles, Flipped Interaction, LangChain Overview, and a First Streamlit App (`2026-10-16-chatbot-memory-roles-flipped-interaction-langchain-streamlit.md`)
8. 17 Oct 2026: Streamlit Chat Front End, Session State, Message History, and a Gemini Version (`2026-10-17-streamlit-chat-ui-session-state-and-gemini.md`)
9. 24 Oct 2026: Gemini Sentiment App, LangChain Architecture, Models, Prompts and Prompt Templates (`2026-10-24-gemini-sentiment-app-langchain-architecture-prompt-templates.md`)
10. 25 Oct 2026: LangChain Models, invoke, Prompt Templates, Chat Prompt Templates, and LCEL Intro (`2026-10-25-langchain-models-prompts-templates-and-lcel-intro.md`)
11. 30 Oct 2026: LangChain Chains, Output Parsers, Pydantic, and Document Loaders (`2026-10-30-langchain-output-parsers-pydantic-and-document-loaders.md`)
12. 1 Nov 2026: Text Splitters, Embeddings, and Vector Stores (FAISS) (`2026-11-01-text-splitters-embeddings-and-vector-stores.md`)
13. 14 Nov 2026: Retrievers, Similarity Search, and the RAG Architecture (`2026-11-14-retrievers-similarity-search-and-rag-architecture.md`)
14. 15 Nov 2026: Tokenization, Chunking vs Embedding, More Document Loaders, and Specialised Splitters (`2026-11-15-tokenization-loaders-and-code-markdown-token-splitters.md`)
15. 20 Nov 2026: Simple RAG End to End (Chroma, Retriever, Augmentation, RunnablePassthrough) and the Unstructured PDF Loader (`2026-11-20-simple-rag-end-to-end-chroma-and-runnable-passthrough.md`)
16. 21 Nov 2026: Multimodal RAG Pre-processing (Tables, Images, Summaries) and the Multi-Vector Retriever (`2026-11-21-multimodal-rag-tables-images-summaries-and-multi-vector-retriever.md`)
17. 27 Nov 2026: Multimodal RAG Chain (Augmentation and Generation) and Retrieval Evaluation Metrics (`2026-11-27-multimodal-rag-chain-and-retrieval-evaluation-metrics.md`)
18. 28 Nov 2026: Generator Metrics (Answer Relevancy, Faithfulness, Hallucination, G-Eval) and a DeepEval Evaluation Walkthrough (`2026-11-28-generator-metrics-deepeval-and-rag-evaluation-code.md`)
19. 4 Dec 2026: Golden Datasets for Automated RAG Evaluation, Stable Diffusion Basics, and Hugging Face Models (`2026-12-04-golden-datasets-synthetic-test-cases-and-stable-diffusion-basics.md`)
20. 5 Dec 2026: Stable Diffusion Code Review, Language Modelling Objectives, and the Path from RNN to Transformer (`2026-12-05-transformers-autoregressive-vs-autoencoding-and-attention-history.md`)
21. 12 Dec 2026: Query, Key, Value, Contextual Embeddings, and BERT Architecture and Pre-training (`2026-12-12-qkv-attention-bert-architecture-and-pretraining.md`)
22. 13 Dec 2026: Transformer Evaluation Metrics, Hugging Face Pipelines, Embeddings, and Flux Access (`2026-12-13-transformer-evaluation-metrics-and-hugging-face-pipelines.md`)

---


## Chapter 1: Revision Notes: LSTM Spam Classifier to Attention and Transformers

#### Revision Notes: LSTM Spam Classifier to Attention and Transformers

**Covers:** the two Learnbay GenAI recordings dated 25 Sep 2026 (LMS lists the date as 25 Sep; player titles read 26 Sep). Matching Drive folders: "26th sep -LSTM" and "26thsep - GENAI INTRO". Drive contents not yet read; these notes are from the transcripts.

**Format:** each topic has a flow or sequence diagram, then a short explanation. Diagrams are Mermaid and render on GitHub. Items marked **Deeper** go beyond the class and are for interview depth.

---

#### 1. The big picture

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

#### 2. Text representation

Models need numbers, not words. Bag of words counts how often each vocabulary word appears and ignores order. TF-IDF scales those counts so that words common across all documents count for less. Word2Vec learns a dense vector for each word from the words around it, so similar words get similar vectors. An embedding layer does the same job inside a network: it maps each word ID to a vector whose values are learned during training for the task.

**Deeper.** Bag-of-words and TF-IDF vectors are sparse, with one dimension per vocabulary word. Word2Vec and embeddings are dense, usually tens to hundreds of dimensions. A learned embedding adapts to the task; a pretrained one carries general meaning.

---

#### 3. Preprocessing pipeline (spam classifier)

Labels become 0 (ham) and 1 (spam). Null rows are dropped. The message text is X and the label is y. The data is split 80/20 into training and test sets before any text fitting, so the test set never influences the vocabulary.

```mermaid
flowchart LR
    R[Raw messages + labels] --> L[Encode labels<br/>spam=1, ham=0]
    L --> N[Drop nulls]
    N --> S["Split 80/20<br/>train or test"]
    S --> T[Fit tokenizer<br/>on TRAIN text only]
    T --> Q[Text to sequences<br/>both sets]
    Q --> P[Pad to length 50]
```

**Deeper.** Fitting any preprocessing step on the full dataset leaks test information. The order is: split, fit on training data, transform both sets with the fitted object.

---

#### 4. Tokenizer: building the vocabulary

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

#### 5. Text to sequences and padding

Each sentence is converted to a list of word IDs using the vocabulary. LSTMs need equal-length inputs, so each sequence is padded with zeros to length 50. Sequences longer than 50 are truncated. Pre-padding puts the zeros at the front, so real tokens sit at the end, closest to where the final state is read.

```mermaid
flowchart LR
    S1["'I will call'"] --> I1["[1, 30, 19]"]
    I1 --> P1["[0 0 ... 0, 1, 30, 19]<br/>length 50"]
```

Padding carries no meaning. It only makes the shapes match.

**Deeper.** Truncation discards information silently, so measure how many messages exceed the limit before choosing it. Zeros are real inputs unless masked (see section 7).

---

#### 6. The model: Embedding, LSTM, Dense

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

#### 7. Training and evaluation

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

#### 8. Why the LSTM was replaced

The RNN had limited memory. The LSTM fixed much of that with gates. But LSTM processes text one word at a time, so it cannot run in parallel. As data and texts grew, three problems appeared: training slowed, context from early words was lost over long inputs, and computation and GPU cost rose. The bottleneck was sequential processing under growing data, not the LSTM's accuracy on short inputs.

```mermaid
flowchart LR
    W1[word 1] --> S1[state 1] --> W2[word 2] --> S2[state 2] --> W3[word 3] --> S3[state 3] --> OUT[output]
```

Each step waits for the one before. Parallel hardware sits idle.

---

#### 9. Attention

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

#### 10. Self-attention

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

#### 11. Multi-head attention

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

#### 12. The transformer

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

#### 13. From pretraining to a usable LLM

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

#### 14. How an LLM generates text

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

#### 15. Setup troubleshooting as a decision flow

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

#### 16. Interview checklist

- Why LSTM was replaced: sequential processing and memory limits did not scale with data. LSTM itself was not wrong.
- Tokenizer gives IDs; embedding gives learned vectors. They are different steps.
- Padding makes lengths equal; truncation discards information.
- Attention weights words by relevance; self-attention relates every word to every other in parallel.
- Transformer is the architecture; self-attention is the mechanism; LLMs are large trained transformers.
- BERT is for understanding (encoder); GPT is for generation (decoder).
- Pretraining versus fine-tuning; hallucination, cutoff and privacy as the main risks.
- Evaluate beyond accuracy: precision, recall, F1, threshold choice.

---

#### 17. Open items

- Confirm the date (25 Sep in the LMS list; 26 Sep in player titles).
- Read the Drive folders "26th sep -LSTM" and "26thsep - GENAI INTRO" once signed in to Google, to add exact code lines.
- Next class (multi-head attention, positional encoding, QKV in depth) needs its notes.


---


## Chapter 2: 26 Sep 2026: From LSTM to Attention, Transformers and LLMs (GenAI intro)

#### 26 Sep 2026: From LSTM to Attention, Transformers and LLMs (GenAI intro)

**Lesson date:** 26 Sep 2026 (morning IST class; the instructor took a break at about 10:15 and wrapped up near 11:40, with the recording running 3 h 32 min)
**LMS recording:** Recording 22, "Generative_AI_and_Transformer_Fundamentals" (duration 3:32:17)
**Drive folder:** "26thsep - GENAI INTRO" (not yet read; see Coverage and gaps)
**Source used:** LMS auto-transcript, timestamped, read in full (730 lines)
**Status:** Concept notes. Transcript errors are corrected quietly where obvious, and every real correction is labelled **Correction**.

---

#### 1. Lesson scope and how it fits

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

#### 2. Why LSTM was not enough

Recurrent networks (RNN, LSTM) read a sentence one token at a time. Each step passes a hidden state forward, so the sentence is compressed into a single running memory.

LSTM improved on the plain RNN with gates that decide what to keep and what to forget. It still had three problems, which the instructor listed as the drawbacks to know:

- **Long-range memory loss.** When a text gets long, the first words lose influence by the time the model reaches the end. Context is lost.
- **Compression pressure.** Everything has to fit into one state, so the model cannot look back directly at an important earlier word.
- **Sequential computation.** Token N cannot be processed until token N-1 is done. Training cannot be parallelised across the sentence, so computation grows with text length.

**Why it matters for an architect:** these three problems are the reason every later design choice exists. When someone asks "why Transformers?", the answer is these three limits.

**Correction or clarification:** the instructor said the LSTM "failed". Its effective context is limited, but it was not a failure at small scale. The instructor said as much later: LSTM worked for most problems until data sizes grew.

---

#### 3. Attention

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

#### 4. Self-attention and QKV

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

#### 5. Multi-head attention (introduced, next lesson in depth)

**Concept.** Instead of one set of Q, K and V, the model runs several attention heads in parallel. Each head has its own projections, so each can learn a different pattern: grammar, position, semantic relation, and so on. The head outputs are concatenated and projected back to the model dimension.

**Instructor's example.** For "The cat sat on the bed as it was tired", different heads might track grammar, word position, semantic meaning, and spelling.

**Two clarifications the instructor made.**

- The head roles are examples. Training decides what each head learns.
- The instructor described self-attention as contained inside multi-head attention. That is conceptually fair: each head is a self-attention block.

**[Added] Deeper.** Multi-head attention with $h$ heads computes $\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$ and then $\text{MultiHead} = \text{Concat}(\text{head}_1,\dots,\text{head}_h)W^O$. Positional encoding was mentioned but deferred. It is required because attention alone does not know word order.

---

#### 6. Transformer architecture (overview)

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

#### 7. BERT versus GPT (encoder versus decoder)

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

#### 8. What an LLM is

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

#### 9. Pre-training, fine-tuning and building from scratch

**Pre-training.** Training the model on very large data until it learns general language patterns. The loop is: take input, tokenise, embed, compute loss, backpropagate, adjust weights. Repeat over many epochs. Accuracy-style metrics go up and loss goes down.

**Fine-tuning.** Continue training a pre-trained model on a narrower set of examples to adjust its behaviour. The instructor's analogy was tuning an old analogue TV antenna: first get any picture (pre-training), then fine-tune for clarity.

**[Added] Deeper.** Fine-tuning can be full (all weights) or parameter-efficient (for example LoRA, which trains small adapter matrices). Both are covered in the course's fine-tuning section.

**Why most people do not build LLMs from scratch.** Pre-training needs very large compute and data budgets, which only a few organisations have. Most work uses a pre-trained model through an API, with prompting, retrieval or fine-tuning on top.

**Interview answer, as taught.** "Pre-training gives general language ability. Fine-tuning adapts that ability to a task or style."

---

#### 10. Generation loop (how an answer is produced)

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

#### 11. LLM drawbacks (as taught, with notes)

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

#### 12. Course logistics stated in this session

- Prompt engineering starts the following week. The instructor said the first week is concept, then code.
- The course will use OpenAI for most code, with some Gemini. Other providers have similar calls with different names, so the logic transfers.
- An OpenAI API key was to be set up in class if time allowed. The instructor said a small usage budget was enough for practice. This is what the instructor said. Check current pricing before paying.
- The instructor said Gemini's free tier has usage limits that can lock you out for a period. Check current limits in the provider's documentation.
- A student asked about statistics for GenAI roles. The instructor said in-depth statistics is not part of this course and is not typically asked for GenAI roles; it matters more for data analyst and data scientist roles. Prompt engineering, RAG, LangChain, agent topics and fine-tuning were named as the core.
- The instructor said additional architecture references would be added to the Drive folder if found.

---

#### 13. Key takeaways (for revision)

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

#### 14. Self-test (answers at the end)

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

#### 15. Questions and gaps the source does not fully answer

- How the attention heads are concatenated and projected back (only named, not shown).
- What positional encoding is and why it is needed (deferred).
- The exact encoder and decoder block layout (deferred).
- The precise QKV formula with dimensions (shown briefly on a slide, not worked through).
- The parameter counts quoted for named models (use the model's own paper or card).

---

#### 16. Recommended additions (not taught in this session, needed to follow the course)

- **Positional encoding (sinusoidal or learned).** Without it attention ignores word order. Needed before the Transformer block lesson.
- **Layer normalisation and residual connections.** Needed to read any Transformer diagram.
- **Softmax and dot products.** Needed for the QKV formula. Basic linear algebra is enough.
- **Subword tokenisation (BPE, WordPiece).** Explains why "unbelievable" may become several tokens.

---

#### 17. Hands-on practice (newly proposed, not done in class)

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

#### 18. Source materials and access

| Item | Status |
|---|---|
| LMS recording 22 (3:32:17) | Read in full from the transcript (730 timestamped lines). |
| Drive folder "26thsep - GENAI INTRO" | Found through the Drive connector; contents not yet read. |
| Drive folder "26th sep -LSTM" | Found; contents not yet read. Probably the Sep 25 LSTM lab material. |
| Drive folder "27th sep - GENAI INTRO-2" | Found; the next session, not in this document. |
| Existing notes "2026-09-25-two-recordings-lstm-lab-and-genai-intro.md" | Covers the other Sep 25 recordings; not the same class. |

**Date note.** The LMS lists this class under 26 Sep 2026. An earlier index entry tied recording 22 to 25 or 26 Sep. The LMS date and the Drive folder name both point to 26 Sep, so this file uses 26 Sep.

---

#### 19. References for external and corrective claims

- Vaswani et al., "Attention Is All You Need" (2017). arXiv:1706.03762. https://arxiv.org/abs/1706.03762
- Bahdanau, Cho and Bengio, "Neural Machine Translation by Jointly Learning to Align and Translate" (2014). arXiv:1409.0473. https://arxiv.org/abs/1409.0473
- Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" (2018). arXiv:1810.04805. https://arxiv.org/abs/1810.04805
- Brown et al., "Language Models are Few-Shot Learners" (GPT-3, 2020). arXiv:2005.14165. https://arxiv.org/abs/2005.14165
- Chowdhery et al., "PaLM: Scaling Language Modeling with Pathways" (2022). arXiv:2204.02311. https://arxiv.org/abs/2204.02311

These IDs come from my knowledge of the papers. I did not re-fetch them in this session, so check the links once before citing them in an interview.

---

#### 20. Coverage and gaps checklist

- [x] Recording 22 transcript read in full.
- [x] Dated to 26 Sep 2026.
- [x] Concepts covered: LSTM limits, attention, self-attention, QKV, multi-head (introduction), Transformer overview, BERT vs GPT, LLM definition, tokenisation and embeddings (overview), pre-training and fine-tuning, drawbacks, course logistics.
- [ ] Drive folder "26thsep - GENAI INTRO" contents not yet read.
- [ ] Drive folder "26th sep -LSTM" contents not yet read.
- [ ] Any exercise or code file in those folders not yet reviewed.
- [ ] Positional encoding, feed-forward, and full QKV maths (deferred in class; will be covered later).
- [ ] Transcript errors on names and titles: corrected above where material. Other speech-recognition errors (for example "Cloud" for Claude, "Vasu" for Bahdanau, "Geppetto" for GPT) are interpreted, not quoted.


---


## Chapter 3: 3 Oct 2026: OpenAI API Setup and Prompt Engineering Basics

#### 3 Oct 2026: OpenAI API Setup and Prompt Engineering Basics

**Lesson date:** 3 Oct 2026 (inferred from the LMS session title and the Drive folder "03rd oct-prompt engineering"; the 26 Sep class said the next session would be "next week" with the OpenAI key). Confirm against the LMS session date.
**LMS recording:** 23, "OpenAI_API_Setup_and_Prompt_Engineering_Guide" (about 3 h 30 min, 762 timestamped lines)
**Drive folder:** "03rd oct-prompt engineering" (found through the Drive connector, not yet opened)
**Status:** Concept notes. Transcript read in full. Account and billing steps are kept because they are needed to run the course code. Corrections are labelled.

---

#### 1. Scope

This class did three things:

1. Set up an OpenAI API account, add a small credit balance and create an API key.
2. Explain the difference between using a chat app and calling a model through an API (front end vs back end).
3. Introduce prompt engineering: the message and instruction in a prompt, generic vs specific prompts, role and persona, iterative refinement and feedback, output structuring, zero-shot, one-shot and few-shot prompting, and a first look at chain-of-thought. It ended with the shape of an API call (model, messages, response object).

The instructor said the code would be shown the next day, so this class is the concept layer.

```mermaid
flowchart LR
    A[Create account and add credit] --> B[Create API key]
    B --> C[Front end: chat app]
    C --> D[Back end: developer writes prompt and API call]
    D --> E[Prompt = message + instruction + back-end instructions]
    E --> F[Techniques: persona, iteration, feedback, output format, shots, chain of thought]
    F --> G[API call returns response object]
```

---

#### 2. Setting up the OpenAI API account (kept for the labs)

The course uses OpenAI for code, with Gemini for some examples. The steps below are the ones the instructor walked through. Prices and UI labels change, so check the current platform before you pay.

**What you are buying.** A ChatGPT subscription and an API key are different products. The chat app is a front-end product. The API is billed by usage. The instructor was clear that you do not need a ChatGPT paid plan to do the course code. Using the chat app does not draw from API credit. Only API calls do.

**Steps as taught.**

1. Open the OpenAI platform (the API site, not the chat site) and sign in.
2. Go to billing and add a small prepaid credit balance. The instructor used about $10. The payment is taken in dollars and converted, so the rupee amount varies with the exchange rate and bank fees.
3. **Turn off auto-reload.** If it is on, the account tops itself up when the balance falls, and you lose control of spend. The instructor repeated this several times.
4. If you use a card issued in India, check international payments are enabled in your bank app. Some students paid with a debit card and it worked when international payments were on. Some cards failed. The instructor said bank rules vary.
5. After paying, disable international payments again if you do not need them. The instructor's advice.
6. Create a secret API key. Name it, choose the default project, set expiry to "never" for the class, and grant all permissions.
7. **Copy the key immediately** and save it in a private file. The platform does not show the full key again. If you lose it, create a new one.
8. Do not put the key in code you share or commit to Git. Use an environment variable in the lab code.

**Observed issues in class (useful for troubleshooting).**

- The key did not show in the list straight away. It appeared after refresh, after logging out and back in, or after several minutes. Under settings, the organisation's API keys page is where it appears.
- Creating a second key did not charge anything. A key only costs money when it makes calls.
- A $1 card check was mentioned for some cards and expected to be refunded. Verify on your statement.

**Safety notes from the session.**

- Keep the key private. Anyone who has it can spend the balance.
- Use the cheapest model that meets your need during learning. The instructor asked students not to use the newest, most expensive models for practice.
- The instructor said a $10 balance would last about five to six months with light use. This is what the instructor said. Your usage will vary.

---

#### 3. Front end and back end

**Concept.** A chat app has a front end (what the user sees) and a back end (the model call and the logic that shapes its reply). The user types a question. The app sends the question with extra instructions to a model. The model returns text. The user does not see the back-end instructions.

**Why it matters.** As a prompt engineer you work at the back end. You decide which instructions travel with the user's message, which model to call, and how to read the reply.

```mermaid
sequenceDiagram
    participant User as User (front end)
    participant App as Your app (back end)
    participant API as Model API
    User->>App: "What is ML?"
    App->>App: Add system or back-end instructions (persona, tone, format)
    App->>API: Model name + messages list
    API-->>App: Response object (data + metadata)
    App->>App: Extract the text
    App-->>User: Final answer
```

**Terms the instructor used and what they mean.**

- **Model name:** the specific model you call, for example a small GPT-family model. The chat app name ("ChatGPT") is not the model.
- **Message:** the content you want answered, for example "What is machine learning?"
- **Instruction:** how you want the answer, for example "as a numbered list".
- **Back-end instruction:** rules set by the developer, for example tone or length. The user does not write them.

---

#### 4. What a prompt is

**Concept.** A prompt is the full input to the model: the message plus the instruction, plus any back-end instructions. The instructor said that in developer work, "prompt" means this whole package, not only what a user types.

**Prompt engineering.** The practice of writing and refining that input so the model produces the output you need, consistently. The instructor described it as a science of designing and optimising prompts. In practice it is a set of techniques, tested against outputs.

**Worked example from class.**

- Message: "Explain what is machine learning."
- Instruction: "Give the answer as a bullet list."
- Back-end instruction (not visible to the user): a neutral tone and a length limit.

The output follows the instruction, not only the message.

**Correction or clarification.** The instructor said prompt engineers are "training your model". Writing prompts does not change the model's weights. It changes the input. Fine-tuning changes weights, and the instructor said it was covered later. This matters in interviews.

---

#### 5. Generic vs specific prompts

**Concept.** A generic prompt leaves out a detail the model must guess. A specific prompt names the detail.

**Example from class.**
- Generic: "Who is the president of India?" The model has to guess which term or which date you mean.
- Specific: "Who was the tenth president of India?" The question is narrow and the answer is unambiguous.

**Second example from class.** "How expensive can an apple be?" The word "apple" could mean the fruit or the Apple company's product. The model answered for the fruit, in dollars, despite the user being in India, then gave product prices too.

**Rule the instructor gave.** Specify the scope, the time period, the units, the language and the audience. Fewer unclear details means fewer rounds of correction.

**Cost link.** Each round of correction is another API call, which costs tokens. Better first prompts reduce cost.

**Correction or clarification.** The instructor said current large models answer "who is the president" correctly without specifics, because they are trained on recent data. The lesson's point still holds: a clear prompt is more reliable across models and dates. Do not rely on the model to guess.

---

#### 6. Role and persona

**Concept.** You tell the model what role to play (for example, "act as a nutritionist" or "act as a teacher") and what persona or tone to use (for example, "explain to a seventh-grade student" or "a polite, assertive counsellor").

**Demonstrations in class.**
- "Explain the structure of the human brain as a teacher" to a seventh-grade student, then to a fifth-grade student. The second answer used simpler words and an analogy.
- "Act as a very rude and grumpy teacher." The tone changed sharply.
- Persona test: the same counselling question asked with a rude persona and with a polite, assertive persona. The rude answer was off-putting.
- A demonstration of announcing a policy in the voice of a named public figure. The instructor separated the role (prime minister) from the persona (a named politician's style).

**The instructor's distinction.**
- **Role:** what the model is acting as (a teacher, a nutritionist, an interviewer).
- **Persona or tone:** how it speaks (patient, rude, formal, child-friendly).
- **Example (shot):** a sample of the answer you want (covered below). Persona is not an example.

**Correction or clarification.** The instructor treated role and persona as separate levers. In practice they are often combined in one system instruction. The distinction is useful for thinking, not a rule.

**Limits the instructor mentioned.** Back-end rules have more control than a user's message. The model still refuses some requests, for example a request to explain how to harm someone, even when told to role-play.

---

#### 7. Iterative refinement and feedback

**Iterative refinement.** You start with a broad prompt, read the output, and narrow the prompt. Each round is one iteration. Example from class: "Tell me about machine learning" becomes "In machine learning, explain supervised learning."

**Feedback loop.** The model's output is judged (by a user or by a rule) and the judgement shapes later prompts. Chat apps sometimes show two answers and ask which the user prefers. The instructor said the chat app may then reuse that preference for later answers in the same account.

**Difference (instructor's words, condensed).**
- Iterative: you change the prompt yourself, round by round.
- Feedback: the output or a user's choice is used to change later prompts or behaviour.

**Correction or clarification.** The instructor said a chat model "learns your personality" and "trains" on your prompts. In a chat app, saved preferences or memory can change later replies. The model's weights do not change from your chat. A developer building an app controls which preferences are stored and sent. Treat "the model learns from me" as an app feature, not a training step.

**Goal the instructor set.** As a prompt engineer, reduce the number of iterations. Fewer rounds mean fewer tokens and lower cost.

---

#### 8. Output structuring

**Concept.** You tell the model the format of the answer: a numbered list, a table, JSON, or a step-by-step explanation.

**Examples from class.**
- Grammar correction with "if there are multiple correct options, give them as a numbered list".
- The same request with "give them in JSON".
- A maths question with "explain step by step", which produced visible working.

**Why it matters for applications.** A web app or a database needs predictable output. A structured format (for example JSON) can be parsed by code. Free text cannot.

---

#### 9. Zero-shot, one-shot and few-shot prompting

**Concept.** A "shot" is an example in the prompt.

| Type | What you provide | Example from class |
|---|---|---|
| Zero-shot | No examples, only the instruction | Ask for the price of an apple with no sample answer |
| One-shot | One example of the answer | One labelled review shows the format |
| Few-shot | Several examples | Three labelled reviews (positive, neutral, negative), then a new review to classify |

**Sentiment example from class.** Three movie reviews were labelled positive, neutral and negative. A new review, "I liked the movie, but there were few flaws", was classified positive. The same review with "too many flaws, and lengthy" was classified negative. The wording of the review changed the label.

**Correction or clarification.** Three corrections to what was said in class.
1. The instructor said zero-shot means "self-learning". It means no examples are given. The model relies on what it learned in pre-training.
2. The instructor said few-shot is "anything between three to four" and "anything above one". There is no fixed number. Two or more examples usually counts as few-shot. The name describes what you provide, not a count.
3. The instructor said a wrong example makes the model follow the wrong pattern. That is true for simple patterns. A strong model can sometimes override a wrong example, as happened in class with the "amazing movie" label. Test your examples.

**Reference.** The term few-shot learning was popularised by Brown et al., "Language Models are Few-Shot Learners" (2020), arXiv:2005.14165.

---

#### 10. Chain of thought (introduced)

**Concept.** Chain-of-thought prompting asks the model to show intermediate reasoning steps before the answer. This can improve accuracy on multi-step problems.

**In class.** The instructor used "explain step by step" on a multiplication problem. The model showed multiplications and an addition.

**Correction or clarification.** The instructor said the model was "trained on chain of thought". Chain of thought is mainly a prompting technique. Some models are also trained to reason step by step, but that is a separate matter. The instructor's simplified version was: the model learned step by step, so it can explain step by step. Treat that as a simplification.

**Reference.** Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (2022), arXiv:2201.11903. This reference is from my knowledge of the paper and was not re-fetched in this session.

---

#### 11. The API call (shape of the code)

**Concept.** The code sends a request with three things:

1. The **model name** (which model answers).
2. A **messages list** (each message has a role such as system, user or assistant, and content).
3. Settings such as temperature or length (covered in later classes).

The API returns a **response object**. It contains the generated text (data) and extra fields (metadata, such as usage counts). Your code extracts the text and ignores the metadata for display.

```mermaid
flowchart LR
    REQ[Request: model + messages] --> API[API]
    API --> RES[Response object]
    RES --> DATA[Text content: shown to the user]
    RES --> META[Metadata: usage, IDs: logged or ignored]
```

**Tokens and cost.** Tokens are the units billed. Both the input (prompt) and the output (reply) count. Every extra turn in a chat resends the earlier messages, so cost grows with history. The instructor said chat-app use does not draw API credit. API calls do.

The code itself was shown in the next class (3 Oct recording 24 and the hands-on folder, 4 Oct).

---

#### 12. Key takeaways

1. A prompt is message plus instruction plus back-end instruction.
2. Prompt engineering shapes the input. It does not change the model's weights.
3. Specific prompts reduce rounds and cost.
4. Role sets the job, persona sets the voice, examples (shots) set the pattern, and output structure sets the format.
5. Zero-shot means no examples. One-shot and few-shot provide examples. Chain of thought asks for steps.
6. The API key and billing are separate from the chat subscription.
7. Turn off auto-reload and protect the key.

---

#### 13. Self-test

1. What is the difference between a ChatGPT subscription and an API key?
2. Name the three parts of a prompt that the instructor described.
3. Why is "Who is the president?" a weaker prompt than a specific one?
4. What is the difference between role and persona?
5. What is a zero-shot prompt?
6. What does the response object contain, and which part do you usually show the user?
7. Why should you disable auto-reload?

**Answer key**

1. The subscription is a chat product billed monthly. The API key is for code, billed by usage.
2. Message, instruction, and back-end instruction.
3. It does not say which president, term or date, so the answer depends on guesses.
4. Role is the job the model acts as. Persona is the voice or tone.
5. A prompt with no examples, relying on the model's pre-training.
6. Generated text plus metadata. Show the text.
7. It would top up the balance automatically and spend money without your control.

---

#### 14. Hands-on practice (newly proposed)

**Exercise 1: Generic vs specific (20 minutes, no code).**
- Goal: practise narrowing a prompt.
- Steps: write three generic questions on a topic you know. Rewrite each with a specific scope, time period, format and audience. Compare the answers in a chat app (free tier is fine; do not log in if you want to avoid personalisation effects).
- Success: each specific prompt gives an answer that you could check without guessing the scope.

**Exercise 2: Few-shot sentiment (30 minutes, no code).**
- Goal: see how examples change a label.
- Steps: write three labelled reviews (positive, neutral, negative). Add a fourth unlabelled review. Ask for its label. Then swap one example's label and ask again.
- Success: you can explain which example changed the answer.

**Real-world task (optional):** a support-ticket classifier. Write a prompt that labels a customer message as billing, technical or other. Use zero-shot first, then add two examples, and record accuracy on ten tickets you write yourself.
- Hint: count correct labels for each version. Keep the examples short.

**Solutions and checks.** Exercise 1 passes if each specific prompt names the scope and the answer matches that scope. Exercise 2 passes if swapping the label changes the output. The ticket task passes if the few-shot version scores equal or higher than zero-shot on your ten tickets, and you can say why.

---

#### 15. Source gaps and open questions

- The LMS date for recording 23 was not confirmed; it is inferred from the Drive folder name and the 26 Sep class.
- The exact OpenAI model names used in class are not reliable from the transcript (the auto-transcript garbled some names). Check the current model list on the platform before you run code.
- The price, the card rules and the free-tier comparisons mentioned in class can change. Check the platform's current pages.
- The instructor said the next class would show the code. That class is recording 24.

---

#### 16. Coverage checklist

- [x] Recording 23 transcript read in full (762 lines).
- [x] Setup steps and observed issues recorded.
- [x] Front end vs back end, prompt structure, generic vs specific, role and persona, iteration and feedback, output structure, zero-shot, one-shot, few-shot, chain of thought (intro), API call shape.
- [x] Corrections labelled (training vs prompting; zero-shot meaning; few-shot count; feedback and memory; chain of thought).
- [ ] Drive folder "03rd oct-prompt engineering" not yet opened.
- [ ] LMS date to confirm.

#### 17. References

- Brown et al., "Language Models are Few-Shot Learners" (2020). arXiv:2005.14165. https://arxiv.org/abs/2005.14165
- Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (2022). arXiv:2201.11903. https://arxiv.org/abs/2201.11903

These were cited from my knowledge of the papers, not re-fetched in this session. Check them before you cite them.


---


## Chapter 4: 4 Oct 2026: Secure API Keys, First OpenAI Calls, and Model Parameters

#### 4 Oct 2026: Secure API Keys, First OpenAI Calls, and Model Parameters

**Lesson date:** Sunday 4 Oct 2026 (the instructor says "today is already Sunday" near the end, and the Drive folder is named "04th Oct-Prompt eng hands on").
**LMS recording:** 24, "Secure_Prompt_Engineering_with_OpenAI_and_Gemini_APIs" (about 3 h 26 min, 731 timestamped lines)
**Drive folder:** "04th Oct-Prompt eng hands on" (found through the Drive connector, not yet opened)
**Status:** Full transcript read. Concept notes with code explained in words. Corrections are labelled. Code is not reproduced verbatim; the Drive notebook is the source for exact code.

---

#### 1. Scope

This was the hands-on class after the 3 Oct theory. It covered:

1. Three ways to hold an API key in code, and why two of them are weak.
2. Creating a client object for OpenAI and listing the models the key can use.
3. The current chat call and its three roles (system, user, assistant).
4. Reading the response object: data versus metadata.
5. Controlling output with `max_tokens`, `stop` and `temperature`.
6. Embeddings: text to vectors.
7. Image generation, and turning the returned base64 data into a PNG file.
8. Cost: input and output tokens both count, and bigger models cost more.

Gemini was deferred. The instructor said a free Gemini tier would be used later.

```mermaid
flowchart TD
    A[Key stored in a file outside the code] --> B[Read key into an environment variable]
    B --> C[Create client object]
    C --> D[client.models.list to check access]
    C --> E[client.chat.completions.create]
    E --> F[Response object: data + metadata]
    F --> G[choices index 0 .message.content]
    C --> H[client.embeddings.create]
    C --> I[client.images.generate]
    I --> J[base64 bytes to PNG file]
```

---

#### 2. Three ways to give the key to code

The instructor showed three approaches and ranked them.

**Method 1: paste the key into the code (worst).** The key sits in plain text in the notebook. If the notebook is shared, committed or screen-shared, the key is exposed and anyone can spend the balance. The instructor did not run this cell. The lesson: never do this.

**Method 2: read the key from a text file (acceptable, not best).** The code opens a file that holds only the key and reads it. The file path is written in the code. The instructor's warnings were specific. The file must contain nothing else, not even a trailing space, tab or second key, because the code reads the whole file as the key. Keep one key per file. Use a short path (the instructor suggested a folder such as a Keys folder on the C drive). The key is still on disk and the path is still in the code, so this is a step up from Method 1, not the target.

**Method 3: prompt for the key at run time, then store it in an environment variable (recommended).** The code uses `getpass`, which shows a hidden input box. The student pastes the key, the code writes it into an environment variable, and the client reads it back from there. The key is never typed into the code, and the code runs the same on any machine that has the variable set.

```mermaid
sequenceDiagram
    participant S as Student
    participant N as Notebook code
    participant E as Environment variable
    participant C as OpenAI client
    S->>N: Run cell
    N->>S: getpass prompt (hidden input)
    S->>N: Paste key
    N->>E: Store key as OPENAI_API_KEY
    N->>C: OpenAI(api_key = value from environment)
    C-->>N: Client ready for calls
```

**The instructor's analogy.** The environment variable is a box that holds a bunch of keys, one for each room (service). Each key is labelled so the code knows which key opens which service. One key per service means a key for OpenAI does not open Gemini.

**Correction or clarification.** The instructor said the environment variable lives "at the operating system level and not the Python level". This is accurate: it is set in the OS process environment, and Python reads it. The instructor also said "it is no longer connected to the path". The variable can be set in the shell, in an IDE, or in a `.env` file loaded by a library. A `.env` file is a file on disk, so it needs the same care as Method 2 and must be excluded from Git.

**[Added] Practice for your repo.** Use a `.env` file with a library such as `python-dotenv`, add `.env` to `.gitignore`, and never print the key. Run `grep -r "Google-key prefix\|sk-" .` before any commit to check for keys. The StudyBuddy hands-on guide (2026-12-19) uses the same rule.

---

#### 3. Creating the client and listing models

The client object is created once and reused. It holds the key and knows where the OpenAI service is. Every later call goes through it.

The instructor then called `models.list` to print the models the key can see. The list was long (about 132 entries). The instructor advised against the newest, most expensive models during practice, because each call costs money and bigger models use more tokens.

**Practical rule from the class.** Pick a cheap model for learning and test with a few calls to see how the cost changes.

**Correction or clarification.** The model names in the transcript are partly garbled by the auto-transcript (for example, names spoken as "GPT-6 Astra" or "Luna"). Do not copy model names from the transcript. Copy the current name from the platform's model list when you run the code.

---

#### 4. The chat call and the three roles

The call is the current chat method: create a chat completion with a model name and a messages list. Each message has a role and content.

| Role | Who it stands for | Example content |
|---|---|---|
| system | Developer instructions that shape behaviour | "You are a patient tutor." |
| user | The person asking | "What is machine learning?" |
| assistant | Earlier model replies, kept for context | The model's last answer |

The instructor described user, assistant and system with a chat analogy: user is the person, assistant is the bot talking with them, and system is the hidden instruction sitting behind the chat. Keep that picture for the interview: system messages set the rules, user messages carry the request, assistant messages carry history.

```mermaid
sequenceDiagram
    participant App as Your code
    participant API as Chat completions endpoint
    App->>API: model + messages [system, user]
    API-->>App: response object
    App->>App: Read choices[0].message.content
```

**Correction or clarification.** The instructor said "chat completions" is a newer method and that the older "completions" method is legacy. This matches OpenAI's current guidance. The instructor also said `max_tokens` is a deprecated field for chat. OpenAI's current chat API uses `max_completion_tokens` for this purpose. Check the current docs before you rely on either name, because the field names change.

---

#### 5. The response object: data and metadata

The response object holds the reply and extra information: an ID, the model used, the token usage and other fields. The instructor called the extra fields "metadata" and said they are usually not shown to users.

The text the user needs is at `choices[0].message.content`. The index `0` picks the first choice. The API can return more than one choice when asked, so the code names the index explicitly.

Printing the whole object gives a messy result. Printing `content` gives the answer alone. The instructor showed this side by side.

**Practical rule.** Log the metadata if you need usage numbers. Show only the content to the user.

---

#### 6. Controlling output: max_tokens, stop and temperature

**Max tokens.** This sets an upper limit on the output length. The model stops when it reaches the limit, and the reply may end mid-sentence. The instructor set it to 100 and got a short list cut off partway. The limit is measured in tokens, not words. A token can be a whole word, part of a word, or punctuation, so 100 tokens is not 100 words.

**Stop.** This sets one or more text sequences. When the model is about to produce one of them, generation ends. The instructor used "10" as a stop sequence on a numbered list, so the reply stopped before item 11. A list of strings is allowed, for example positive, negative and neutral for a sentiment label. The first match ends the reply.

**Temperature.** This controls how varied the output is. The instructor's three values:
- Around 0: focused and predictable (the same question gives nearly the same answer).
- Around 1: more varied. This is the default and the one the instructor recommended for most work.
- 2: very random. The instructor's example produced text in many languages and mixed scripts.

**Correction or clarification.** Three points to check.
1. The instructor said temperature 2 is "absolute nonsense". That describes what happened in class. It is not a general rule. Outputs at high temperature are less predictable. Test before you use it.
2. The instructor said temperature 0 is "same answer every time". Temperature 0 is close to deterministic, but it is not guaranteed to be identical on every call.
3. The instructor said `max_tokens` and `stop` both act during generation. This is right. `max_tokens` counts tokens. `stop` counts a sequence. The instructor's kilometres and metres comparison captures the difference.

**[Added] A cost habit.** Set `max_tokens` while testing code, so a bad prompt cannot run up a large bill. Remove the cap when you need the full answer.

---

#### 7. Embeddings: text to vectors

An embedding model turns text into a list of numbers (a vector). The instructor used `text-embedding-3-small`, the cheapest option, and printed the first 100 numbers of one vector. Each number on its own does not mean much. The position of the whole vector in space carries the meaning: texts with similar meaning have vectors that are close together.

The instructor linked this to earlier NLP. Bag of words and TF-IDF counted words. Word2Vec and GloVe gave word vectors. Embedding models produce vectors that capture the meaning of a whole text, so "like" and "love" can land near each other even though they are different words.

**Correction or clarification.** The instructor said "one word can go into multiple numbers" and "tokens can be a word or part of a sentence". Both are fine as simplifications. The embedding model converts tokens into a vector for the whole input. The number of dimensions depends on the model.

```mermaid
flowchart LR
    T[Text input] --> TK[Tokenise]
    TK --> EM[Embedding model]
    EM --> V[Vector of numbers]
    V --> S[Similarity search later: cosine or dot product]
```

The RAG work later in the course depends on this step: embed the notes, embed the question, find the closest vectors.

---

#### 8. Image generation and saving the output

The image call returns the picture as base64 text, not as a file. The instructor showed the steps:

1. Call the images generate method with the model, a prompt, size, quality and `n=1`.
2. Read the base64 string from the response data.
3. Decode it into bytes.
4. Write the bytes to a `.png` file.

The instructor used the smallest size and low quality to save cost. The result was rough: the bus and the astronaut were blurred. The instructor compared it with a later, higher-quality output from the chat app and said the difference came from model choice and quality setting, not from the prompt.

**Correction or clarification.** The instructor said DALL-E models are "no longer available". Check the current platform list before you assume this. The instructor also said higher quality costs more. This is generally true. The exact prices change.

**Practical note from class.** A file with the same name is overwritten. Change the filename for each image.

---

#### 9. Cost, tokens and usage

The instructor was clear on three points.
1. A chat-app subscription and API usage are separate. Using the chat app does not reduce API credit.
2. Both input and output tokens count. The output is usually the bigger share.
3. Costs vary by model. Newer models usually cost more per token.

A student asked whether the cost is for input, output or both. The instructor's answer: both count, and output usually costs more per token. Image, audio and video outputs cost more than text.

The instructor showed the usage page. A new key showed almost no usage. The class's approximate spend was very small.

**Correction or clarification.** The instructor said "$10 is enough for the whole course". This was a class-level estimate and is not a promise. Check your usage after each lab.

---

#### 10. Key takeaways

1. Never paste a key into code. Use Method 3 (prompt, then environment variable), and keep a `.env` file out of Git.
2. Create the client once. Every call goes through it.
3. The chat call takes a model and a messages list with system, user and assistant roles.
4. Read `choices[0].message.content`. Metadata is for logs.
5. `max_tokens` caps length in tokens. `stop` ends at a sequence. Temperature controls variety.
6. Embeddings turn text into vectors. Similar meaning means nearby vectors.
7. Image calls return base64. Decode and save to a file.
8. Cheap models for practice. Check usage after each lab.

---

#### 11. Self-test

1. Why is pasting the key into the notebook the worst method?
2. What must a key file contain, and what must it not contain?
3. What does `getpass` do, and why does it help?
4. Name the three roles in a chat message list.
5. Where is the reply text in the response object?
6. How is `max_tokens` different from `stop`?
7. What does a higher temperature do?
8. What does an embedding represent?
9. What format does the image call return, and what must you do before you can view it?
10. Do input tokens count towards cost?

**Answer key**

1. The key is exposed in plain text, so anyone who sees the code can spend the balance.
2. Only the key. No spaces, no second key, no other text.
3. It asks the user for the key with a hidden input box, so the key is not typed into code or shown on screen.
4. System, user and assistant.
5. In `choices[0].message.content`.
6. `max_tokens` caps the number of tokens. `stop` ends generation when a sequence appears.
7. It makes the output more varied. Around 0 is focused, around 1 is more varied, and 2 is very random.
8. The meaning of a text, as a vector of numbers, so similar texts have nearby vectors.
9. Base64 text. Decode it to bytes and save the bytes as a PNG file.
10. Yes. Both input and output tokens count.

---

#### 12. Hands-on practice (newly proposed)

**Exercise 1: Key handling (15 minutes).** Write a script that prompts for the key with `getpass`, stores it in an environment variable, and creates the client. Check that the key never appears in the file or in the output.
- Pass: `grep -r` for your key prefix finds nothing in the project folder.

**Exercise 2: Output control (20 minutes).** Ask for a numbered list of ten data science topics. Run it with `max_tokens=50`, then with `stop` set to the text "6", then with no limits. Write down the output length in each case.
- Pass: you can say which setting cut the output and where.

**Exercise 3: Temperature (15 minutes).** Ask the same question three times at temperature 0 and three times at temperature 1. Compare the wording.
- Pass: the temperature-0 replies are closer to each other than the temperature-1 replies. Exact matches are not required.

**Exercise 4: Embeddings (20 minutes).** Embed five short sentences: two about cooking, two about football, and one about cooking again. Compute the cosine similarity between each pair in code.
- Pass: the two cooking sentences are more similar to each other than to the football sentences.

**Exercise 5: Image file (10 minutes).** Generate one small image, decode the base64, and save it with a unique filename.
- Pass: the file opens and matches the prompt roughly.

**Solutions and checks.** The checks are stated with each exercise. Record your token usage before and after the labs.

---

#### 13. Source gaps and open questions

- The Drive folder "04th Oct-Prompt eng hands on" was not opened. It is probably the code notebook. Open it and check the exact code, the file path and the model name used.
- The instructor's model names and prices are not reliable from the transcript. Check the platform before any lab.
- The instructor said DALL-E models are no longer available. Check.
- The instructor's Gemini section was deferred to a later class (recording 26, 26 Sep or 9 Oct; see the course index).
- The instructor's remark about `max_tokens` being deprecated: check the current chat API docs for the right field name.

---

#### 14. Coverage checklist

- [x] Recording 24 transcript read in full (731 lines).
- [x] Three key-handling methods, with the reason each is ranked as it is.
- [x] Client creation and model listing.
- [x] Chat roles and the response object.
- [x] `max_tokens`, `stop`, `temperature`.
- [x] Embeddings, linked to earlier NLP and to RAG.
- [x] Image generation and base64 decoding.
- [x] Cost, tokens and usage.
- [x] Corrections labelled.
- [ ] Drive folder "04th Oct-Prompt eng hands on" not yet opened.
- [ ] Gemini hands-on not covered in this class.

#### 15. References

- OpenAI API documentation, chat completions and embeddings: https://platform.openai.com/docs/api-reference
- Python `getpass` module: https://docs.python.org/3/library/getpass.html
- Python `os.environ`: https://docs.python.org/3/library/os.html#os.environ
- python-dotenv: https://pypi.org/project/python-dotenv/

These references are from my knowledge of the sites. Check the current pages before you cite a specific parameter name.


---


## Chapter 5: 10 Oct 2026: Prompt Task Patterns, Roles, and Chain of Thought

#### 10 Oct 2026: Prompt Task Patterns, Roles, and Chain of Thought

**Lesson date:** Saturday 10 Oct 2026 (the instructor says "today, 10th October" on screen, and the class ran as a Saturday morning session).
**LMS recording:** 25, "Learnvista_Prompt_Engineering_Training_Essentials" (about 3 h 22 min, 684 timestamped lines)
**Drive folder:** Not yet located. The instructor created a file in the drive for the class; the exact folder is still to be confirmed.
**Status:** Full transcript read. Concept notes with code explained in words. Corrections are labelled. The Gemini demonstration was postponed in class.

---

#### 1. Scope

This class moved from the basic API call to the common task patterns an engineer will meet, and it set out a clear view of roles.

1. A reusable function for the chat call, so the same code can run many prompts.
2. Roles and character: the system message, the user message, the assistant reply, persona and tone.
3. Zero-shot classification (sentiment of product reviews, with no examples).
4. Few-shot classification (the same task with labelled examples).
5. Structured output with paired input and output.
6. Code generation (a machine learning pipeline for the Titanic data set) and SQL generation.
7. Information extraction from a clinical note into a table.
8. Translation into several languages.
9. Chain of thought, with a worked pen-counting example.
10. A boundary: the difference between using a chat application and building on a model through an API.

```mermaid
flowchart TD
    A[Reusable get_completion function] --> B[Roles: system, user, assistant]
    B --> C[Zero-shot: no examples]
    C --> D[Few-shot: examples in the prompt]
    D --> E[Structured output: review and response pairs]
    E --> F[Task patterns: code, SQL, extraction, translation]
    F --> G[Chain of thought: step-by-step reasoning]
```

---

#### 2. A reusable function for the chat call

**Concept.** Every prompt in this class went through one function. The function takes a prompt and an optional model name and temperature, builds a messages list with a single user message, calls the chat endpoint, and returns the response. The instructor said the same function was called "a hundred times" in the class.

**Why it matters.** Each prompt is a different *input*. The function is the *back end*. Separating them is standard practice: one place to change the model, the temperature or the error handling.

**Front end and back end, as the instructor used it.** The instructor treated the notebook cell that *defines* the prompt as the back end, and the cell that *calls* it with a user question as the front end. The instructor said this was a simplification because there was no real user interface in the notebook.

**Correction or clarification.** The instructor used the call `openai.ChatCompletion.create` in the code and said it was current. That is the form from the older OpenAI Python SDK (before version 1.0). In the current SDK the call is `client.chat.completions.create`, where `client` is an `OpenAI(...)` object. The instructor also said that if you use the client-object method, the call should be on `client`, and if you use the package-level key, the call should be on `openai`. That is right for the older SDK. For the current SDK, use the client object. The 4 Oct notes cover this.

---

#### 3. Roles, personas and tone

This was the most confusing part of the class, because students mixed up user, system, assistant, persona and tone. The instructor's corrected picture:

- **User:** the person asking. In a message list, the content of the user role is the question.
- **Assistant:** the model's reply, which returns to the user through the app.
- **System:** the instructions the developer gives the model. These sit behind the chat and shape how the model answers. The instructor said that a model cannot know how to answer without instructions, so the system message is where those instructions go.
- **Persona (or character):** the character the model is asked to adopt, for example "act as a product review analyst" or "act as a nutritionist".
- **Tone:** how the model talks, for example polite or rude. The instructor's example was capital letters and blunt wording reading as rude.

```mermaid
sequenceDiagram
    participant U as User message
    participant S as System instructions
    participant M as Model (for example GPT-4o mini)
    participant A as Assistant reply
    U->>M: Question (role user)
    S->>M: Rules, persona, tone (role system)
    M-->>A: Generated text (role assistant)
    A-->>U: Shown to the person
```

**Correction or clarification.** Three corrections.
1. The instructor said the system message is "mandatory". In the chat API, the system message is optional. If you do not send one, the model uses its default behaviour. The instructor later said the same thing ("it is not compulsory"), so the two statements conflict. Use the optional reading.
2. The instructor's "persona vs role" split (role is the job, persona is the character) is a useful thinking aid. In practice both usually go in one system message. The API does not enforce a difference.
3. The instructor distinguished the chat application (for example ChatGPT) from the model behind it (for example GPT-4o mini). This is correct. The application can change which model it uses, so the model name in your code is what you control.

**The instructor's point about training.** The instructor said a prompt engineer does not train the model in the sense of changing its weights. The prompt engineer shapes the input and the instructions. Training a new model or a new behaviour is a different job, and the instructor said it is expensive. This is consistent with the 3 Oct notes.

---

#### 4. Zero-shot classification: sentiment of product reviews

**Task.** Two product reviews, one positive (a Bluetooth speaker) and one negative (a kitchen blender that fails on tough food). The prompt asks the model to act as a product review analyst and to answer with one word: positive, negative or neutral.

**What zero-shot means here.** No example of the answer is given. The model relies on what it learned in pre-training. The instructor's definition: "there is no specific example that you have given".

**The code pattern taught.**
1. Put the reviews in a list.
2. Loop through the list. For each review, build a prompt that holds the persona, the instruction (one of the three labels) and the review text.
3. Call the reusable function and store the answer.
4. Pair each review with its answer and print the pair, so the reader sees review then response.

**Why pairs.** The instructor showed that printing all reviews and then all answers confuses the reader. Pairing with `zip` gives the reader a clear review-response sequence. The instructor's conclusion: the user needs to see which answer goes with which review.

**Check the answers.** Both reviews were labelled correctly in class.

---

#### 5. Few-shot classification: the same task with examples

**Task.** The same two reviews, but this time the prompt gives labelled examples first. The examples were a positive phone review and a negative laptop review. The instructor also asked for a smiley face instead of the words, to show that the output format can change.

**What few-shot means here.** The prompt holds one or more examples of input and the expected output. The instructor's wording: "how a positive review looks and how a negative review looks".

**Why this matters.** The examples teach the format and the reasoning pattern. Changing the output style (words, symbols or letters) requires only changing the instruction and the examples.

**Correction or clarification.** Few-shot is a count of examples, and the instructor said "anything between three and four" and "anything above one". The usual definition is "two or more", and the term describes what you provide, not a fixed number. The 3 Oct notes cover this in detail.

**Points the instructor made.**
- The examples do not have to match the reviews in topic. The sentiment examples used a phone and a laptop; the test reviews were a speaker and a blender. The model still classified correctly.
- The examples can use any wording or symbols your team uses. The model follows the pattern you give.
- The model understands sentiment through the meaning of its words, and the instructor said this is where the older NLP steps (bag of words, TF-IDF, word vectors) are now handled inside the model.

---

#### 6. Code generation: a Titanic model pipeline

**Task.** A prompt asks the model to act as a machine learning expert and to generate Python code for the Titanic data set. The requested steps: loading, pre-processing, exploratory analysis, visualisation, a train-test split, three models (logistic regression, decision tree and random forest), evaluation, and a recommendation.

**What the instructor showed.** The model returned a complete notebook-style script that covered each step. The instructor said that a student could paste the code into Jupyter, run it, and debug any version issues.

**The instructor's three points.**
1. Writing the prompt is faster than writing the pipeline by hand.
2. The student still needs to understand the code, because the model can skip steps or make mistakes. The usual disclaimer ("ChatGPT can make mistakes") applies.
3. Debugging is still required. A prompt can ask the model to debug its own errors, but the student must read the output.

**Practical rule.** Use generated code as a first draft. Check each step against what you know about the data (missing values, leakage, class balance) before you trust the final model choice.

---

#### 7. SQL generation

**Task.** A prompt asks the model to act as an SQL expert and write a query for the top five salaries in the data science department, given a short table schema.

**The instructor's point.** The student did not need to know SQL to ask for the query, but a person who does know SQL can check it. The instructor's warning: a model can produce a query that looks correct and returns wrong results, so run it on test data.

**Correction or clarification.** The instructor said a query "can be validated". In practice, validate by running it against a test database and comparing a few results against a hand check.

---

#### 8. Information extraction from a clinical note

**Task.** A clinical note written by a doctor, full of abbreviations (CAD, DM2, CHF). The prompt asks the model to extract symptoms, mark each one as present or denied, give a probability (high, medium or low) with a reason, present the result in a markdown table, expand every acronym, and add an appendix table for the acronyms.

**What it shows.** Information extraction turns free text into structured output. The instructor said this is common in medical and legal work, where a long document has to yield specific fields.

**Important limit.** The instructor's example used a clinical note as a teaching case. Any medical use needs clinical validation and professional oversight. The model's probability labels are not clinical measures.

---

#### 9. Translation

**Task.** A short English greeting translated into several Indian languages and others. The prompt set the role (an expert translator), the source and target languages, and the text.

**What the class found.**
- Most languages came out well. The instructor asked the students to check their own languages.
- Some outputs were wrong or unclear. Kannada and Tulu looked similar in the output. One reply said that Dravidian is a language family, not a single language, and asked for clarification.
- The instructor said that a model may not be trained well on every language, and that newer models usually do better.

**Practical rule.** Check translations with a native speaker before you publish them. Do not rely on the model alone.

**Token note.** The instructor said that translating many languages uses many tokens. Test with one or two languages first.

---

#### 10. Chain of thought

**Concept.** Chain of thought asks the model to work through a problem step by step before it gives the answer. The instructor's example:

- Question: a shop bought 20 pens on Monday, 30 on Tuesday and 50 on Wednesday, and sold 15 on Friday. How many are left?
- With "think step by step", the model listed the total bought (100), the total sold (15), and then subtracted to give 85.
- Without that instruction, the model still gave a step-by-step answer in this case, because it had been trained to do so. The instructor said that newer models often explain their working even when asked for the answer alone.

**The instructor's points.**
1. Chain of thought is a prompting technique, not a model. The model's training decides how much it explains.
2. The technique helps with multi-step problems: arithmetic, logic and research-style reasoning.
3. For simple questions the difference is small. It shows up in harder problems.

**Correction or clarification.** The instructor said the model is "trained on chain of thought". Some models are trained to reason step by step, which is a training property. The prompt asks for steps and the model decides how to show them. Treat "trained on CoT" as a model property and "step by step" as a prompt request.

**Reference.** Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (2022), arXiv:2201.11903. Cited from my knowledge of the paper, not re-fetched.

---

#### 11. Application versus model

The instructor ended the theory with a boundary that matters for interviews.

- **Application:** what the user sees (for example, a chat app). The user does not choose the model directly and does not see the system instructions.
- **Model:** the LLM that generates the output (for example, GPT-4o mini). The developer chooses the model by name.
- **Your role as a developer:** choose the model, write the system instructions and prompt, control parameters such as temperature, and check the output.
- **Limit:** building a new foundation model is very costly, so most work uses pre-trained models and builds applications around them. The instructor said a team building a chatbot uses a pre-trained model and designs the prompt, retrieval and interface around it.

```mermaid
flowchart LR
    U[User] --> APP[Application: chat app or your product]
    APP --> SYS[System instructions you write]
    SYS --> MOD[Model: pre-trained LLM]
    MOD --> APP
```

---

#### 12. Practical tips the class gave

- Set a low-cost model for practice, and keep max tokens in check.
- Pair inputs and outputs when you print results, so the reader can follow.
- Use the same reusable function across many tasks, and change only the prompt.
- Check model output on your own data before you trust it.
- Keep the key and the environment clean (see the 4 Oct notes).

---

#### 13. Key takeaways

1. One reusable chat function makes a prompt library easier to test.
2. The system message holds the rules, the user message holds the request, and the assistant message holds the reply.
3. Zero-shot relies on pre-trained knowledge. Few-shot adds labelled examples.
4. Pairing inputs and outputs is how you make results readable.
5. Code and SQL generation speeds up drafts, but you must check the output.
6. Extraction and translation are standard task patterns. Both need checks.
7. Chain of thought asks for step-by-step reasoning. It helps most on multi-step problems.
8. Developers build on pre-trained models. Training a new model is a separate, expensive job.

---

#### 14. Self-test

1. What does the reusable function do, and why keep it separate from the prompt?
2. Which role holds the developer's rules?
3. What is the difference between zero-shot and few-shot prompting?
4. Why pair each review with its response when printing?
5. Name two checks you should run on generated code.
6. Why does an extraction prompt ask for both presence and probability?
7. What does chain of thought ask the model to do?
8. Is chain of thought a model or a prompting technique?
9. What is the difference between an application and a model?
10. Why do most developers not train a model from scratch?

**Answer key**

1. It calls the chat endpoint with a prompt and returns the reply. Keeping it separate means you change the prompt without rewriting the call.
2. The system role.
3. Zero-shot gives no examples. Few-shot gives labelled examples in the prompt.
4. So the reader can see which answer belongs to which input.
5. Run the code on test data, and read each step against your knowledge of the data. Also check the output for skipped steps.
6. Presence tells you what the note says. Probability tells you how sure the model is, which matters when the source text is uncertain.
7. Work through the problem in steps before giving the answer.
8. A prompting technique. The model's training decides how it responds.
9. An application is what the user sees. A model is the LLM that generates the output.
10. Training a model is very expensive. Most work uses pre-trained models and designs the prompt and the application around them.

---

#### 15. Hands-on practice (newly proposed)

**Exercise 1: Reusable function (15 minutes).** Write `get_completion(prompt, model, temperature)` that returns only the text. Call it with three prompts.
- Pass: changing the prompt does not require editing the function.

**Exercise 2: Zero-shot vs few-shot (25 minutes).** Use six reviews you write yourself, two each of positive, neutral and negative. Run them zero-shot, then few-shot with two examples.
- Pass: you can name the reviews that changed label and say why.

**Exercise 3: Extraction table (20 minutes).** Write a short paragraph of your own with three abbreviations. Ask for a table of symptoms (or facts), with present or absent and an expanded acronym.
- Pass: every abbreviation is expanded in the table.

**Exercise 4: Chain of thought (15 minutes).** Use a three-step word problem. Ask once with "think step by step" and once without.
- Pass: you can point to a step the step-by-step answer shows that the short answer hides.

**Exercise 5: Translation check (15 minutes).** Translate one sentence into two languages you know. Ask a fluent speaker to check.
- Pass: the speaker finds no error, or you record each error and fix the prompt.

**Solutions and checks.** The checks are stated with each exercise. Record token use before and after.

---

#### 16. Source gaps and open questions

- The Drive folder for the 10 Oct class is not yet located. Check the Drive connector for "10th Oct" or "Oct 10" and the Learnvista folder naming.
- The Gemini demonstration was postponed. It should be covered in a later class (the course index has the dates).
- The instructor said "system is mandatory" and then "not compulsory". Confirm with the current API docs.
- The instructor's model names are partly garbled in the auto-transcript. Check current model names before a lab.
- The OpenAI SDK form (package-level or client object) differs between old and new versions. Check the version you install.

---

#### 17. Coverage checklist

- [x] Recording 25 transcript read in full (684 lines).
- [x] Reusable function, roles, persona and tone.
- [x] Zero-shot and few-shot sentiment classification.
- [x] Structured output with paired review and response.
- [x] Code generation, SQL generation, information extraction, translation, chain of thought.
- [x] Application versus model.
- [x] Corrections labelled (system message optional; SDK form; training vs prompting; CoT as a technique).
- [ ] Drive folder for 10 Oct not yet located.
- [ ] Gemini demonstration postponed.

#### 18. References

- Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (2022). arXiv:2201.11903. https://arxiv.org/abs/2201.11903
- OpenAI API documentation, chat completions: https://platform.openai.com/docs/api-reference

These references are from my knowledge of the sources, not re-fetched in this session. Check them before you cite them.


---


## Chapter 6: 11 Oct 2026: Gemini API, Closed and Open Domain Prompts, Summarisation, and Data Safety

#### 11 Oct 2026: Gemini API, Closed and Open Domain Prompts, Summarisation, and Data Safety

**Lesson date:** Sunday 11 Oct 2026 (the 10 Oct class said Gemini would follow "tomorrow", and this class opened with "any questions from yesterday").
**LMS recording:** 26, "Gemini_API_Setup_and_Secure_Development_Guide" (about 3 h 11 min, 111,817 characters of transcript)
**Drive folder:** Not yet located. The instructor said a folder with the code was shared in Drive.
**Status:** Full transcript read. Concept notes with the code pattern explained in words. Corrections are labelled. Several students hit free-tier limits and the class switched models live.

---

#### 1. Scope

This class repeated the 10 Oct prompt tasks with Google's Gemini API, then added two new task types and a data-safety discussion.

1. Create a Gemini API key in Google AI Studio and store it the same way as the OpenAI key (4 Oct notes).
2. Install the current Google GenAI SDK and list available models.
3. Make a basic call with `client.models.generate_content`, and compare it with the OpenAI chat call.
4. Use a configuration object for temperature and output limits.
5. Repeat zero-shot and few-shot sentiment, and the code-generation example.
6. Closed-domain and open-domain prompts (answering from a supplied document versus answering from general knowledge).
7. Document summarisation.
8. Data safety: why confidential company data should not go into a public chat tool.

The class ended with a poll (71% of students chose to start the chatbot next week), so the chatbot work is in the next class.

```mermaid
flowchart TD
    A[Gemini API key in AI Studio] --> B[Store key the same way as OpenAI]
    B --> C[Create client with google-genai]
    C --> D[client.models.generate_content]
    D --> E[Config: temperature and output limit]
    E --> F[Repeat zero-shot and few-shot tasks]
    F --> G[Closed domain: answer only from supplied text]
    G --> H[Open domain: general knowledge]
    H --> I[Summarise a long document]
    I --> J[Check data safety before sending company data]
```

---

#### 2. The Gemini key and SDK

**Key.** The key is created in Google AI Studio using its "Create API key" option, which uses a default project. The instructor kept the key in a private notepad file and pasted it in when prompted. The Gemini key is separate from the OpenAI key, so a Gemini call with an OpenAI key fails with an "API key not valid" error (seen in the final student question of the class). The free tier has limits, covered in section 5.

**SDK.** The package is `google-genai`, installed with pip. The instructor warned that Google's Python SDKs change often. An older package named "Google Generative AI" was replaced by `google-genai`. When a command fails, check the current documentation or ask an assistant for the current equivalent.

**Reading the key.** The instructor said there are different ways to read the key: from a file, or by passing it directly. The class used an environment variable set through `os.environ` and an input box. The instructor's key takeaway was that these steps are the same across LLM providers, and students should be able to write this part without copying. The exact variable name and call are in the class code, which was pasted into the chat. The SDK's documented default environment variable for Gemini is `GEMINI_API_KEY`, but check the current SDK docs before relying on that.

**Correction or clarification.** Hard-coding a key in a notebook is poor practice, even for a short test. Store keys in a file outside version control or an environment variable.

---

#### 3. The Gemini call and the mapping to OpenAI

The basic call is `client.models.generate_content(model=..., contents=...)`. The response has a `.text` attribute, which holds the reply. Compare this with OpenAI's chat call, which returns a response object with `choices[0].message.content`.

| Idea | OpenAI (4 Oct and 10 Oct) | Gemini (this class) |
|---|---|---|
| Client | `OpenAI()` | `genai.Client()` |
| Call | `client.chat.completions.create` | `client.models.generate_content` |
| Input | `messages` list with roles | `contents` (text or a list of parts) |
| Reply text | `choices[0].message.content` | `response.text` |
| Settings | `temperature`, `max_tokens`, `stop` | A config object with `temperature` and output limits |

The instructor's point: the concepts are the same. Only the method name and the settings object change. If you use another provider, look up the equivalent call and keep the prompt the same.

```mermaid
sequenceDiagram
    participant C as Your code
    participant G as genai.Client
    participant M as Gemini model
    C->>G: generate_content(model, contents, config)
    G->>M: Request with prompt and settings
    M-->>G: Generated content
    G-->>C: response.text
```

**Correction or clarification.** The configuration object is passed to the call as a `config` argument, and the function that wraps the call (the `get_completion` helper from 10 Oct) takes the prompt, model name and configuration as inputs. The model name affects cost, quality and availability, so it still matters for practice. The instructor's point was that the code pattern is the same across providers.

---

#### 4. Configuration: temperature and output limits

The instructor set `temperature` and a maximum output limit in a configuration object, and then passed it to the call. The same ideas from the 4 Oct notes apply:
- Low temperature gives a more focused answer.
- Higher temperature gives more variation.
- An output limit cuts the answer short. The reply may end mid-sentence.

The class did not compare temperature 2 for Gemini, and it was not needed. Check the documented range for the model you use.

---

#### 5. Model access, quotas and the free tier

This class was affected by free-tier limits. Several models returned a "high demand" or "resource exhausted" error. The instructor's guidance:

1. An error about demand or resource limits is not a code error. It means the model has reached a usage limit for the free tier.
2. Change the model name to another model in the list and try again.
3. If every model is blocked, wait and try later. Limits reset with time.
4. For practice, the free tier is enough. For production, use a paid tier.

**Correction or clarification.** The instructor said the free Gemini tier is "more frustrating" than the paid OpenAI option. This is a fair observation from class, not a general rule. Check the current Google pricing and quota pages before you plan a lab, because limits change.

**Practical note.** Model names change. The names in the transcript are partly garbled, and some were no longer available for new users. Copy the current model name from the model list in your own account.

---

#### 6. Repeating the tasks: zero-shot, few-shot, code, and pairing

The class reran the same review task as on 10 Oct. The instructor kept the same reviews and the same prompt to make the comparison easier. The output was the same kind of answer: a sentiment label for each review, paired with the review.

**Zero-shot.** No example, only the instruction: act as a product review analyst, answer positive, negative or neutral.

**Few-shot.** Two labelled examples are added to the prompt (a positive phone review and a negative laptop review). The output format can be words or symbols.

**Code generation.** The same Titanic machine learning request as on 10 Oct. The Gemini answer was similar in structure to the OpenAI answer, with a few differences: it suppressed warnings, it created a smaller temporary data frame instead of loading the real file, and it included evaluation metrics (accuracy, precision, recall, F1 and a confusion matrix). The instructor's advice was the same: run the code cell by cell and check each step.

**Pairing.** The `zip` pattern pairs each review with its response so that the printed output reads review, then response.

**Key point the instructor made.** Only the function call changes between providers. The prompt, the loop and the pairing stay the same.

---

#### 7. Closed-domain and open-domain prompts

These are two different ways to answer a question.

**Closed domain.** The answer must come from a supplied text. The prompt gives the context, for example a consumer survey report, and asks a question about it. The model answers from the report. If you ask about something not in the report, the model should say so.

Example from class: the prompt says "using the following context information, answer the question to the best of your ability", then gives the survey text and asks for the average mortgage payment increase. The model answered from the report and quoted the figure. Asked about a movie not in the report, the model said the context did not cover it.

**Open domain.** No context is supplied. The model answers from what it learned in training. Most earlier tasks in the course were open domain.

**Correction or clarification.** The instructor said the model "reads the context" in the same way as a student in an open-book exam. Closed-domain answers depend on the context you supply, and the prompt tells the model to stay within it. This is a prompting pattern, not a change in the model. The instructor also showed open-domain questions where the model refused. Some refusals were about recent events beyond the model's training date, and some were about private information. A refusal is not always a failure.

**Important limit.** Open-domain answers about the future (for example, which stocks will rise tomorrow) cannot be predicted by a language model. The model should say so. Check any answer you plan to use.

**Practical link to RAG.** In a real system the context is not one paragraph. It is a large knowledge base, and a retrieval step chooses the relevant passages before the prompt is built. The instructor said that is the RAG architecture covered later in the course. The prompt pattern stays the same.

---

#### 8. Document summarisation

**Task.** A long document (a health information text about respiratory infections) is passed in a variable, and the prompt asks for a summary. The output was a short summary of the main points.

**Why it matters.** Summarisation is a common daily task. The prompt pattern is simple: give a role, the document and the instruction.

**Practical rule.** Name the variable for the document clearly, for example `document`, `context` or `report`. The name does not change how the model works, but it helps you read your own code later.

---

#### 9. Data safety: why confidential data does not go into a public chat tool

The instructor spent time on this, and it matters for any job.

**The argument.**
- Public chat tools store chat history for the user, and their terms set how the data may be used.
- Most companies set rules for what staff may paste into public tools.
- A company's confidential material (contracts, salaries, product plans, customer data) must not be pasted into a public chat tool. Doing so can breach the company's agreements and the law.
- For practice, use dummy or public data. Companies usually give students dummy data for this reason.

**The instructor's point about API calls.** The instructor said that an API call sends the input to the model and returns the output, and that the input is not stored in a way that makes it public. He also said that more security can be added in later classes.

**Correction or clarification.** This is an important correction. The instructor said API inputs are "not stored anywhere". Do not assume this. Each provider has its own data-use and retention rules, and these may differ between free and paid tiers, and between chat apps and the API. Before you send real data to any model, read the current data-use policy for that product and tier, and check with your organisation's security team. For confidential data, use an approved, contracted service and follow your company's rules.

**The instructor's analogy.** Reading a long employment contract, or a cigarette warning label: the important line is in small print. Treat an AI data policy the same way and read it.

---

#### 10. Practical tips from class

- Keep the key storage the same across providers (see the 4 Oct notes).
- Practise reading the key by writing the code again without copying. The instructor asked students to do this before next week.
- When an error mentions demand or a resource limit, change the model name first.
- If output stops mid-way in Colab, the environment may be the problem. Try a local Jupyter notebook.
- Check the API key provider. A key from one provider sent to another gives an "invalid key" error.
- Use dummy data for practice, and keep real data out of public tools.

---

#### 11. Key takeaways

1. Gemini and OpenAI differ in method names and settings objects, not in the prompt concepts.
2. The same task pattern (zero-shot, few-shot, pairing) works with either provider.
3. Closed-domain prompts answer from supplied text. Open-domain prompts answer from training.
4. A model can refuse questions beyond its training data or about private matters.
5. Summarisation is a single prompt over a document. Real systems add retrieval (RAG) first.
6. Data safety depends on the provider, tier and contract. Read the policy before you send real data.
7. Free tiers have usage limits. Switch models or wait.

---

#### 12. Self-test

1. What does `genai.Client()` read by default?
2. What is the reply text attribute in the Gemini response?
3. How does closed-domain differ from open-domain prompting?
4. Why does the instructor say model names matter less than the call pattern?
5. What should you do when a model returns a resource-limit error?
6. Why should confidential data not go into a public chat tool?
7. What is the instructor's claim about API data storage, and what is the correction?
8. What does a `zip` pairing do in the output?

**Answer key**

1. It reads `GEMINI_API_KEY` from the environment when no key is passed.
2. `response.text`.
3. Closed domain answers only from supplied context. Open domain answers from the model's training.
4. The call pattern is portable across providers. The model name changes cost, quality and availability, so it still matters for practice.
5. Change the model name, or wait and try later. It is a usage limit, not a code error.
6. Public tools may store and reuse data under their terms, and company rules and contracts usually forbid it.
7. The instructor said inputs are not stored. Correction: this depends on the provider, tier and terms. Read the current policy.
8. It pairs each input with its output, so the reader can see which answer belongs to which input.

---

#### 13. Hands-on practice (newly proposed)

**Exercise 1: Read the key, then write the call from memory (20 minutes).** Open a new notebook and write the Gemini key reading code without copying from the old one. Run a one-line prompt.
- Pass: the call returns text, and the key never appears in the notebook.

**Exercise 2: Same prompt, two providers (30 minutes).** Use one zero-shot review prompt with OpenAI and with Gemini. Compare the labels.
- Pass: the labels match for at least four of six reviews, and you can name any differences.

**Exercise 3: Closed domain (20 minutes).** Paste a short article you write (one paragraph of invented facts). Ask three questions inside the article and one outside it.
- Pass: the first three answers use only the article, and the outside question is refused or flagged.

**Exercise 4: Summarise a document (15 minutes).** Summarise a public document of about two pages. Ask for three bullet points and one sentence.
- Pass: each bullet is traceable to a passage in the document.

**Exercise 5: Data policy check (15 minutes).** Find the current data-use policy for the free tier and the paid tier of one provider. Write three sentences on what it says about training and retention.
- Pass: your three sentences cite the page you read and the date you read it.

**Solutions and checks.** Each exercise states its pass condition. Record which model names worked on the day.

---

#### 14. Source gaps and open questions

- The Drive folder for the 11 Oct class was not located in this session. Search the Drive connector for "11th Oct" or "Gemini" in folder names.
- The model names in the transcript are partly garbled and may no longer exist. Check the current list in your account.
- The data-storage point in section 9 needs the current provider policy. Do not rely on the class statement.
- The class ended with the chatbot work postponed to the next week. Recording 27 covers it.

---

#### 15. Coverage checklist

- [x] Recording 26 transcript read in full.
- [x] Gemini key creation and reading, with the correction on the variable name.
- [x] `generate_content`, the mapping to OpenAI, and configuration.
- [x] Free-tier limits and model switching.
- [x] Zero-shot, few-shot, code generation and pairing repeated on Gemini.
- [x] Closed-domain and open-domain prompts, with limits.
- [x] Document summarisation.
- [x] Data safety, with the correction on API storage.
- [x] Poll outcome and next topic.
- [ ] Drive folder for 11 Oct not yet located.

#### 16. References

- Google GenAI Python SDK documentation: https://ai.google.dev/gemini-api/docs
- Google AI Studio: https://aistudio.google.com/
- OpenAI API documentation (for the mapping table): https://platform.openai.com/docs/api-reference

These references are from my knowledge of the sites. Check the current pages before you cite a specific method or policy.


---


## Chapter 7: 16 Oct 2026: Chatbot Loop, Memory, System and Assistant Roles, Flipped Interaction, LangChain Overview, and a First Streamlit App

#### 16 Oct 2026: Chatbot Loop, Memory, System and Assistant Roles, Flipped Interaction, LangChain Overview, and a First Streamlit App

**Lesson date:** Not confirmed. Tentatively 16 Oct 2026, from the earlier LMS listing. The Drive folder "18th oct - VSCODE" may belong to this session, so check the LMS date header and the Drive folder before relying on this date.
**LMS recording:** 27, "Prompt_Engineering_and_AI_Chatbot_Development_Workshop" (about 3 h 13 min, 123,201 characters of transcript)
**Status:** Full transcript read. The session was disrupted by the instructor's network and power problems, so the first hour and a break are partly repeated. Concepts below are written as prose, with diagrams. Corrections are labelled.

---

#### 1. Scope

The class moved from single prompts to a conversation. It covered:

1. Writing an OpenAI chat call as a reusable function.
2. Why a plain prompt loop does not remember anything, and how to fix that with a history list.
3. The three roles (system, user, assistant) and what each one does in a request.
4. Prompt control as a first layer of restriction (the "data science only" assistant).
5. A brief overview of LangChain as a way to change model providers with fewer code edits.
6. Flipped interaction, where the model asks the questions and the learner answers.
7. A first Streamlit front-end app, with installation troubleshooting.

```mermaid
flowchart TD
    A[Reusable chat function] --> B[Infinite input loop with exit words]
    B --> C[Prompt restriction through a system message]
    C --> D[No memory: each call is independent]
    D --> E[History list of user and assistant messages]
    E --> F[Roles: system, user, assistant]
    F --> G[LangChain overview: one call shape across providers]
    G --> H[Flipped interaction: model asks, learner answers]
    H --> I[Streamlit front end: text input, text area, button]
```

---

#### 2. A reusable chat function

The instructor wrapped the OpenAI chat call in a function, so each new prompt needs only a function call. The request has a list of messages. The first is a system message that sets the assistant's persona and rules. The second is the user's message.

The persona used in class was an educational counsellor for a data science institute. A second persona was a teaching assistant for a data science course, with an instruction to decline off-topic questions.

Two points from the instructor:
- A system message is a control written by the developer. It is part of the request every time.
- The user message is what the learner types.

**Correction or clarification.** The instructor described the model in this class as "GPT-4o mini" and at one point "GPT-4". These are different models. Use the model name from your own account and check it against the current OpenAI model list.

---

#### 3. The input loop and exit words

The loop reads input, sends it to the chat function, prints the reply, and repeats. To stop, the loop checks the lower-cased input against a list of exit words (bye, close, exit, quit).

**How the exit check works.** The check compares whole strings. Typing `exit` stops the loop. Typing `please exit` does not, because the string is not an exact match. The instructor showed this and said that the loop is hard-coded. A chatbot that needs natural exit detection should detect the intent, for example with a model call or a small classifier, not a list of words.

**How the restriction works.** The system message told the model to answer only data science questions and to decline other topics. The instructor showed that "What is the latest political news in India?" was declined, while "Explain deep learning" was answered. He also showed that "How can I close my kernel?" was answered, because the model read the question in a technical sense.

**Correction or clarification.** The instructor called the system-message restriction "a first layer of security", and said that a model would not answer a request to harm someone. A system message is a soft instruction, not a security boundary. A user can often change it with a clever prompt. Real controls use input checks, output checks, moderation endpoints, and limits on what tools the model may call. Treat prompt instructions as one part of a defence, not the defence itself.

---

#### 4. The memory problem

When the learner gave their name in one turn and asked for it in the next, the bot said it did not know. The reason is that each request is independent. The model receives only the messages sent in that request. Nothing is stored on the server between calls by default.

The fix is to keep a list of messages and send the whole list each time.

```mermaid
sequenceDiagram
    participant U as User
    participant App as Your code
    participant H as History list
    participant M as Model
    U->>App: Message
    App->>H: Append user message
    App->>M: Send full history (system + all turns)
    M-->>App: Reply
    App->>H: Append assistant reply
    App-->>U: Show reply
```

With the history in place, the bot answered "your name is Swapna" several turns later, and it recalled the first question asked.

---

#### 5. Roles: system, user and assistant

Each message in the list has a role. The roles are fixed names that the API understands. A custom name such as "teacher" is not a valid role.

| Role | Who writes it | What it does |
|---|---|---|
| system | The developer | Sets persona, rules, what to answer and what to refuse |
| user | The learner | The question or message |
| assistant | The model's earlier replies, saved by your code | Gives the model the earlier answers so it can stay consistent |

The instructor's analogy: the system role is the classroom rules, the user is the student, and the assistant is the teacher who answers under those rules. A hotel receptionist is another example: the receptionist answers you, but works within rules set by management.

**Correction or clarification.** The instructor said the system and assistant roles are "similar" and that the assistant is "a duplicate of the system". This is not accurate. The system message is a set of instructions, and the assistant role holds what the model said. They are different things, and mixing them up leads to the wrong history. Keep the system message once at the start. Append each user message and each assistant reply in order.

**Correction or clarification.** The instructor said "every call you make is a token" and "every question is a cost". Be precise: the model is billed for input tokens (the whole history plus the new message) and output tokens (the reply). The history grows each turn, so cost grows too.

**History limit.** The Python list has no fixed size limit. The practical limit is the model's context window and the cost. Trim or summarise old turns when the history gets long.

---

#### 6. Printing the history

Printing the history list shows each stored message with its role and content. This is the fastest way to debug a chatbot that seems to forget. It also shows the exact text the model received.

---

#### 7. LangChain overview (brief)

The instructor said LangChain is a framework that gives one set of building blocks across providers. The main benefit he gave: if you move from OpenAI to Gemini, the prompt logic stays the same, and you change the import, the model object, and the key. He said that if the model name appears in one function rather than in many calls, the change is in one place.

In this class the code used the OpenAI wrapper `ChatOpenAI` with the model name and temperature. The call is `.invoke(prompt)`, and the result is shown as Markdown. The instructor said that `.invoke` stays the same across providers, unlike the provider-specific chat call.

**Correction or clarification.** The instructor said the newer call is "much better". The point that matters for learning is that LangChain adds a layer over provider calls. It does not change how prompts work. Learn the raw API first, as this course does, and then judge whether the layer is worth the extra dependency.

**Version pinning.** The instructor pinned library versions because they change often. Pin versions in your own requirements file as well, and check the release notes before you upgrade.

**Chain.** In LangChain, the `|` operator connects a prompt template to a model to form a chain. The name comes from this chaining. Full chain code is the subject of the next LangChain session.

**Final flow in class.** The flow shown was: the user sends input, LangChain loads the chat history, the prompt is built from history plus input, the model receives it, the reply comes back, and the reply is saved to history.

```mermaid
flowchart LR
    A[User input] --> B[Load chat history]
    B --> C[Build prompt: history plus input]
    C --> D[LLM]
    D --> E[Response]
    E --> F[Save response to history]
    F --> B
```

---

#### 8. Flipped interaction

Flipped interaction reverses the usual roles. The model asks questions, and the learner answers. The instructor's example was a data science project planner: the system message told the model to ask one question at a time until it had enough information to build a project plan. The learner starts with a challenge statement (detect fraudulent transactions in a bank) and then answers each question.

The concept matters for interviews, because it is a common pattern for intake forms, interviews and tutoring.

The instructor said that the same code can build a chatbot that remembers answers, and that the chat version needs more LangChain code, which was postponed.

**Practical point.** Each session ID keeps its own history, so two learners do not share one conversation. The instructor mentioned this, and it is a key design point for any multi-user bot.

---

#### 9. First Streamlit app

Streamlit is a Python library that builds a web page from Python code. The instructor's first app had:
- A title.
- A text input for name.
- A text area for a longer description.
- A button. When pressed, the code shows a message and prints the values.

The app runs with `streamlit run app.py` in the terminal. It opens a local web address in the browser.

**Installation problems in class.** Many learners had Python not on the system path, or Streamlit not installed, or a blank browser page. The instructor's steps:
1. Install Python 3, and tick "Add Python to PATH" in the installer.
2. Install Streamlit with `python -m pip install streamlit`.
3. Run `streamlit run app.py` from the folder that holds the file.
4. If the page is blank, refresh it. If the page does not open, check browser or firewall restrictions.

**Correction or clarification.** The instructor said the code runs on the base environment in VS Code and that Colab is not needed. This is right for the Streamlit file. A notebook like Colab cannot host a Streamlit server in the same way, so the file is run from a terminal.

**API key errors.** One learner got an "incorrect API key" error. The instructor said the key may contain extra spaces or come from the wrong provider. Use the `getpass` method (typed key, not pasted into code), and check that the key matches the provider.

---

#### 10. Concept summary

1. A chat call is stateless. Memory is the list you send each time.
2. System sets the rules. User is the learner's input. Assistant is the model's saved replies.
3. Prompt instructions guide behaviour, but they are not a security control.
4. Exit detection by exact words is brittle.
5. LangChain wraps provider calls in one interface. Learn the raw API first.
6. Flipped interaction is a role reversal where the model asks questions.
7. Streamlit gives a web front end for Python code.

---

#### 11. Self-test

1. Why does a plain chat call forget the user's name in the next turn?
2. What goes into the messages list each time you call the model?
3. Name the three roles and say who writes each one.
4. Why is `please exit` not treated as exit in the loop?
5. Give one reason a system message is not a security control.
6. What does the `|` operator do in LangChain?
7. What is flipped interaction?
8. What does `streamlit run app.py` do?

**Answer key**

1. The model only sees the messages in the current request, and the code did not store earlier turns.
2. The system message, then every user message and assistant reply in order, plus the new user message.
3. System (developer), user (learner), assistant (model replies saved by your code).
4. The loop compares the whole lower-cased input with a list of words, so extra words break the match.
5. A user can often override a prompt instruction, so it is only a soft guard.
6. It connects a prompt template, a model and other steps into one chain.
7. The model asks the questions and the learner answers.
8. It starts the Streamlit web server for app.py and opens it in a local address.

---

#### 12. Hands-on practice

**Exercise 1: Memory test (20 minutes).** Build the history loop. Say your name in turn one, and ask for it in turn three.
- Pass: the bot gives your name in turn three.

**Exercise 2: Print the history (10 minutes).** Print the list after three turns.
- Pass: you can label each entry as system, user or assistant.

**Exercise 3: Exit words (15 minutes).** Change the exit check so that "please exit" also stops the loop. Test five variants.
- Pass: all five variants stop the loop, and one test shows why word lists are brittle.

**Exercise 4: Flipped interaction (30 minutes).** Write a system message that makes the model interview you for a short project brief, one question at a time.
- Pass: the model asks at least five questions and you answer each one.

**Exercise 5: Streamlit app (30 minutes).** Add a slider and a second button to the first app. Show the slider value when the button is pressed.
- Pass: the page shows the slider value after the button press.

---

#### 13. Source gaps and open questions

- The LMS session date should be confirmed (this note uses 16 Oct).
- The Drive folder for this class holds the code. Locate it with the Drive connector and check that the code in these notes matches it.
- The class said Gemini image generation is harder than OpenAI image generation. This is the instructor's view from class, not a verified fact. Check the current Google documentation before you rely on it.
- The LangChain chat version was postponed. Recording 28 covers the next steps.

---

#### 14. Coverage checklist

- [x] Recording 27 transcript read in full.
- [x] Reusable chat function.
- [x] Input loop and exit words, with the brittleness point.
- [x] Prompt restriction, with the correction on security.
- [x] Memory problem and history list.
- [x] Roles, with the correction on system versus assistant.
- [x] Token cost, with the correction on billing.
- [x] LangChain overview, with the correction on its value.
- [x] Flipped interaction.
- [x] First Streamlit app and installation issues.
- [ ] LMS date to confirm.
- [ ] Drive folder to locate and check against the code.

#### 15. References

- OpenAI chat completions guide: https://platform.openai.com/docs/guides/text-generation
- Streamlit documentation: https://docs.streamlit.io/
- LangChain documentation: https://python.langchain.com/docs/introduction/

Check these pages for current method names and versions. The class used pinned versions that may now be outdated.


---


## Chapter 8: 17 Oct 2026: Streamlit Chat Front End, Session State, Message History, and a Gemini Version

#### 17 Oct 2026: Streamlit Chat Front End, Session State, Message History, and a Gemini Version

**Lesson date:** Not confirmed. Tentatively 17 Oct 2026, from the earlier LMS listing. Check the LMS date header and the Drive folder list before relying on this date, because the session dates in the Drive folder names do not match this file's name.
**LMS recording:** 28, "AI_Chatbot_Development_with_Streamlit_and_Gemini" (about 3 h 22 min, 121,078 characters of transcript)
**Status:** Transcript read to the end. The last few hundred lines of the transcript are garbled by the recording, so the final VS Code virtual environment steps are written from the instructor's words only, not from full text. Corrections are labelled.

---

#### 1. Scope

This class built a chat front end, first with OpenAI and then with Gemini. It covered:

1. Running a Streamlit file from the terminal, and why the file must have a `.py` extension and a plain name.
2. How Streamlit reruns the whole script on every interaction, and why state must be initialised.
3. `st.session_state` as a per-browser-session store for the chat history.
4. The display loop, the input box, and appending user and assistant messages.
5. The API call, which sends the whole history every time.
6. A sidebar for typing the API key at runtime, with a password field.
7. A "Clear chat" button and a spinner while the model answers.
8. Troubleshooting: Python on PATH, a blank page, and local browser restrictions.

```mermaid
flowchart TD
    A[Streamlit runs file top to bottom] --> B[Initialise session_state messages if missing]
    B --> C[Display every stored message]
    C --> D[User types in chat input]
    D --> E[Append user message to history]
    E --> F[Call model with full history]
    F --> G[Display reply and append it to history]
    G --> A
```

---

#### 2. Running a Streamlit file

The file is run from the terminal with `streamlit run <file>.py`. Streamlit starts a local web server and opens the page in a browser. The file name should contain no spaces and should end in `.py`. The instructor recommended names such as `openai_bot.py`. If `streamlit` is not recognised as a command, the fallback in class was `python -m streamlit run <file>.py`, which calls the Streamlit module through the Python that is installed.

**Correction or clarification.** The instructor said the file name "doesn't matter" in one answer, then recommended removing spaces. Spaces can work, but a path with spaces or a different Python environment caused most errors in this class. Keep the name simple.

---

#### 3. Rerun model

Streamlit runs the whole script from top to bottom on every interaction, including each button press and each message typed. The instructor's point: any variable that should survive a rerun must be stored in `st.session_state`. Everything else is recreated each time.

This is the single most important idea for the chat app. Without it, the history is recreated as an empty list on every message, and the bot forgets everything.

---

#### 4. Session state as the chat memory

`st.session_state` is a dictionary-like store that Streamlit keeps for each browser session. The chat code uses one key, `messages`, which holds a list of dictionaries. Each dictionary has a `role` and a `content`.

The initialisation pattern:
- If `messages` is not in session state, create an empty list.
- Then, on the first run, add a greeting from the assistant.

The display pattern:
- For each message in the list, show it with `st.chat_message(role)` and write the content.

The input pattern:
- `st.chat_input` returns the user's text when Enter is pressed, or nothing.
- If there is text, show it, append it as a user message, call the model, show the reply, and append the reply as an assistant message.

**Correction or clarification.** The instructor said session state is "like one big book" that "will be stored across the reruns" and described it as lasting for the whole user session. In class the history disappeared when the page was refreshed, and that is the expected behaviour for session state. It is not a database. If the server stops, the history is gone. A saved history needs a file or a database.

**Correction or clarification.** The instructor said `st.chat_message` is just "a display" and that the loop is "not a loop". The display loop is a loop over the stored list. The input is handled once per run, when text arrives.

---

#### 5. The model call and the history

The key point the instructor made, and it is the one that matters for cost and interviews: the API does not remember anything on its own. The code sends the whole list every time. Each call includes the system message, every earlier user message and every earlier assistant reply, plus the new message.

This is why a follow-up question worked. After "Explain what is SIP", the question "how much investment should I do to get a return of one lakh?" was answered in the context of SIP, because the history was sent with the new message.

```mermaid
sequenceDiagram
    participant B as Browser
    participant S as Streamlit script
    participant SS as session_state.messages
    participant M as Model API
    B->>S: User presses Enter
    S->>SS: Append user message
    S->>M: Send system prompt + full messages list
    M-->>S: Reply text
    S->>SS: Append assistant reply
    S-->>B: Rerun and show all messages
```

**Cost.** The whole history is billed as input tokens on every call, so the cost grows with each turn. The instructor said that Python lists have no fixed size limit, but the model has a context window, and very long histories fail or cost too much. Trim or summarise old turns in real systems.

**Correction or clarification.** The instructor said the model "keeps asking the same questions" and "connects the dots" because it has memory. The memory is the list the code sends, not the model. Each answer is produced from what was sent in that one request.

**Correction or clarification.** Model and date questions: in class the bot gave different dates for the same question, including 2023 and 2025 values. A model does not know today's date unless the code supplies it. Pass the current date in the system prompt if the app needs it.

---

#### 6. The system prompt for a persona

The class used a banking assistant named "Eva" with a system prompt that set the role, the name, and the topic limits. When asked its name, the bot answered with the name in the prompt. When asked an off-topic question (for example, a film star), it declined.

The lesson: the system prompt controls persona, tone and scope. As in the 16 Oct notes, it is a soft instruction, not a security boundary.

---

#### 7. Sidebar and runtime API key

The class added a sidebar with a text input for the Gemini API key, using a password field so the key is hidden on screen. The key is stored in session state for the session and passed to the client. The page then shows whether the key is set.

The instructor's note: the sidebar validation in class only checked that something was typed. A typed wrong key passed the check and failed later, with an error when the model was called. A real check would call a cheap endpoint before saving the key.

**Correction or clarification.** The instructor said Gemini keys have no typical prefix, while OpenAI keys start with `sk`. Gemini AI Studio keys commonly start with `Google-key prefix`. Check the key format in your own account, and never commit a key to a repository. The repository rule for this course is to grep for `Google-key prefix` before each commit.

---

#### 8. Clear chat, spinner and rerun

- A "Clear chat" button resets `messages` to a fresh greeting and shows a success message. The rerun happens because a button press is an interaction.
- A spinner (`st.spinner`) shows a waiting indicator while the model call runs.
- A "Send balloons" button is a built-in Streamlit effect for a visual check.

**Correction or clarification.** The instructor described the spinner as showing the model's "thinking", like ChatGPT. The spinner only shows that the Python code is waiting for the call to return. It does not show the model's reasoning. Do not describe it as reasoning in an interview.

---

#### 9. Model names and the Gemini switch

The Gemini call in class was made with the current `google-genai` client (`genai.Client(api_key=...)`, then `client.models.generate_content(model=..., contents=...)`). The instructor said an older call form still worked for some learners, but it was deprecated, and that model names change, so learners should try the names from the model list until one works.

The free Gemini tier limits how many calls are allowed in a period. The instructor said a "resource exhausted" error means the model's usage is used up for now, not that the code is wrong. Switch to another model in the list, or wait.

**Correction or clarification.** The instructor said that the old package has been deprecated and replaced. Check the current package names in the Google documentation before you install.

---

#### 10. Troubleshooting from class

Most of the class time went to getting Streamlit to open. The causes seen in class, in the order that solved them:

1. **Python not on PATH.** The Python installer has a checkbox "Add Python to PATH". Tick it and reinstall if needed. Without it, `python` or `streamlit` is not found.
2. **Wrong environment.** Packages were installed into one Python (for example, Anaconda) and the file ran with another. Install packages and run the file with the same interpreter. In VS Code, select that interpreter and restart the editor.
3. **File path errors.** A path with backslashes, wrong quotes, or a wrong file name stopped the key from loading. Use a simple path, a `.txt` file name with no spaces, and read the file with `open` and `.strip()` to remove trailing spaces. A raw string prefix (`r"..."`) avoids backslash escapes.
4. **Blank browser page.** Causes seen: a browser policy, a security or privacy setting, a local network permission, or an interrupted run. Steps that were tried: refresh, restart VS Code, close the terminal process with Ctrl+C before rerunning, open in another browser or an incognito window, and check that the local network address opens.
5. **Connection error.** Streamlit uses a WebSocket between the browser and Python. If the browser blocks it, the page loads blank or shows a connection error.

**Correction or clarification.** The instructor said the issue was "always a firewall" or "a blockage". Most of the cases above were path, environment or PATH issues. Check the simple causes first, then browser settings.

---

#### 11. Concept summary

1. Streamlit reruns the whole script on each interaction.
2. `st.session_state` keeps the chat history for one browser session.
3. The whole history is sent with each model call. The API does not store it for you.
4. Each call costs more as history grows.
5. A system prompt sets persona and scope.
6. A sidebar password field takes a key at runtime, but needs real validation.
7. Spinners show waiting, not model reasoning.
8. Most setup failures come from PATH, the wrong interpreter, or file paths.

---

#### 12. Self-test

1. What does Streamlit do each time the user presses Enter?
2. Why must the message list live in `st.session_state`?
3. What does the code send to the model on each call?
4. Why does a follow-up question work?
5. What does `type="password"` do in the sidebar input?
6. What does a "resource exhausted" error mean?
7. What does the spinner show?
8. Name two causes of a blank Streamlit page.

**Answer key**

1. It reruns the whole script from the top.
2. A plain variable is recreated on every rerun, so the history would be lost.
3. The system prompt, every earlier user message and reply, and the new user message.
4. The earlier turns are sent again, so the model can use them.
5. It hides the typed characters on screen.
6. The free usage limit for that model has been reached. Try another model or wait.
7. That the code is waiting for the call to return, not the model's reasoning.
8. Python not on PATH, a wrong interpreter, a browser policy or security setting, or a blocked WebSocket.

---

#### 13. Hands-on practice

**Exercise 1: First Streamlit page (15 minutes).** Create a file with a title and a text input. Run it with `streamlit run`.
- Pass: the page shows your title and the input value after Enter.

**Exercise 2: Session state counter (20 minutes).** Store a counter in `st.session_state` and increase it with a button.
- Pass: the count goes up on each press, and resets on a page refresh.

**Exercise 3: Chat with history (30 minutes).** Build the chat loop with session state, a system prompt and a display loop.
- Pass: a follow-up question is answered in context.

**Exercise 4: Token growth (20 minutes).** Print the number of messages in the history after each turn, then estimate the input size growth.
- Pass: you can state how the input grows with each turn.

**Exercise 5: Sidebar key check (25 minutes).** Add a check that calls a cheap model endpoint before the key is accepted.
- Pass: a wrong key shows an error before the chat starts.

---

#### 14. Source gaps and open questions

- The LMS date should be confirmed (this note uses 17 Oct).
- The last part of the transcript, the virtual environment steps, is garbled in the recording. Check the Drive file and the instructor's chat posts for the exact commands.
- The Drive file holding the full code should be checked against this note.
- The LangChain chat version was postponed again. Recording 29 covers the next steps.

---

#### 15. Coverage checklist

- [x] Recording 28 transcript read to the end (the final lines are garbled).
- [x] Streamlit run command and file naming.
- [x] Rerun model and session state.
- [x] Display, input and append loop.
- [x] Full history sent on each call, with cost.
- [x] System prompt persona.
- [x] Sidebar password input, with the validation gap.
- [x] Clear chat, spinner and balloons.
- [x] Gemini client and model switching.
- [x] Troubleshooting causes.
- [ ] Virtual environment steps (garbled, check Drive).
- [ ] LMS date to confirm.

#### 16. References

- Streamlit documentation: https://docs.streamlit.io/ (session state, chat elements, sidebar)
- Google AI for Developers, Gemini API: https://ai.google.dev/gemini-api/docs
- OpenAI API reference: https://platform.openai.com/docs/api-reference

Check these pages for current method names and model lists before you cite a specific call.


---


## Chapter 9: 24 Oct 2026: Gemini Sentiment App, LangChain Architecture, Models, Prompts and Prompt Templates

#### 24 Oct 2026: Gemini Sentiment App, LangChain Architecture, Models, Prompts and Prompt Templates

**Lesson date:** Saturday 24 Oct 2026 (the instructor said "On 24th October, today's date I have created" in the transcript, and the Drive folder is "24th Oct langchain day1")
**LMS recording:** 29, "Sentiment_Analysis_with_Gemini_and_LangChain_Integration" (about 3 h 10 min, 106,111 characters of transcript)
**Status:** Transcript read to the end. Concept notes are in prose, with diagrams. Corrections are labelled.

---

#### 1. Scope

1. A Gemini sentiment-analysis Streamlit app, with a text area, an Analyze button and a coloured result.
2. Fixing the code for a deprecated Google package and an old model name.
3. The OpenAI and Gemini request paths compared side by side.
4. The LangChain architecture: models, input logic, output logic (parser), chain, and memory.
5. Model agnosticism as the reason LangChain exists.
6. Basic (completion) models compared with chat models.
7. Prompts, prompt templates and chat prompt templates.
8. The distinction between a user request and the final prompt.

```mermaid
flowchart LR
    U[User request] --> IN[Input logic: prompt or template]
    IN --> M[Model: chat LLM]
    M --> OUT[Output parser]
    OUT --> R[Response to app]
    MEM[Memory] -. optional .-> IN
```

---

#### 2. The sentiment app

The app takes a review in a text area. When the Analyze button is pressed, the code:
1. Checks that the review is not empty. An empty review shows a "please enter the review" message.
2. Builds a prompt that says to analyse the sentiment and return exactly one word: positive, negative or neutral, with no explanation.
3. Calls the model with the Gemini client.
4. Normalises the reply with `.strip().lower()` to remove spaces and make it lower case.
5. Shows the label in a coloured box: green for positive, red for negative, blue for neutral.

Examples tried in class: "the movie was excellent" gave positive, "the movie is worst" gave negative, "I went to the movie" gave neutral, and "very nice but boring" gave negative.

**Design note.** The app depends on the model returning exactly one word. A model may add a full stop, a capital letter, or an explanation. The normalisation helps with case and spaces only. A stronger version checks that the reply is in the allowed set and retries or shows an error otherwise.

**Correction or clarification.** The instructor described the colour boxes as "success", "error" and "info" messages, and said success means green and error means red. The colours are chosen by the labels in the code, not by the model's judgement. A wrong label still gets a green box if the code maps it that way.

---

#### 3. Deprecated package and model fixes

Two things broke during the class:
1. The old package `google.generativeai` was deprecated. The fix was to import `from google import genai`, create a client with `genai.Client(api_key=...)`, and call `client.models.generate_content(model=..., contents=...)`. The reply text is `response.text`. The old `genai.configure` line was removed.
2. The model name used in the file was no longer available to the learner's key. The fix was to change the name to one in the model list.

**Correction or clarification.** The instructor said that 2.5 was "available only for old users". The honest statement: availability depends on the account and the date. Check the model list in your own account, and do not assume a name works for everyone.

**Correction or clarification.** Several learners had an indentation error. Python uses indentation to show blocks. An extra space or a tab in a copied line causes an error. Copy the file as a whole, and check that the response lines are inside the `if button` block.

**Lesson for change management.** The instructor's point: SDK names and model names change every few months. Learn the pattern (client, call, response text), and when a call breaks, check the current docs or ask an assistant for the equivalent call.

---

#### 4. OpenAI and Gemini side by side

Both paths follow the same shape:

```mermaid
sequenceDiagram
    participant U as User
    participant S as Streamlit app
    participant P as Provider SDK
    participant M as Model
    U->>S: Request (text)
    S->>P: Client call with model name, prompt, key
    P->>M: Generate
    M-->>P: Output object
    P-->>S: Text extracted from the object
    S-->>U: Shown on the page
```

The differences are in the imports, the client, the call name (`chat.completions.create` for OpenAI, `models.generate_content` for Gemini), and the field that holds the text (`choices[0].message.content` for OpenAI, `text` for Gemini).

---

#### 5. LangChain architecture

LangChain is a framework that puts a common layer over provider SDKs. The instructor described five parts:

1. **Models.** The chat model object for a provider and model name (for example, a chat OpenAI object or a chat Google object).
2. **Input logic.** The prompt or prompt template that is built from the request.
3. **Output parser.** How the reply is formatted, such as plain text, JSON or another structure.
4. **Chain.** The connection between the parts, written with the pipe operator `|`.
5. **Memory.** Optional conversation storage that is added to the input when needed.

The class code showed the same flow with two lines changed for each provider: the chat model import and the model object. The call `.invoke(...)` and the reading of `.content` stayed the same.

```mermaid
flowchart TD
    A[Models: chat LLM object] --> C["Chain: prompt, model, parser"]
    B[Input logic: prompt or template] --> C
    C --> D[Output parser]
    E[Memory] -. added when needed .-> B
    D --> F[Response]
```

**Correction or clarification.** The instructor said "logic one" is the input and "logic two" is the output, and that about 80% of the code stays the same when the provider changes. This depends on the code. The model object and the key do change, and the prompt must suit the model. Read the 80% figure as a rough illustration.

**Correction or clarification.** The instructor said that LangChain is "for the future" and that most organisations prefer it. This is an opinion from class. Learn the raw SDK first, as this course does, and decide on LangChain by the project's needs.

---

#### 6. Model agnostic

The instructor's definition: LangChain is model agnostic because one structure works with many providers, so you fill in the model and keys rather than rewriting the logic. The interview answer: it works with different LLM providers with minimal change to the rest of the code.

**Analogy in class.** A credit card app unifies many bills, and LangChain unifies many LLM calls. The analogy is useful for the idea of one interface, but it is not exact. The bills still go to their own providers.

---

#### 7. Basic models and chat models

The instructor distinguished two kinds of model:
- **Basic (completion) models.** These take one text input and return one text output. They have no notion of a conversation turn. The instructor said these are good for tasks like summarisation, and that they were largely retired by about 2024.
- **Chat models.** These take a list of messages with roles (system, user, assistant). All current models used in the course are chat models.

**Correction or clarification (important).** The instructor said chat models "have memory" and "can understand the connection between the questions". The model does not remember anything between calls. The application sends the earlier messages in the list each time. This is the same point as the 16 and 17 Oct notes. The chat format is what makes this possible, but the memory is the list, not the model.

**Correction or clarification.** The instructor said basic models "got deprecated around 2024". Check the provider's documentation for the exact retirement dates before you state them in an interview.

---

#### 8. Prompt, prompt template and chat prompt template

Three kinds of input logic:

| Name | What it is | When to use |
|---|---|---|
| Prompt | A single fixed instruction string | A one-off request |
| Prompt template | A string with placeholders filled at runtime | Reusable tasks, such as "explain {topic}" |
| Chat prompt template | A template built from a list of role-based messages | Chat applications and conversations |

The instructor's analogy: a prompt template is an application form or an appointment letter where a few fields change for each person. The message stays the same, and only the name, the date or the topic is filled in.

Key points from class:
- A template increases reuse. You write the structure once, then fill it for each request.
- A basic prompt is fixed and cannot be reused without rewriting it.
- A chat prompt template holds a conversation as a list of messages, which suits a chatbot.

**Correction or clarification.** The instructor said that a prompt template goes with a basic model and a chat prompt template goes with a chat model. In practice, LangChain can send any prompt to any chat model. The point of a chat prompt template is the message structure, not a restriction on which model it can use.

---

#### 9. Request versus prompt

In the class's vocabulary, the **request** is what the user types. The **prompt** is everything sent to the model: the system instructions that the developer writes, plus the user's request. Consumer chat products add their own system instructions behind the scenes, so the user's text is only part of the final prompt.

This vocabulary matters for interviews. When you say "prompt", say whether you mean the user's text or the full prompt that goes to the model.

---

#### 10. Output parser

The output parser formats the reply. The instructor's examples: plain text, JSON, XML or HTML. A JSON parser returns a structured object instead of a plain string. The instructor said the parser is a plug-in, so you import it and use it.

The design point: if the app needs a structure (for example, a label and a score), ask the model for that structure in the prompt and parse it. Validate the parsed result. Do not trust the reply format without checking it.

---

#### 11. Concept summary

1. A sentiment app is a prompt that returns one label, with a normalised check.
2. SDK and model names change. The call pattern stays.
3. LangChain adds models, input logic, output parsing, chains and memory in one structure.
4. The chain uses the pipe operator.
5. Models are chat models. The memory is the message list the application sends.
6. A prompt template is a reusable structure with placeholders. A chat prompt template is the same idea for messages.
7. The request is the user's text. The prompt is the full input to the model.

---

#### 12. Self-test

1. What does the sentiment app do with an empty review?
2. Why is `.strip().lower()` used on the reply?
3. What replaced `genai.configure` in the current Gemini call pattern?
4. Name the five parts of the LangChain structure.
5. What does the pipe symbol do in a chain?
6. Why do chat models not remember earlier turns on their own?
7. What is the difference between a prompt and a prompt template?
8. What is the difference between a request and a prompt?

**Answer key**

1. It shows a "please enter the review" message and does not call the model.
2. It removes stray spaces and makes the label lower case, so the comparison is simple.
3. A client created with `genai.Client(api_key=...)` and a call to `client.models.generate_content`.
4. Models, input logic, output parser, chain, memory.
5. It connects the parts in order, so the output of one becomes the input of the next.
6. The application sends the earlier messages in each request. The model keeps nothing between calls.
7. A prompt is one fixed string. A template has placeholders filled at runtime.
8. The request is what the user types. The prompt is everything sent to the model, including the developer's instructions.

---

#### 13. Hands-on practice

**Exercise 1: Sentiment app (20 minutes).** Build the app with a text area and an Analyze button. Test five reviews.
- Pass: every review returns one label, and the empty input shows a message.

**Exercise 2: Validation (25 minutes).** Add a check that the label is one of the three allowed values. If not, show an error.
- Pass: a deliberately odd reply (for example, "mixed.") shows the error.

**Exercise 3: Prompt template (20 minutes).** Turn the sentiment prompt into a template with a placeholder for the review.
- Pass: the same template works for five different reviews without editing the string.

**Exercise 4: Same task, two providers (30 minutes).** Run the sentiment task with the OpenAI client and with the Gemini client. Compare the labels for ten reviews.
- Pass: you can list the lines that changed between the two versions.

**Exercise 5: Chain (30 minutes).** Use a chat model and a template with the pipe operator, then parse the output as text.
- Pass: the chain returns the same label as the direct call.

---

#### 14. Source gaps and open questions

- The instructor said the next session would show prompt templates and chain code in detail. Check the next recording (30) and its Drive folder.
- The instructor promised the Excel notes and the picture of the two architectures in Drive. The picture is referenced in the transcript, but its file is not part of these notes.
- The sentiment file used in class is in Drive. Check the final version against this note.
- The claim that Gemini is cheaper than OpenAI is the instructor's industry impression, not a verified figure. Check current pricing for both before you use it.

---

#### 15. Coverage checklist

- [x] Recording 29 transcript read to the end.
- [x] Sentiment app, with the empty-input rule and the colour mapping.
- [x] Deprecated package and model-name fixes, with the change-management lesson.
- [x] Indentation errors.
- [x] OpenAI and Gemini request paths.
- [x] LangChain architecture: models, input logic, output parser, chain, memory.
- [x] Model agnostic.
- [x] Basic and chat models, with the memory correction.
- [x] Prompt, prompt template and chat prompt template.
- [x] Request versus prompt.
- [x] Output parser.
- [ ] Excel notes and architecture picture not yet reviewed.
- [ ] Drive folder not yet located.

#### 16. References

- Google Gen AI SDK for Python: https://googleapis.github.io/python-genai/
- Gemini API documentation: https://ai.google.dev/gemini-api/docs
- LangChain documentation, prompt templates and chains: https://python.langchain.com/docs/introduction/
- Streamlit documentation: https://docs.streamlit.io/

Check these pages for current names and versions before you cite a specific method or model.


---


## Chapter 10: 25 Oct 2026: LangChain Models, invoke, Prompt Templates, Chat Prompt Templates, and LCEL Intro

#### 25 Oct 2026: LangChain Models, invoke, Prompt Templates, Chat Prompt Templates, and LCEL Intro

**Lesson date:** Sunday 25 Oct 2026 (inferred: the instructor says "yesterday we have seen the LangChain architecture", which was the 24 Oct class in recording 29. Confirm against the LMS header.)
**LMS recording:** 30, "LangChain" (about 3 h 2 min, 122,876 characters of transcript; the transcript title on the LMS is only "LangChain")
**Status:** Transcript read to the end. Concept notes in prose with diagrams. Corrections are labelled. Several learners had API connection and key errors at the start of the class; the instructor advised hard-coding the key for classroom testing, which the correction in section 9 covers.

---

#### 1. Scope

1. Models: the legacy completion classes and the chat classes, and why the chat classes are the ones to use.
2. `invoke` as the one call method across providers.
3. Static prompt, prompt template, and chat prompt template.
4. The four output methods on templates: `.format`, `.format_prompt`, `.format_messages` (also `.to_messages`), and `.invoke`.
5. Building a chat prompt from role messages (system, human, AI), both together and separately.
6. LCEL (LangChain Expression Language) as the pipe-based way to connect components.
7. A short wrap-up of the four building blocks: models, prompts, output parser, chain.

```mermaid
flowchart TD
    A[Models: chat classes] --> B[invoke sends prompt to model]
    C[Prompt: static string] --> B
    D[Prompt template: placeholders] --> E[format / format_prompt / format_messages]
    F[Chat prompt template: role messages] --> E
    E --> B
    B --> G[Response object: content or text]
    G --> H[Output parser and chain in the next class]
```

---

#### 2. Models: legacy and chat classes

LangChain has two families for each provider.
- **Legacy completion classes** (for example, `OpenAI` in `langchain_openai.llms`, and `Google Generative AI` for the older text models). These return plain text.
- **Chat classes** (for example, `ChatOpenAI` in `langchain_openai`, and `ChatGoogleGenerativeAI`). These take and return chat messages, and they return a message object with metadata.

The instructor's point: nearly all current models are chat models, so 90% of the time the chat classes are used. The legacy classes are shown only for comparison. In class the same modern model was used for both, so the outputs looked similar, with the metadata as the visible difference.

**Correction or clarification.** The instructor said the legacy class is "no longer beneficial" and that "LangChain doesn't support response.content". The second part is wrong. LangChain chat messages do have a `.content` attribute, and the code in class used it. Use `.content` for chat responses, and check the response shape for the model you are calling.

---

#### 3. invoke

`invoke` is the one call method LangChain exposes for a model object. You create the model, then call `model.invoke(prompt)`. The same call works for any provider, which is the reason for the unified interface.

Only the import, the key and the model name change between providers. The call and the way you read the reply stay the same.

```mermaid
sequenceDiagram
    participant C as Your code
    participant L as LangChain model object
    participant P as Provider
    C->>L: invoke(prompt)
    L->>P: Provider-specific request
    P-->>L: Provider-specific response
    L-->>C: Message object (content, metadata)
```

**Metadata.** The chat response also carries metadata, including token usage (prompt tokens, completion tokens and total tokens). The instructor called this "junk" and said to ignore it. Token usage is useful for cost tracking, so keep it when you need to estimate spend.

**Correction or clarification.** The instructor's 80% or 90% reuse figures are rough. The model object and the key change between providers, and some response shapes differ, so the parsing step may change too.

---

#### 4. Static prompt, prompt template and chat prompt template

| Type | What it is | When to use |
|---|---|---|
| Static prompt | A fixed string | A one-off request with no variables |
| Prompt template | A string with named placeholders, filled at runtime | Reusable tasks, such as "Explain {topic} in simple terms" |
| Chat prompt template | A list of role messages (system, human, AI), some with placeholders | Multi-turn chat and chatbots |

The instructor's analogy: a template is an application form, and the placeholders are the blank fields. Each person fills the same form at runtime.

**Developer point of view.** The instructor repeated this several times. In this course the template is written by the developer. The end user never sees the placeholder names. The user's text is then placed into the template by the code.

---

#### 5. Prompt template and its output methods

Example in class: a template with two placeholders, `adjective` and `content`, built with `PromptTemplate.from_template(...)`. The `input_variables` attribute lists the placeholder names.

Four methods turn the template into something usable. Each replaces the placeholders the same way, but returns a different type.

| Method | Returns | Use it when |
|---|---|---|
| `.format(...)` | Python string | You only need plain text |
| `.format_prompt(...)` | Prompt value object | You will pass it on to a model later |
| `.format_messages(...)` / `.to_messages()` | List of message objects | You are building a chat conversation |
| `.invoke(...)` | Prompt value object (in the class example) | Same role as `format_prompt`, in the newer style |

The instructor's interview note: all four fill in the placeholders. The difference is the return type. `.format` returns a string, `.format_prompt` returns a prompt value object, and the message methods return a list.

**Correction or clarification.** The instructor said `format_messages` and `to_messages` "are exactly the same". They are close. Check the current LangChain documentation for the exact behaviour before you state it in an interview.

---

#### 6. Chat prompt template

A chat prompt template holds a list of messages with roles. In class the template had:
- A system message: "You are a helpful AI bot. Your name is {name}."
- A human message: "Hello, how are you doing?"
- An AI message: "I'm doing well, thanks."
- A human message with a placeholder: "{user_input}".

Two ways to build it:
1. One call: `ChatPromptTemplate.from_messages([...])`.
2. Separate parts: create a `SystemMessagePromptTemplate`, a `HumanMessagePromptTemplate` and an `AIMessagePromptTemplate` separately, then combine them into one `ChatPromptTemplate`.

The second way lets you reuse one role message in another template.

```mermaid
flowchart LR
    S[System message template] --> CT[ChatPromptTemplate.from_messages]
    H[Human message template] --> CT
    A[AI message template] --> CT
    CT -->|format_messages| L[List of role messages]
    L -->|invoke| M[Model]
```

**Note on the AI message.** The instructor said the AI message in a template is "hard-coded for now". In a live app, the AI message comes from the model's reply, not from the template. The template shows the shape of the conversation only.

---

#### 7. Placeholders and dynamic values

The instructor showed a constant and a variable side by side. A constant (`n1 = 5`) never changes. A variable (`n1 = user input`) is filled at runtime. A placeholder in a template is a variable. The same template can be filled many times with different values.

Templates are also a way to avoid rewriting the same long prompt. In a real project, the template is written once and filled by the code.

---

#### 8. LCEL: LangChain Expression Language

LCEL is the pipe syntax (`|`) that connects components into a chain. The instructor said LCEL "is the pipeline creator". A chain reads left to right: a prompt, then a model, then an output parser.

This class stopped before a full chain. The next class adds the output parser and the chain.

---

#### 9. Key and environment handling

Several learners had key errors, a "protocol" error, or a blocked connection. The instructor's advice included hard-coding the key for classroom testing and skipping key-path questions.

**Correction or clarification (important).** Do not hard-code API keys in a file you keep, share or commit. Use one of the safe methods from the 4 Oct notes: a hidden input prompt (`getpass`) that sets an environment variable, or a key file outside the repository. The course rule is to grep for the key prefix before each commit, and to never paste a key into code. The instructor's classroom shortcut is not a safe default.

**Correction or clarification.** The instructor said that a connection or protocol error is often an API key problem. It can also be a network or security block. Read the full error text and check the key, the environment, and the network in that order.

---

#### 10. Concept summary

1. Use the chat model classes. Legacy classes are for comparison.
2. `invoke` is the common call method. Read `.content` from the response (or `.text` in some model shapes).
3. A static prompt is a fixed string. A prompt template has placeholders. A chat prompt template is a list of role messages.
4. `.format` gives a string. `.format_prompt` gives a prompt value. `.format_messages` gives a list of messages.
5. Chat templates use system, human and AI roles.
6. LCEL connects parts with the pipe operator.

---

#### 11. Self-test

1. What is the difference between a legacy completion class and a chat class?
2. Why does the same `invoke` call work across providers?
3. What is the difference between a static prompt and a prompt template?
4. What does `.format` return?
5. What does `.format_messages` return?
6. Name the three roles used in a chat prompt template.
7. What does the pipe operator do in LCEL?
8. Why should a key not be hard-coded in a file you share?

**Answer key**

1. Legacy classes return plain text. Chat classes take and return chat messages.
2. The LangChain model object wraps each provider's call, and `invoke` is the same method on each wrapper.
3. A static prompt has no variables. A prompt template has named placeholders filled at runtime.
4. A Python string.
5. A list of message objects.
6. System, human and AI.
7. It connects components into a chain, where the output of one feeds the next.
8. A shared file leaks the key to anyone who reads it, and a committed key is copied into the history.

---

#### 12. Hands-on practice

**Exercise 1: Static and template (15 minutes).** Write one static prompt and one prompt template with a `topic` placeholder. Fill the template with three topics.
- Pass: three different prompts print, and the static prompt is unchanged.

**Exercise 2: Four methods (20 minutes).** Call `.format`, `.format_prompt` and `.format_messages` on the same template. Print the type of each result.
- Pass: you can name the type of each result without looking it up.

**Exercise 3: Chat template (25 minutes).** Build a chat prompt with a system message containing a name placeholder, a human message and an AI message. Fill the name and a user question.
- Pass: the printed list has four messages in the right roles.

**Exercise 4: Separate templates (20 minutes).** Rebuild Exercise 3 with separate system, human and AI message templates, then combine them.
- Pass: the output matches Exercise 3.

**Exercise 5: Model call (25 minutes).** Send the Exercise 3 messages to a chat model with `invoke`. Print `.content`.
- Pass: a reply prints, and you did not hard-code the key in the file.

---

#### 13. Source gaps and open questions

- The LMS date (25 Oct, inferred) needs confirming against the header.
- The instructor promised a Drive file for the LangChain code and an updated architecture picture. Check Drive, and confirm the code matches section 5 and section 6.
- The instructor promised a mini documentation file. Not yet seen.
- The instructor said Gemini 2.5 was not available to new users. Check the current model list in your own account.
- The next class (recording 31, 30 Oct per the LMS) covers output parsers and the chain.

---

#### 14. Coverage checklist

- [x] Recording 30 transcript read to the end.
- [x] Legacy and chat models, with the `.content` correction.
- [x] `invoke` and metadata, with the usage-metadata note.
- [x] Static prompt, prompt template, chat prompt template.
- [x] `.format`, `.format_prompt`, `.format_messages`, `.invoke`.
- [x] Chat prompt template, combined and separate.
- [x] Placeholders and dynamic values.
- [x] LCEL intro.
- [x] Key handling correction.
- [ ] LMS date to confirm.
- [ ] Drive file and architecture picture to check.

#### 15. References

- LangChain documentation, prompts: https://python.langchain.com/docs/concepts/prompt_templates/
- LangChain documentation, chat models: https://python.langchain.com/docs/concepts/chat_models/
- LangChain Expression Language: https://python.langchain.com/docs/concepts/lcel/

Check these pages for current class names and method behaviour before you cite them.


---


## Chapter 11: 30 Oct 2026: LangChain Chains, Output Parsers, Pydantic, and Document Loaders

#### 30 Oct 2026: LangChain Chains, Output Parsers, Pydantic, and Document Loaders

**Lesson date:** Friday 30 Oct 2026 (LMS listing; the transcript does not state the date)
**LMS recording:** 31, "LangChain_LCEL_Parsers_Pydantic_and_Document_Loaders" (transcript 128,248 characters, read to the end)
**Follows:** notes/2026-10-25-langchain-models-prompts-templates-and-lcel-intro.md (recording 30)
**Covers:** the first end-to-end chain (prompt, model, parser), output parsers (CSV, datetime, JSON, Pydantic), the "what breaks in a real system" discussion, and document loaders (text, PDF, CSV, web, directory).

---

#### 1. Scope

1. Build one complete chain with LCEL: prompt, chat model, output parser.
2. Use `get_format_instructions()` to tell the model how to format its reply.
3. Output parsers: CSV list, datetime, JSON, and Pydantic (two patterns).
4. Why a chain needs document loaders before RAG can start.
5. Document loaders: `TextLoader`, `PyPDFLoader`, `CSVLoader`, `WebBaseLoader`, `DirectoryLoader`.
6. Each loader turns a source into LangChain `Document` objects. Each object has `page_content` and `metadata`.

```mermaid
flowchart LR
    U[User request] --> P[Prompt template]
    P --> M[Chat model]
    M --> O[Output parser]
    O --> R[Structured result]
    subgraph Parsing rule
    F[get_format_instructions] -. tells model how to reply .-> M
    end
```

---

#### 2. The first complete chain

A chain in LangChain is a left-to-right pipeline. The class built this one:

```text
chain = prompt | chat_model | output_parser
result = chain.invoke({"dish": "pizza", "format_instructions": parser.get_format_instructions()})
```

The three parts have three jobs:
- **Prompt template**: the input logic. It holds placeholders, such as `{dish}` and `{format_instructions}`.
- **Chat model**: the call to the LLM.
- **Output parser**: the output logic. It turns the raw reply into the structure you asked for.

The order is fixed. The instructor said that a chain cannot be "jumbled": the request goes into the prompt, then the model, then the parser. Swapping the parser and the model does not make sense, because the parser needs the model's text as input.

**Correction or clarification.** The instructor said the chain is "combining things" and that the framework is "a way of coding". That is accurate as a summary. The more useful description is that LangChain objects share one interface (`invoke`), so the pipe operator can connect them.

---

#### 3. Format instructions

`get_format_instructions()` is a method on each parser. It returns text that is added to the prompt. The text tells the model the expected shape, for example "return a comma-separated list".

Without the instructions, the model may still return the right items, but with extra prose around them. With the instructions, the reply is cleaner and easier for the parser to read. The instructor said this is optional, not a rule.

```mermaid
sequenceDiagram
    participant C as Code
    participant P as Parser
    participant T as Prompt template
    participant M as Chat model
    C->>P: get_format_instructions()
    P-->>C: "Return a comma-separated list..."
    C->>T: invoke(dish, format_instructions)
    T->>M: Role messages with instructions
    M-->>P: Raw text reply
    P-->>C: Parsed Python list
```

---

#### 4. Why parsers exist

A model returns text. Your application needs data it can use: a list, a JSON object, a date, or an object with fixed fields. An output parser closes that gap.

The instructor's framing: parsers are "output logic". They turn the model's reply into a shape that the next part of the code (a database write, a screen, or a downstream model) can use directly.

**Correction or clarification (version risk).** The instructor said parsers "may become redundant" because newer models support structured output natively. This is a fair warning. Check the current LangChain docs and the provider docs before you rely on a parser in an interview answer. Structured output from the model API can replace some parsers, but the choice depends on the model and the library version.

---

#### 5. CSV output parser

`CommaSeparatedListOutputParser` splits a reply into a list. The separator is a comma, but the comma is only a rule for splitting. The raw input must already contain separators.

Example from class: a string of course names separated by commas becomes a Python list. A plain sentence with no separators stays as one string.

**Interview point:** a CSV parser does not understand the content. It only splits on the separator you give it.

---

#### 6. Datetime output parser

`DatetimeOutputParser` asks the model for a date in a set pattern and converts the answer into a `datetime` object. Its format instructions show the required pattern (for example, a year-month-day pattern with a time). The class example asked for the date of Indian Independence Day and a meeting date.

**Correction or clarification.** The instructor said the datetime parser lives in a different place from the CSV parser (it was imported from a different package). Import paths change with the LangChain version. Always copy the import from the current docs, not from class notes.

---

#### 7. JSON output parser

`JsonOutputParser` asks the model for JSON and converts the reply into a Python dictionary. It works the same way as the CSV parser: call `get_format_instructions()`, put the instructions in the prompt, then parse the reply.

Without a schema, the model decides the keys. The instructor's class used one dish name, so the result was a single item. To handle many items, you need a list field in the schema.

---

#### 8. Pydantic

**What Pydantic is.** Pydantic is a Python library for defining data models with typed fields and validation. A `BaseModel` class defines the structure. A `Field` adds a description. The instructor described `Field` as metadata about the data.

Pydantic gives you two things:
1. A defined structure (what fields exist and their types).
2. Validation (the value must match the type).

**Pattern 1: JSON parser with a Pydantic schema.** Define a class (in the class example, `QueryResponse` with one string field and a description). Pass the class to `JsonOutputParser(pydantic_object=...)`. The format instructions then describe the schema. The reply is parsed as JSON.

**Pattern 2: Pydantic output parser.** Use `PydanticOutputParser(pydantic_object=Song)`. The parser converts the model's reply into a `Song` object and checks it against the structure. The class example asked for a song name and a genre.

```mermaid
flowchart TD
    A[Define BaseModel class, for example Song] --> B[PydanticOutputParser]
    B --> C[get_format_instructions: schema text]
    C --> D[Prompt template]
    D --> E[Chat model]
    E --> F[Raw reply]
    F --> G[Parser converts and validates]
    G --> H[Song object]
```

**Correction or clarification (import).** The instructor said the base model import is "currently what we are using" and that the older and newer imports are "the same". Pydantic v2 (current) uses `from pydantic import BaseModel, Field`. Older LangChain examples may show `pydantic_v1`. Use the import your installed version needs.

**Correction or clarification (the Pydantic parser is not a separate model).** The instructor said Pydantic is "a way to create customized output". It is a schema plus a parser. It does not change what the model knows.

**Correction or clarification (multiple items).** In class, one JSON object could contain a single item, so a multi-item answer came back as one string. The fix the instructor gave: define a list field (for example, `ingredients: list[str]`) rather than one field per ingredient. Defining one field per item (`item_1`, `item_2`, ...) does not scale.

---

#### 9. What can break in a real system

The instructor asked the class what could fail with an ideal chain. Points raised:
- **Input types.** So far every input was a string. Real systems receive PDFs, spreadsheets, folders, and web pages. A prompt template only holds text, so the content must be loaded and converted first.
- **Irrelevant answers.** The instructor said prompt design can reduce these.
- **Hallucinations.** The instructor said prompt design can reduce these too, but not remove them. A model can still make up facts. This is why RAG (answering from your own documents) matters later in the course.
- **Memory.** Memory is a list of past messages passed back in with each call. The instructor said it is not a difficult topic and that it would be covered again inside an end-to-end app.

**Correction or clarification.** The instructor said prompts can "solve" hallucinations. Prompts can reduce them, and grounding (for example, RAG) reduces them more reliably. Do not state that a prompt eliminates hallucination.

---

#### 10. Document loaders

A document loader reads a source and converts it into a list of LangChain `Document` objects. A source can be a text file, a PDF, a CSV, a web page, or a folder.

Each `Document` has two fields:
- `page_content`: the text.
- `metadata`: data about the text, such as the source file name, page number, or creation date.

The instructor's reason: the rest of the RAG pipeline (splitting, embedding, storage, and retrieval) expects `Document` objects. Reading a PDF with `pypdf` in plain Python gives text, but the text is not in the format the pipeline expects.

```mermaid
flowchart LR
    S1[Text file] --> L[Document loader]
    S2[PDF] --> L
    S3[CSV] --> L
    S4[Web page] --> L
    S5[Folder] --> L
    L --> D[List of Document objects: page_content + metadata]
    D --> NEXT[Text splitter, next class]
```

---

#### 11. Loader by loader

| Loader | Source | Documents created | Notes |
|---|---|---|---|
| `TextLoader` | One `.txt` file | One document for the whole file | Reads text; does not write it |
| `PyPDFLoader` | One PDF | One document per page | Class example: 43 pages gave 43 documents |
| `CSVLoader` | One CSV | One document per row | Class example: 5,574 rows gave 5,574 documents |
| `WebBaseLoader` | One web URL | Generally one document per loaded page of the URL | Uses BeautifulSoup internally to parse HTML |
| `DirectoryLoader` | A folder | Depends on the loader you pass in | Filters by file pattern (for example `*.txt`) |

**TextLoader.** `loader = TextLoader("file.txt")`, then `loader.load()`. Pass a path. The instructor's advice: keep files in the same folder as the notebook, or give the full path. Spaces in folder names can cause path errors.

**PyPDFLoader.** Needs the `pypdf` package. Each page becomes one document, so `len(docs)` equals the page count. To look at one page, index the list. To display metadata for each page, loop over the list.

**CSVLoader.** One row becomes one document. The row's values are placed in `page_content`. A 5,574-row file therefore gives 5,574 documents, which is why the total in class was not three.

**WebBaseLoader.** Fetches the page, parses the HTML with BeautifulSoup, and returns the text as documents. The instructor's class example used a LangChain documentation page.

**Correction or clarification (user agent warning).** The instructor said that importing `os` removes the user-agent warning. That is wrong. The warning means the request has no user-agent string. The fix is to set the `USER_AGENT` environment variable (or pass the header in the loader's configuration). Importing `os` does not set anything. The instructor later said the user agent "is not important" for the class, which is fair for a learning exercise.

**DirectoryLoader.** Takes a folder path, a glob pattern (for example `"*.txt"`), and a loader class, and calls that loader on each matching file. The class example used a `docs` folder with two text files and one CSV file.

**Correction or clarification (one loader per type).** The instructor showed that a directory loader handles one file type at a time. To read a mix of types, create one directory loader per type and combine the lists. The instructor said that passing an array of loaders to one call does not work. This is correct for the version used in class.

**Correction or clarification (encoding).** The instructor added `encoding="utf-8"` as a safety option for text files. Use it when a file has non-English characters. It is not required for plain ASCII files.

**Correction or clarification (deprecation).** The instructor said `langchain_community` "might go deprecated" and that new standards may replace it. This is a prediction. Check the current package status before you rely on the import path.

---

#### 12. Unstructured loaders (a preview)

The instructor said a generic loader, such as an Unstructured-based loader, can read a mixed file with text, tables, and images. This is more complex and was left for later. For RAG, mixed-content documents are common, so this will matter.

---

#### 13. Concept summary

1. A chain is a left-to-right pipeline: prompt, model, output parser.
2. `get_format_instructions()` tells the model the reply shape. It is optional.
3. Parsers: CSV (list), datetime (date), JSON (dictionary), Pydantic (validated object).
4. Pydantic defines the structure. `Field` adds a description. Validation follows the type.
5. Model replies are text. Parsers convert the text into the structure your code needs.
6. Document loaders read a source and return `Document` objects with `page_content` and `metadata`.
7. The number of documents depends on the loader: one per file (text), one per page (PDF), one per row (CSV).
8. RAG needs loaders first, then splitters, embeddings, a vector store, and a retriever.

---

#### 14. Self-test

1. What are the three parts of a LangChain chain in order?
2. What does `get_format_instructions()` return, and is it required?
3. Why does a CSV parser need a separator?
4. What is the difference between a JSON parser and a Pydantic output parser?
5. What do `Field` and `BaseModel` each do?
6. What is inside a LangChain `Document`?
7. How many documents does `TextLoader` return for one file? How many does `PyPDFLoader` return for a 43-page PDF?
8. Why does `CSVLoader` return one document per row?
9. Name one fix for a user-agent warning in `WebBaseLoader`.
10. Why does a plain Python PDF reader not replace a loader in a RAG pipeline?

**Answer key**

1. Prompt template, chat model, output parser.
2. A text instruction that describes the expected reply shape. It is optional. The model still returns text when it is not used.
3. The parser splits the reply on the separator. Without one, there is nothing to split on.
4. A JSON parser converts the reply to a dictionary. A Pydantic output parser converts it to an object of a defined class and validates the fields.
5. `BaseModel` defines the structure (fields and types). `Field` adds a description (metadata) that is included in the instructions.
6. `page_content` (the text) and `metadata` (data about the text, such as source and page).
7. One document for the text file. Forty-three documents for the PDF (one per page).
8. `CSVLoader` treats each row as one unit of content.
9. Set the `USER_AGENT` environment variable. Importing `os` does not fix it.
10. A loader converts text into `Document` objects with metadata, which later pipeline steps expect. Plain text does not carry that structure.

---

#### 15. Hands-on practice

**Exercise 1: Chain with CSV parser (20 minutes).** Build `prompt | model | CommaSeparatedListOutputParser()` to list five ingredients for a dish. Print the result type.
- Pass: the result is a Python list.

**Exercise 2: Format instructions on and off (15 minutes).** Run Exercise 1 with and without `get_format_instructions()` in the prompt. Compare the two outputs.
- Pass: you can describe the difference in one sentence.

**Exercise 3: JSON with a list field (25 minutes).** Define a Pydantic class with `ingredients: list[str]` and a `description: str` field. Parse the reply with `PydanticOutputParser`.
- Pass: the result is an object with a list of ingredients.

**Exercise 4: Loaders (30 minutes).** Put one `.txt`, one `.pdf` and one `.csv` in a folder named `docs`. Load each with its loader. Print the number of documents from each.
- Pass: the text loader gives 1 document, the PDF gives one per page, and the CSV gives one per row.

**Exercise 5: Directory loader (20 minutes).** Use `DirectoryLoader` with `glob="*.txt"` and `TextLoader` on the `docs` folder.
- Pass: only the text files load.

---

#### 16. Source gaps and open questions

- The date (30 Oct) comes from the LMS listing. The transcript does not state it.
- The instructor said the Drive folder would contain the code and "one Langchain" file that was missed. Check Drive for the loader code and compare it with section 11.
- The Drive upload of a Python PDF and `docs` folder was mentioned. Confirm the files are there.
- The instructor promised prompt engineering project ideas. Not yet seen.
- The next class covers text splitters and the first step of RAG (recording 32, 31 Oct per the index). The date needs confirming.

---

#### 17. Coverage checklist

- [x] Recording 31 transcript read to the end.
- [x] First complete chain (prompt, model, parser).
- [x] Format instructions, with the optional note.
- [x] CSV, datetime, JSON and Pydantic output parsers.
- [x] Pydantic `BaseModel` and `Field`, with the import note.
- [x] Failure modes discussion, with the hallucination correction.
- [x] Document, and why loaders come before RAG.
- [x] TextLoader, PyPDFLoader, CSVLoader, WebBaseLoader, DirectoryLoader.
- [x] User-agent, one-loader-per-type, encoding and deprecation corrections.
- [ ] Date to confirm.
- [ ] Drive loader code to check.

#### 18. References

- LangChain document loaders: https://python.langchain.com/docs/integrations/document_loaders/
- LangChain output parsers: https://python.langchain.com/docs/concepts/output_parsers/
- Pydantic models and fields: https://docs.pydantic.dev/latest/concepts/models/

Check these pages for current class names, import paths and version notes before you cite them.


---


## Chapter 12: 1 Nov 2026: Text Splitters, Embeddings, and Vector Stores (FAISS)

#### 1 Nov 2026: Text Splitters, Embeddings, and Vector Stores (FAISS)

**Lesson date:** Sunday 1 Nov 2026 (inferred from the transcript: the opening says "happy November" and the class is on the Rajyotsava holiday. The LMS index says 31 Oct. Confirm against the LMS header.)
**LMS recording:** 32 (transcript 141,329 characters, read to the end). The LMS title is not set; the transcript opens with "text splitters".
**Follows:** notes/2026-10-30-langchain-output-parsers-pydantic-and-document-loaders.md (recording 31)
**Covers:** why documents must be split, chunk size and chunk overlap, the character and recursive character splitters, splitting a PDF, embeddings (`embed_query` and `embed_documents`), OpenAI embedding models and dimensions, and a FAISS vector store with a similarity search.

> **Legend.** ⚠️ **GAP** marks an important topic the class did not cover. Each gap has a short explanation so you can study it. A **Correction or clarification** label marks a statement that needs fixing or more precision.

---

#### 1. Why split at all

A document is loaded as one `Document` per page (PDF) or per file (text). A 20-page PDF therefore gives 20 documents, and a 200-page PDF gives 200. Sending all of them in one call fails for three reasons:
1. **Token limit.** A model accepts a fixed number of tokens per call, so a large document cannot fit.
2. **Poor retrieval.** A model given a very long context may miss the relevant part.
3. **Irrelevant or wrong answers, or a timeout.** The instructor listed these as the results of sending too much.

Splitting (chunking) breaks the text into smaller pieces. Each piece is small enough to embed and to pass to a model as context. The retrieval step later finds the right pieces.

```mermaid
flowchart LR
    A[Loaded documents: 1 per page] --> B[Text splitter]
    B --> C[Chunks: small pieces with overlap]
    C --> D[Embeddings: numbers per chunk]
    D --> E[Vector store]
    E --> F[Retriever: top-k chunks for a query]
    F --> G[LLM answers from the chunks]
```

The instructor linked this to NLP tokenisation. Tokenisation splits text into units for the model. Splitting here works at a larger scale, on whole passages.

**Correction or clarification.** The instructor said that "everything boils down to retrieval" and that the aim of splitting is better retrieval. Splitting also controls cost and memory, because embedding and storage cost grow with the number of chunks.

---

#### 2. Chunk size and chunk overlap

- **Chunk size:** the maximum size of one chunk. The unit is characters in the examples.
- **Chunk overlap:** how many characters from the end of one chunk are repeated at the start of the next. Overlap keeps a link between chunks so that a sentence split across two chunks is not lost.

The instructor's worked example: with a chunk size of 10 and an overlap of 2, the second chunk starts with the last two characters of the first. Each later chunk repeats the end of the previous one.

```mermaid
flowchart LR
    subgraph Without overlap
    C1[Chunk 1: A to J] --> C2[Chunk 2: K to T]
    end
    subgraph With overlap 2
    D1[Chunk 1: A to J] --> D2[Chunk 2: I to R]
    D2 --> D3[Chunk 3: Q to Z]
    end
```

Rules of thumb the instructor gave (heuristics, not fixed rules):
- Small documents: chunk size of roughly 100 to 200.
- Medium: about 500. Large: about 1,000. Very large: about 2,000 to 3,000.
- Overlap: about 10% of the chunk size. Overlap is optional.

**Correction or clarification.** The instructor said that a chunk size of 1,000 is "mid-level" and 2,000 to 3,000 is "very large". These are the instructor's guidelines. The right value depends on the embedding model, the model's limit, and the question types. Test different values with a small set of questions and measure retrieval quality. The instructor also said overlap is "not compulsory". That is correct.

**Correction or clarification.** Chunk size is a limit, not a target. The splitter may produce chunks smaller than the limit, because it tries to keep whole words and sentences together. The number of chunks is not something you set. The instructor's room example makes the point: you control how many people fit in one room, and the splitter decides how many rooms it uses.

⚠️ **GAP: size measured in tokens, not characters.** The class measured size in characters. Models limit tokens, so the more useful measure in production is tokens. LangChain has a token-based splitter (`TokenTextSplitter`) and splitters that count tokens with the model's tokenizer. Study how token counts differ from character counts (one token is often about four characters in English, but this varies).

---

#### 3. Character text splitter

`CharacterTextSplitter` splits on one separator, then merges pieces up to the chunk size.

The class showed that with no separator and a chunk size of 5, the splitter cuts mid-word ("ARTIF", "ICIAL"). This damages meaning.

**Correction or clarification.** The instructor said the character splitter splits on a new line by default. In the LangChain version used in class, the default separator is a blank line (`"\n\n"`), not a single new line. Check the current docs. When a separator is given, the splitter uses it first and the chunk size second, so a separator can produce chunks that are far smaller or larger than the chunk size. This is what the class showed.

---

#### 4. Recursive character text splitter

`RecursiveCharacterTextSplitter` is the splitter the instructor recommended in most cases. It tries a list of separators in order, from the largest unit to the smallest.

Default order (the usual setting; the instructor described the same idea as a hierarchy):
1. Paragraph break (two new lines)
2. New line
3. Space (word boundary)
4. Single character (last resort)

The splitter first splits on the biggest separator. If a piece is still too large, it splits that piece on the next separator, and so on. Adjacent small pieces are merged back together up to the chunk size.

```mermaid
flowchart TD
    A[Text] --> B{Split on paragraph break}
    B -->|piece too big| C{Split on new line}
    C -->|piece too big| D{Split on space}
    D -->|piece too big| E[Split on characters]
    B -->|piece fits| M[Merge up to chunk size]
    C -->|fits| M
    D -->|fits| M
    E --> M
    M --> O[Chunks]
```

Class results:
- A 43-page PDF (43 documents) with chunk size 500 and overlap 50 became 77 chunks.
- A short text with no separator and chunk size 20 split into pieces that kept words whole.

The instructor's advice: do not give custom separators unless you know what they do. Let the splitter use its default hierarchy. A separator that is not a real unit (for example, splitting on every character) removes the logic.

**Correction or clarification.** The instructor said the recursive splitter "understands grammar" and "the syntax". It does not parse language. It follows a list of separators and a size limit. Describe it accurately in an interview: it splits by structural separators first, then by size, so it tends to keep paragraphs and sentences together.

⚠️ **GAP: other splitters.** The class mentioned token, NLTK and recursive splitters, and said that character and recursive are the ones used most. Important splitters it did not cover:
- **Markdown header splitter**: splits by headings, useful for documentation.
- **Code splitter**: splits by function and class for source code.
- **Semantic chunker**: splits where the meaning changes (uses embeddings to decide). More costly, but used for hard documents.

---

#### 5. Splitting a PDF

The class used the same Python PDF from recording 31. The steps:
1. Load the PDF with `PyPDFLoader`. The result is 43 documents (one per page).
2. Create a `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)`.
3. Call `split_documents(docs)`, not `split_text`. `split_text` works on a plain string. `split_documents` works on the list of `Document` objects and keeps their metadata.
4. The result is 77 documents.

Metadata is copied to each chunk. The page number may change, but the source file name stays the same. This is what lets a later answer say which file and page a fact came from.

**Correction or clarification.** The instructor said that a page can become one chunk or three, depending on content. This is correct for the recursive splitter. A page shorter than the chunk size can stay as one chunk, and a long page is split. Some chunks may hold text from one page only. Check the metadata before you assume a chunk comes from one page.

⚠️ **GAP: chunk ids and deduplication.** The class did not show how to give each chunk an id. In production you need stable ids so you can update or delete a chunk when the source changes, and so that duplicate chunks from re-running the pipeline are not stored twice.

---

#### 6. Embeddings

An embedding model converts text into a list of numbers (a vector). The list has a fixed length (the dimension), and the length depends on the model.

Key ideas from the class:
- Embedding models are separate from chat models. They return vectors, not text.
- The same text with a different model gives different vectors, and the lengths can differ.
- A single number in a vector has no meaning you can read. The meaning is in the overall pattern, which is why you cannot inspect the mapping.
- Similar text gives vectors that are close together. The class linked this to the coffee and tea example from NLP.

```mermaid
sequenceDiagram
    participant Code
    participant Emb as Embedding model
    participant VS as Vector store
    Code->>Emb: embed_documents([chunk1, chunk2, ...])
    Emb-->>Code: list of vectors
    Code->>VS: store vectors with text and metadata
    Note over Code,VS: Later
    Code->>Emb: embed_query(user question)
    Emb-->>Code: one vector
    Code->>VS: similarity search
    VS-->>Code: nearest chunks
```

#### embed_query and embed_documents

| Method | Input | Output | Use it for |
|---|---|---|---|
| `embed_query(text)` | One string | One vector | The user's question |
| `embed_documents(list)` | A list of strings | A list of vectors | The chunks in the knowledge base |

The instructor explained this distinction. In the class code, the documents were embedded with the documents method, and the query with the query method.

**Correction or clarification.** Use the method names that match the current LangChain embedding interface, and check the docs before writing them down.

#### OpenAI embedding models

| Model | Default dimension (class) | Notes |
|---|---|---|
| `text-embedding-3-small` | 1,536 | Used for practice in class |
| `text-embedding-3-large` | 3,072 | The instructor said it is more accurate and more expensive |

The `dimensions` parameter can shorten the vector (for example, 512). The class showed that this changes the length. The instructor said the default is usually best.

**Correction or clarification.** The instructor said that the large model is "more accurate". Accuracy depends on the task, so measure it on your data. The price difference is the instructor's view. Check the current OpenAI pricing before quoting any figure.

**Correction or clarification.** The instructor said that fewer dimensions mean faster retrieval and less storage. This is generally true, but it is a trade-off with quality. Shorter vectors can lose detail.

⚠️ **GAP: similarity metric.** The class did not name the measure used to compare vectors. Common measures are cosine similarity (the angle between vectors), dot product, and Euclidean distance. Many embedding models are designed for cosine similarity. Study what the measure means and how it changes the ranking. This is important for interview questions about retrieval.

⚠️ **GAP: embedding cost and rate limits.** Embedding many chunks costs money and may hit rate limits. The class did not cover batching, retries, or how to estimate cost before you embed a large document.

**Correction or clarification.** The instructor said the embedding models for Gemini are different from OpenAI's. The class showed Gemini embedding models with different dimensions. Confirm the current model names and dimensions in the provider's docs, as they change.

---

#### 7. Vector stores and FAISS

A vector store holds the vectors together with the text and metadata of each chunk. It also supports a similarity search: given a query vector, it returns the nearest stored vectors.

Vector stores named in class: **FAISS** (from Facebook AI, a library for fast similarity search, uses CPU or GPU), **Pinecone**, **ChromaDB** (planned for the RAG sessions), and **Redis**. Other stores exist, and the LangChain integrations list shows which ones work with which providers.

The class code created a FAISS store from the chunks and the embedding model in one call (`FAISS.from_texts` or `FAISS.from_documents` style). The store does the embedding internally. The class printed the number of vectors and the dimension (3 vectors of 1,536 dimensions for three test sentences).

```mermaid
flowchart LR
    A[Chunks] --> B[Embedding model]
    B --> C[Vectors]
    C --> D[(FAISS index)]
    Q[User question] --> E[Embedding model]
    E --> F[Query vector]
    F --> D
    D --> G[Top-k nearest chunks]
```

#### Save and load

The class saved the store to a local folder (`save_local`). The folder has an index file and a pickle file. The instructor said you cannot read them directly.

**Correction or clarification (security).** A pickle file can run code when it is loaded. Load a FAISS store only from a source you trust. Do not load a pickle file someone else sent you. Newer library versions require you to opt in to loading pickle files. Check the current FAISS integration docs.

#### Similarity search

The class searched the store for "explain AI" and got back the chunk about artificial intelligence, although the words differ. It also searched for "unsupervised learning" and "NLP", and got results that were not in the stored text. The instructor said this shows that retrieval must be controlled. A nearest-vector search always returns something, even when nothing relevant exists.

⚠️ **GAP: relevance thresholds and no-answer handling.** The class showed that the search always returns the top-k results. It did not show how to reject results that are not relevant enough (for example, with a score threshold), or how to tell the model to say "not found". This is the next topic and is central to RAG answer quality.

**Correction or clarification.** The instructor said that similarity search "finds the vectors close to each other, which have the same meaning". Closeness is a measure of similarity in the embedding space. It does not guarantee the same meaning. Describe it that way in an interview.

⚠️ **GAP: vector store index types.** FAISS offers index types (for example, flat index for exact search and approximate indexes for large data). The class used the default. For large collections, index choice affects speed and recall. Study this when you reach scale questions.

---

#### 8. Concept summary

1. A loader returns one document per page or file. Large documents must be split before embedding.
2. Chunk size is a limit. Chunk overlap repeats text between chunks to keep context. Both are settings you choose and then test.
3. The character splitter uses one separator. The recursive splitter uses a list of separators from paragraph to character.
4. `split_documents` keeps metadata. `split_text` works on plain strings.
5. An embedding model turns text into a fixed-length vector. Different models give different vectors and lengths.
6. `embed_query` embeds a single question. `embed_documents` embeds a list of chunks.
7. A vector store holds vectors, text and metadata, and returns the nearest vectors for a query.
8. Similarity search always returns results. Relevance control is a separate step.

---

#### 9. Self-test

1. Why does a 200-page PDF need splitting before an LLM can use it?
2. What does chunk overlap do, and what does it cost?
3. Is chunk size a fixed number of chunks or a limit per chunk?
4. Why is `RecursiveCharacterTextSplitter` usually preferred to a single-separator splitter?
5. What is the difference between `split_text` and `split_documents`?
6. What does an embedding model return, and what is the dimension?
7. When do you use `embed_query`, and when do you use `embed_documents`?
8. Name one reason a FAISS pickle file must be loaded with care.
9. Why does similarity search return results even when the question is not in the document?
10. Name one splitter that works on code and one that works on Markdown headings.

**Answer key**

1. A model accepts a limited number of tokens, and a whole document may not fit. Splitting also keeps retrieval focused.
2. It repeats the end of one chunk at the start of the next, so context across the boundary is kept. The cost is more chunks, which means more embedding and storage.
3. A limit per chunk. The number of chunks depends on the text and the splitter.
4. It splits on the largest structural separator that works, so paragraphs and sentences stay together where possible.
5. `split_text` takes a string and returns strings. `split_documents` takes `Document` objects and returns `Document` objects with metadata.
6. A list of numbers (a vector) whose length is the dimension of the model.
7. `embed_query` for a single question. `embed_documents` for a list of chunks.
8. Loading a pickle can run code. Load only files from a trusted source.
9. The search returns the nearest vectors. Nearest does not mean relevant. A threshold or a no-answer rule is needed.
10. A code splitter (for example, one for Python). A Markdown header splitter.

---

#### 10. Hands-on practice

**Exercise 1: Split and inspect (20 minutes).** Load one PDF. Split it with chunk size 500 and overlap 50. Print the number of chunks and the metadata of the first three chunks.
- Pass: the metadata includes the source file, and the chunk count differs from the page count.

**Exercise 2: Effect of size (20 minutes).** Repeat Exercise 1 with chunk sizes 200, 500 and 1,000. Note the chunk counts.
- Pass: you can explain why the counts change.

**Exercise 3: Separator experiment (15 minutes).** Use the character splitter with and without a separator on the same text. Compare the chunks.
- Pass: you can point out a chunk that breaks a word, if one exists.

**Exercise 4: Embed and count (20 minutes).** Embed five chunks with `embed_documents`. Embed one question with `embed_query`. Print the dimension of each vector.
- Pass: the dimensions match.

**Exercise 5: Store and search (25 minutes).** Build a FAISS store from the chunks. Run three questions, including one that is not in the document. Record the top result and whether it is relevant.
- Pass: you can name one question where the top result is irrelevant, and say what you would add to prevent it.

---

#### 11. Source gaps and open questions

- The date (1 Nov, inferred) needs checking against the LMS. The index says 31 Oct.
- The class did not show the complete splitting code. The instructor said the code is in Drive. Check the Drive folder for the splitter and FAISS code and compare it with sections 4 and 7.
- The instructor said ChromaDB would come later in the RAG sessions. Not covered here.
- The instructor said retrievers come next, after the festival break. The retrieval topics are planned for recording 33.

---

#### 12. Coverage checklist

- [x] Recording 32 transcript read to the end.
- [x] Why split, token limits, poor retrieval, and the failure modes.
- [x] Chunk size and chunk overlap, with the correction on heuristics.
- [x] Character splitter, with the default separator correction.
- [x] Recursive character splitter and the hierarchy.
- [x] Splitting a PDF with `split_documents` and metadata.
- [x] Embeddings, `embed_query` and `embed_documents`, and dimensions.
- [x] OpenAI embedding models and the dimension parameter.
- [x] FAISS, save and load, and similarity search.
- [x] Pickle security correction.
- [x] Gaps marked: token-based size, other splitters, chunk ids, similarity metric, cost and rate limits, relevance thresholds, index types.
- [ ] Date to confirm.
- [ ] Drive code to check.

#### 13. References

- LangChain text splitters: https://python.langchain.com/docs/concepts/text_splitters/
- LangChain embedding models: https://python.langchain.com/docs/concepts/embedding_models/
- LangChain vector stores: https://python.langchain.com/docs/concepts/vectorstores/
- OpenAI embeddings guide: https://platform.openai.com/docs/guides/embeddings
- FAISS: https://github.com/facebookresearch/faiss

Check these pages for current class names, defaults and pricing before you cite them.


---


## Chapter 13: 14 Nov 2026: Retrievers, Similarity Search, and the RAG Architecture

#### 14 Nov 2026: Retrievers, Similarity Search, and the RAG Architecture

**Lesson date:** Sat 14 Nov 2026 (the instructor's remark in the transcript refers to 14 November). The LMS index says 13 to 14 Nov. Confirm against the LMS header.
**LMS recording:** 33 (transcript 146,324 characters, read to the end). The class continued the next day for doubts; that part is not in this recording.
**Follows:** notes/2026-11-01-text-splitters-embeddings-and-vector-stores.md (recording 32)
**Covers:** what a retriever is, similarity search (cosine, Euclidean, dot product), `top_k`, `similarity_search` vs `as_retriever`, the reason for RAG (private data and hallucination), the two RAG pipelines (indexing and retrieval-augmentation-generation), and the calls made in each.

> **Legend.** ⚠️ **GAP** marks an important topic the class did not cover. **Correction or clarification** marks a statement that is wrong or too loose.

---

#### 1. Where the retriever sits

The chain of steps from the earlier classes:

```mermaid
flowchart LR
    L[Load] --> S[Split into chunks]
    S --> E[Embed]
    E --> V[(Vector store)]
    Q[User query] --> QE[Embed query]
    QE --> R[Retriever]
    V --> R
    R --> T[Top-k chunks]
```

A **retriever** is a LangChain component that takes a query, compares it with the vectors in the store, and returns the most relevant chunks. It is a reusable object sitting on top of the vector store. It does not generate an answer.

The instructor's library analogy: the student (the user) asks a teacher (the LLM). The teacher asks a librarian (the retriever) to fetch books (chunks) from the library (the vector store). The librarian returns the relevant books, and the teacher writes the answer.

**Correction or clarification.** The analogy is useful, but a retriever does not "know" which books are relevant in the way a librarian does. It ranks stored vectors by a numeric measure, as section 2 explains.

---

#### 2. Similarity search and its measures

Similarity search turns the query into a vector and compares it with the stored vectors. The three measures named in class:

| Measure | What it measures | Score meaning (class) | Notes |
|---|---|---|---|
| Cosine similarity | The angle between two vectors | Range -1 to 1. Near 1: same direction. Near -1: opposite. | Most common in RAG |
| Euclidean distance | The straight-line distance between two points | Smaller = closer = more similar | Same idea as nearest neighbour |
| Dot product | Multiply matching values and add | Positive: same direction. Zero: perpendicular. Negative: opposite. | Common in ML and neural networks |

**Correction or clarification (cosine range).** The instructor said that a cosine score near zero means "a little similar". That is wrong. A cosine score of 0 means the vectors are at 90 degrees (no linear relation). Scores near -1 mean opposite direction. Use this table in interviews:
- 1: same direction (very similar)
- 0: unrelated (perpendicular)
- -1: opposite

**Correction or clarification (examples).** Word-level examples of similar and opposite meanings mix the idea of meaning with the idea of vector direction. The embedding model decides the vector direction, and a word pair's score depends on what that model learned. Do not treat any example pair as a fixed score.

**Correction or clarification (popularity).** The instructor said that by default most people use cosine similarity. Cosine is common in RAG, but check the vector store's default before you assume it. Section 6 gives the FAISS and Chroma defaults.

**Correction or clarification (dot product).** Dot product is a valid measure. For unit-length (normalised) vectors it ranks results the same way as cosine, so some systems use it for speed. Do not describe dot product as unsuitable for RAG.

⚠️ **GAP: normalised vectors.** The class did not explain that cosine similarity equals the dot product of unit-length vectors. This explains why some systems normalise vectors and then use the faster dot product. This is a common interview question.

---

#### 3. Top-k retrieval

Top-k means the retriever returns only the k best matches. The class described it as a filter, like `LIMIT` in SQL. The point is to send the model fewer chunks, which saves tokens and cost, and to reduce noise.

Class example: with `k = 1`, the retriever returned one chunk. With `k = 3`, it returned three.

**Correction or clarification.** Top-k is not the same as an SQL filter applied after a full scan. The vector store finds the nearest vectors directly and returns the k closest. The "limit" comparison is a useful memory aid, but the search itself is a nearest-neighbour search.

**Correction or clarification (choice of k).** The instructor said there is no rule for k and that it is "requirement based". That is true as a general answer. Test different values of k against real questions and measure whether the right chunk is in the list.

⚠️ **GAP: relevance thresholds.** The class did not show that a score threshold can reject weak matches. Top-k always returns k results, even when all of them are unrelated. A threshold (for example, keep only chunks with a score above a set value) or a fallback answer is needed. This is a main source of wrong answers in RAG.

⚠️ **GAP: reranking and hybrid search.** The class mentioned keyword search, hybrid search and reranking only briefly. Study these:
- **Hybrid search**: combine keyword matching (for example, BM25) with vector search. Helps with product codes, names, and exact terms that embeddings handle poorly.
- **Reranking**: use a second, slower model to re-score the top candidates before sending them to the LLM.
- **MMR (maximal marginal relevance)**: choose results that are relevant and not repetitive.

---

#### 4. Keyword search and similarity search

The instructor compared a keyword search for "fruits" with a similarity search for "which fruits do I like?" over three sentences:
- "I love eating apples."
- "I enjoy eating mangoes."
- "Fruit grows on trees."

A keyword search matches the word "fruit" and returns only the third sentence. A similarity search compares meaning and returns the first two as the closest matches.

The point: embeddings match meaning, not exact words. Keyword matching misses synonyms and paraphrases.

---

#### 5. `similarity_search` vs `as_retriever`

Two ways are shown in class.

**Direct similarity search.** `vectorstore.similarity_search(query, k=...)` returns a list of documents. It is a one-time search.

**Retriever object.** `retriever = vectorstore.as_retriever(search_kwargs={"k": 3})`, then `retriever.invoke(query)`. The retriever is a reusable LangChain component. It can be placed into a chain later.

| Feature | `similarity_search` | `as_retriever` |
|---|---|---|
| Returns | List of documents | A retriever object (called with `invoke`) |
| Reusable in chains | Not directly | Yes |
| Top-k setting | Argument on the call | `search_kwargs` on the object |

The instructor said that `as_retriever` is the better choice for RAG because it is reusable. This is a fair point. Both methods use the same similarity search underneath.

**Correction or clarification.** The instructor said that the retriever "does not call the LLM". In the class code, the query is embedded by an API call to the embedding model, and the store is queried. That is an embedding call, not a chat-model call. Say this precisely: retrieval uses an embedding model, and generation uses a chat model.

**Correction or clarification (mixed wording in class).** The class used "LLM" loosely: the retriever compares vectors without a chat model, but the query and chunks do pass through an embedding model API. Use this rule: an embedding model call creates vectors, a chat model call generates text.

---

#### 6. Where the distance measure is set

The instructor said the distance measure (cosine, Euclidean or dot product) is set when the vector store is defined, not in the retriever code. This is right in general, but the class did not name the default.

**Correction or clarification (store defaults).** In LangChain's FAISS wrapper, the default index uses Euclidean (L2) distance, and cosine needs normalised vectors or a different setup. Chroma's default is also squared L2; cosine is chosen when the collection is created (for example, with the `hnsw:space` metadata set to `cosine`). Defaults differ between stores and versions, so check the current docs. The class's FAISS example therefore ranked by Euclidean distance, not cosine.

⚠️ **GAP: score interpretation.** Euclidean gives a distance (lower = better), while cosine gives a similarity (higher = better). The sort order is opposite. Mixing them up gives wrong rankings. The class did not state this.

---

#### 7. Why RAG exists

The instructor's reasons:
1. **Private data.** A general LLM has not seen an organisation's internal documents (for example, an HR policy or an internal audit report). It cannot answer from them without help.
2. **Hallucination.** Without a source, a model may generate a plausible but wrong answer. Giving the model the right source text reduces this.

The instructor said RAG retrieves from a given source, not from the open web. This is the core idea.

**Correction or clarification (training data vs live web).** The instructor said an LLM "gets its data from the whole web". A model learns patterns from training data collected before a cut-off date. It does not browse the web on each question, unless a tool does that. Say "training data" in interviews.

**Correction or clarification (hallucination).** The instructor said RAG "prevents hallucination". RAG reduces hallucination when the right chunks are retrieved and the model follows the instruction to answer only from them. It does not remove hallucination. A wrong retrieval, or a model that ignores the context, can still give a wrong answer. Say "reduces" in interviews.

**Correction or clarification (the job-search and sick-leave examples).** The instructor gave two examples: internal audit reports and the number of jobs posted. The sick-leave answer ("12 per month") was an illustration of a generic answer, not a fact. Do not quote it as a real policy.

---

#### 8. The RAG architecture: two pipelines

RAG has two pipelines.

```mermaid
flowchart TB
    subgraph IDX["Indexing pipeline: build the knowledge base, rerun when the source changes"]
    S1[Source: PDF, CSV, web, database] --> S2[Document loader]
    S2 --> S3[Text splitter]
    S3 --> S4[Embedding model: call 1]
    S4 --> S5[(Vector store with metadata)]
    end
    subgraph Retrieval-augmentation-generation pipeline: every user question
    U[User question] --> U1[Embedding model: call 2]
    U1 --> U2[Retriever: top-k chunks]
    S5 --> U2
    U2 --> U3[Augmented prompt: system instruction + context + question]
    U3 --> U4[Chat model: call 3, generation]
    U4 --> U5[Answer]
    end
```

#### Indexing pipeline

- Also called "building the knowledge base".
- Steps: load the source, split it, embed the chunks, and store the vectors with their metadata.
- Runs once, and again whenever the source changes.
- Makes one embedding call per chunk.

#### Retrieval-augmentation-generation pipeline

- Runs on every user question.
- **Retrieval:** embed the question (one embedding call), search the store, return the top-k chunks.
- **Augmentation:** build a prompt from a system instruction, the retrieved chunks (the "context"), and the question.
- **Generation:** the chat model (one generation call) writes the answer from the augmented prompt.

**Correction or clarification.** The instructor said the indexing pipeline is "one-time". It runs once per document set and again only when the source changes. The class also said it is an expensive step if repeated often, which is correct.

**Correction or clarification (what augmentation means).** The instructor said augmentation is "prompt engineering". Augmentation is the step that adds the retrieved context to the prompt. Prompt engineering is one part of building that prompt. Keep the two terms separate.

**Correction or clarification (retrieval is not generation).** RAG makes three model calls in total: one for each chunk at indexing time, one for the question, and one for the answer. The question and chunk calls use the embedding model. Only the last uses a chat model.

#### How to explain RAG in an interview (from class)

1. RAG has two pipelines: indexing and retrieval-augmentation-generation.
2. Indexing builds the knowledge base: load, split, embed, store.
3. At question time: embed the question, retrieve the top-k chunks, augment the prompt with them, and generate the answer.
4. Tell the model to say "I don't know" when the context does not contain the answer.
5. Keep the terms "knowledge base" and "context" in the answer.

---

#### 9. Concept summary

1. A retriever returns the most relevant stored chunks for a query. It is a reusable component.
2. Similarity search uses cosine similarity (1 same, 0 unrelated, -1 opposite), Euclidean distance (smaller is closer), or dot product.
3. `top_k` returns the k best matches. It saves tokens and cost.
4. `as_retriever` makes a reusable retriever object. `similarity_search` returns documents directly.
5. Retrieval uses an embedding model. Generation uses a chat model.
6. RAG reduces hallucination and lets a model use private data.
7. Indexing pipeline: load, split, embed, store. Retrieval-augmentation-generation pipeline: embed question, retrieve, augment, generate.
8. The model should say "I don't know" when the context does not answer the question.

---

#### 10. Self-test

1. What does a retriever return, and does it generate an answer?
2. What cosine score means "unrelated", and what score means "opposite"?
3. Which measure gives a smaller number for closer vectors: cosine or Euclidean?
4. Why can a keyword search miss a relevant sentence that a similarity search finds?
5. What is the difference between `similarity_search` and `as_retriever`?
6. Name two reasons to use RAG instead of asking a model directly.
7. What does the indexing pipeline do, and when does it run?
8. What are the three model calls in a full RAG cycle?
9. What should the prompt tell the model when the retrieved context does not contain the answer?
10. Why does RAG reduce hallucination but not remove it?

**Answer key**

1. The top-k most relevant chunks. No, it does not generate an answer; the chat model does.
2. 0 is unrelated (perpendicular). -1 is opposite.
3. Euclidean: a smaller distance means closer.
4. Keyword search matches exact words. Similarity search matches meaning, so a paraphrase can score highly.
5. `similarity_search` returns a list of documents. `as_retriever` returns a reusable retriever object that is called with `invoke`.
6. To use private data the model has not seen, and to reduce hallucination by giving it source text.
7. It loads, splits, embeds and stores the source. It runs once per document set, and again when the source changes.
8. One embedding call per chunk (indexing), one embedding call for the question, and one chat call for the answer.
9. Say "I don't know" (or equivalent) when the context does not contain the answer.
10. Retrieval can miss the right chunk, and the model can still ignore or misread the context.

---

#### 11. Hands-on practice

**Exercise 1: Keyword vs similarity (15 minutes).** Use the three fruit sentences. Run a keyword match for "fruit" and a similarity search for "which fruits do I like?".
- Pass: you can explain why the results differ.

**Exercise 2: Distance measure (20 minutes).** Check the default distance of your vector store. Then build a store with normalised vectors and compare the ranking with cosine.
- Pass: you can say which measure your store uses.

**Exercise 3: Top-k (15 minutes).** Run the same question with k = 1, 2 and 3. Record the time for each run.
- Pass: you can say what changed in the answer and the time.

**Exercise 4: Retriever object (20 minutes).** Build a retriever with `as_retriever(search_kwargs={"k": 3})`. Call `invoke` with two questions.
- Pass: the output is a list of documents for each question.

**Exercise 5: Explain the architecture (20 minutes).** Without notes, draw the two RAG pipelines and label the three model calls.
- Pass: the drawing matches section 8.

---

#### 12. Source gaps and open questions

- The date (14 Nov) comes from the transcript. The LMS index says 13 to 14 Nov.
- The class ended with a promise to answer doubts the next day. That session is not in this recording.
- The screenshot of the architecture diagram was mentioned. Check Drive for the image and the Excel version.
- The class ran a PDF example (with a question about factorial). Check Drive for the code, and compare the default distance measure with section 6.
- The instructor said the RAG coding would take at least three sessions. Recording 34 starts the RAG architecture in detail.

---

#### 13. Coverage checklist

- [x] Recording 33 transcript read to the end.
- [x] Retriever definition and the library analogy.
- [x] Keyword vs similarity search example.
- [x] Cosine, Euclidean and dot product, with the cosine range correction.
- [x] Top-k and its SQL analogy, with the correction.
- [x] `similarity_search` vs `as_retriever`.
- [x] Distance default (FAISS) correction and score direction gap.
- [x] Why RAG (private data and hallucination), with the training-data and hallucination corrections.
- [x] Indexing and retrieval-augmentation-generation pipelines, with three model calls.
- [x] Interview explanation script.
- [x] Gaps: thresholds, reranking, hybrid search, MMR, normalised vectors, score direction.
- [ ] Date to confirm.
- [ ] Drive code and diagram to check.

#### 14. References

- LangChain retrievers: https://python.langchain.com/docs/concepts/retrievers/
- LangChain vector stores: https://python.langchain.com/docs/concepts/vectorstores/
- FAISS (distance metrics and index types): https://github.com/facebookresearch/faiss/wiki
- Cosine similarity: https://en.wikipedia.org/wiki/Cosine_similarity

Check these pages for current class names, defaults and distance options before you cite them.


---


## Chapter 14: 15 Nov 2026: Tokenization, Chunking vs Embedding, More Document Loaders, and Specialised Splitters

#### 15 Nov 2026: Tokenization, Chunking vs Embedding, More Document Loaders, and Specialised Splitters

**Lesson date:** Sun 15 Nov 2026 (the transcript refers to "today's folder, 15th November"). The LMS index had 14 Nov; update it.
**LMS recording:** 34 (transcript 133,717 characters, read to the end).
**Follows:** notes/2026-11-14-retrievers-similarity-search-and-rag-architecture.md (recording 33)
**Covers:** the difference between tokenization, chunking and vectorisation; what a token is; how the embedding model handles tokens; the RAG flow with metadata and IDs; more loaders (text, glob directory, CSV, web/GitHub file, Markdown, unstructured, JSON with jq, PDF with PyMuPDF, PyPDF and unstructured); splitters (recursive by language, Markdown header, token-based with tiktoken); and the Dify low-code/no-code platform.

> **Legend.** ⚠️ **GAP** marks an important topic the class did not cover. **Correction or clarification** marks a statement that is wrong or too loose.
> **Transcript note:** the auto-generated transcript mishears some names. "Diffie" in the transcript is most likely **Dify** (the low-code RAG platform), and "Foro Mini" is GPT-4o mini. The class also says "Agent KA", which is most likely "agentic" or "agents". Check the audio or Drive materials before you quote these.

---

#### 1. Four words that get confused

| Term | What it does | Output | Who runs it |
|---|---|---|---|
| Chunking | Splits a long document into smaller pieces | Text chunks | You (loader or splitter) |
| Tokenization | Splits text into tokens (sub-word units) and gives each token an ID | Token IDs (integers) | Done inside the embedding model's API |
| Embedding (vectorisation) | Turns a chunk or query into a vector of numbers that represents its meaning | Vector (for example, 1,536 floats) | Embedding model |
| Vector store | Stores vectors with their text and metadata | Index | Vector database |

The instructor's main point: tokenization and embedding are different processes. They happen inside the embedding model's API, so in RAG code you pass text and get vectors back.

```mermaid
flowchart LR
    D[Long document] --> C[Chunking: split into sections]
    C --> T[Tokenization: text to token IDs, inside the model]
    T --> V[Embedding: token IDs to vector]
    V --> DB[(Vector store: vector + text + metadata + ID)]
```

**Correction or clarification (token size).** The instructor said "100 words form a token" in his example. That is wrong. In English, a token is roughly 3 to 4 characters, or about three-quarters of a word. Use this figure in interviews, and check your model's tokenizer for exact counts.

**Correction or clarification (embedding input limits).** The instructor said you cannot put a 100-page PDF into one vector. The more accurate reason is that embedding models have a maximum input length in tokens, and retrieval works best when each chunk covers one topic. Both reasons lead to chunking, but the input limit is the technical one.

**Correction or clarification (token IDs and closeness).** The class used token IDs such as 10 and 30 and said that because 10 and 30 are numerically close, "light" and "love" are similar. This is wrong. Token IDs are arbitrary identifiers from a vocabulary list. Their numeric value has no meaning, so closeness of IDs means nothing. Similarity comes from the vectors that the model produces from those tokens, and the vectors are what the store compares.

---

#### 2. Where the tokenizer sits

The class described the embedding model as two layers.

```mermaid
sequenceDiagram
    participant Dev as Your code
    participant API as Embedding API
    participant Tok as Tokenizer (internal layer)
    participant Emb as Embedding network
    participant DB as Vector store
    Dev->>API: text chunk (raw string)
    API->>Tok: split into tokens, assign token IDs
    Tok->>Emb: token IDs
    Emb-->>API: vector (list of floats)
    API-->>Dev: vector
    Dev->>DB: vector + original text + metadata + ID
```

The developer writes no tokenization code. The Hugging Face models and OpenAI's embedding models both carry out this step internally. The instructor said the same happens at query time, because the user's question is also tokenized and embedded.

**Correction or clarification (tokenization is not only at indexing).** The class said tokenization happens in both the indexing and retrieval pipelines. That is right: the query goes through the same API layer, so it is tokenized too.

**Correction or clarification (tokenization carries no meaning).** The class said "tokenization does not capture semantics". That is correct: it only splits and numbers the text. Meaning is captured in the embedding step. The class's comparison of a token to "tall, handsome, smart" adjectives is loose. Use it only as a memory aid.

---

#### 3. What a RAG store keeps

The instructor's answer to "do we convert chunks back to text?" was no. The store keeps three things for each chunk:
1. The vector (used for similarity search).
2. The original text (passed to the LLM as context).
3. Metadata and an ID that links the three together (for example, the source file, page or sheet).

Metadata matters when you have several sources. The class example: a PDF and an Excel file. Metadata tells you which chunk came from where.

Retrieved text, not vectors, goes to the LLM. The vectors are only used to find the text.

**Correction or clarification (what the class called memory).** The instructor said "memory is nothing but your vector DB". That is a loose analogy. In LangChain terms, the vector store is the knowledge base for retrieval. Conversation memory is separate and stores past turns in a chat. The class later said both are parts of memory, so keep the two apart when you explain them.

**Correction or clarification (cost).** The instructor said "everything comes with a cost". Embedding each chunk costs money at indexing time, and each query embeds the question and sends context tokens to the LLM. Say this precisely in interviews.

---

#### 4. Tokenizers across models

The class compared tokenizers using the OpenAI tokenizer web tool and the `tiktoken` library. It showed that the same text gives different token counts on a newer and an older OpenAI model.

Use `tiktoken` like this:
- `tiktoken.encoding_for_model("gpt-4o-mini")` returns the tokenizer used by that model.
- `len(enc.encode(text))` gives the token count.

**Correction or clarification (tiktoken covers OpenAI only).** `tiktoken` is OpenAI's tokenizer. Gemini, Anthropic and Hugging Face models use their own tokenizers, so counts from `tiktoken` only estimate their token use. The class said "Gemini or Anthropic will have different tokenization", which is correct, but the code it showed works only for OpenAI models.

⚠️ **GAP: model context limits and budgets.** The class did not show how to check an embedding model's maximum input tokens, or how to set a budget on chunk size against that limit. Look up the limit for the model you use before choosing a chunk size.

---

#### 5. Chunk size and overlap, practical view

The class used an online chunking visualiser:
- With chunk size 25 and overlap 0, a 2,568-character text produced 107 chunks. The average size was 24.8.
- With a short passage (89 characters) and chunk size 25, the class got 4 chunks. With overlap 5 and the character splitter it got 5 chunks. The recursive splitter, with overlap 5, produced about 4 chunks with better breaks.

The point the instructor made: the character splitter can cut in the middle of a word, while the recursive splitter prefers paragraph, sentence and word breaks. The earlier note (14 Nov, and the 1 Nov note) has the full rules.

**Correction or clarification (average chunk size).** The instructor said an average of 24.8 is "because I have given a chunk size of twenty-five". This is roughly right, but the number is an average of the chunk lengths after splitting on separators. The chunk size is a maximum, not a fixed length.

---

#### 6. Loader roundup

The class showed these loaders in order.

| Loader | Use | Note |
|---|---|---|
| `TextLoader` | One plain text file | One document per file |
| `TextLoader` for `.srt` | Subtitle files | SRT files are plain text with timing lines |
| `DirectoryLoader` with `glob` | Many files in a folder | Use a glob pattern (for example, `**/*.srt`) and a loader class per type |
| `CSVLoader` | Rows of a CSV file | One document per row |
| Web loader (for example, `WebBaseLoader`) | A web page | Parses HTML; not suited to raw file URLs |
| `urllib.request.urlretrieve` | Download a file from a URL (for example, a raw GitHub `.md` file) | Save it locally, then use a file loader |
| `UnstructuredMarkdownLoader` | Markdown files | `mode="single"` gives one document; `mode="elements"` splits by headings, paragraphs and lists |
| `JSONLoader` | JSON files | Needs `jq`; uses a `jq_schema` expression |
| `PyPDFLoader`, `PyMuPDFLoader` | PDF files | One document per page |
| `UnstructuredPDFLoader` | PDF files with images, tables or scans | Slow; needs extra system tools |

**Correction or clarification (`requests` vs `urllib`).** The instructor said urllib "requires requests". The standard `urllib.request` module does not need the `requests` library. `urlretrieve` works on its own.

**Correction or clarification (GitHub links).** The class showed a raw `.md` file. A normal GitHub page URL returns HTML, not the file. Use the raw URL (`raw.githubusercontent.com/...`) to get the file itself.

⚠️ **GAP: private sources and credentials.** The class mentioned that private GitHub or document sources need credentials, and did not show how to store them. Keep tokens in environment variables or a secrets manager, never in notebooks or repos.

⚠️ **GAP: untrusted URLs.** Downloading from a URL the user supplies is a security risk (for example, it can fetch internal addresses or huge files). Add an allowlist of domains, a size limit and a timeout.

#### 6.1 JSON loader and `jq_schema`

The class built a chat JSON file and showed three `jq_schema` expressions.

| Expression | `text_content` | What it loads |
|---|---|---|
| `.` | `False` | The whole JSON file as one document |
| `.messages[]` | `False` | Each message in the `messages` array as its own document, with metadata |
| `.messages[].content` | `False` | Only the `content` string of each message |

**Correction or clarification (array syntax).** The class wrote `.messages` and described it as "every element of the array". In `jq`, you must write `.messages[]` to iterate over an array. Without `[]`, you get the whole array as one value.

**Correction or clarification (`text_content`).** The class said `text_content=True` makes LangChain treat the file as plain text. That is right: `text_content=False` tells the loader that the content is JSON and the schema applies.

Install `jq` before you use this loader (`pip install jq`).

#### 6.2 PDF loaders

The class used `PyMuPDFLoader`, `PyPDFLoader` and `UnstructuredPDFLoader` on the same PDF. Each returns one document per page, with source and page metadata.

Choose by the PDF:
- Plain text PDFs: PyPDF or PyMuPDF.
- Mixed content (images, tables, scans): unstructured, with OCR tools installed.

**Correction or clarification (unstructured needs extra tools).** The class said unstructured reads "everything". It reads more formats, but OCR needs system tools (Tesseract for OCR and Poppler for PDF rendering), and some strategies need NLTK or other models. Expect a long install.

⚠️ **GAP: table and image extraction quality.** The class said unstructured reads tables and images, but did not compare the output for a real table. Test it on your own PDF before you rely on it. This matters for the multimodal project in recording 36.

---

#### 7. Unstructured loader and modes

- `mode="single"`: the whole file is one document.
- `mode="elements"`: the file is split into logical elements such as titles, paragraphs, lists and footers.

The class's point: use unstructured when a source mixes formats or contains scanned text. This is common in real RAG projects.

---

#### 8. Splitters

Three more splitters were shown.

#### 8.1 Language-aware recursive splitter

`RecursiveCharacterTextSplitter.from_language(language=Language.PYTHON, chunk_size=..., chunk_overlap=0)`

The splitter uses separators that suit the language (for example, `class` and `def` boundaries in Python). It is useful when the source is code. The class also named Java and C++ as options.

**Correction or clarification (not a topic splitter).** The class asked if there is a splitter for topics. There is none built in. Topic-based splitting needs a semantic splitter or a sectioning rule based on headings.

#### 8.2 Markdown header splitter

`MarkdownHeaderTextSplitter` splits on headings (`#`, `##`, `###`). Each chunk keeps its heading as metadata. The class showed a document with team sections.

#### 8.3 Token text splitter

`TokenTextSplitter` splits by token count instead of characters. It uses `tiktoken` for OpenAI models.

**Correction or clarification (token limit vs character limit).** The class said a token splitter is useful when you care about the model's token budget. That is right. The chunk size is in tokens, so the size is more reliable for OpenAI models than character limits.

⚠️ **GAP: other splitters.** The class mentioned that LangChain has many more splitters (for example, semantic splitting, HTML, and JSON). It did not show them. Check the LangChain text-splitter reference before you pick one.

---

#### 9. Dify (low-code platform)

The class introduced Dify, a low-code/no-code platform for building RAG apps and agents by drag and drop. The instructor said the plan is to:
1. Build two end-to-end RAG projects in code (one with a single document type, one multimodal).
2. Then show Dify on the free version.

The instructor's reasons: learn the code first, because when a no-code tool fails you must debug the code. Companies sometimes use these tools and then tweak the generated code.

**Correction or clarification (Claude and code generation).** The instructor said Claude can "take over your system" and run code for you. In this app, Claude does not control the user's computer unless a connected tool allows it. Do not use this as a guide to what Claude can do in your setup.

---

#### 10. Projects shown in class

- Nisharuddin showed a text summariser (file or text input, summary length, Gemini or OpenAI, chosen at run time).
- Nisha showed an email generator (tone, recipient, subject, optional sender name, OpenAI, history in the session).
- Shyam showed a text generator and summariser.
- Manoj showed an email assistant and a text summariser in a GitHub repo with a README and requirements file.
- The instructor recommended one GitHub repository per portfolio, linked from the CV.

The instructor planned two end-to-end RAG projects over the coming weekend (single-type data on Saturday, multimodal on Sunday).

---

#### 11. Concept summary

1. Chunking splits; tokenization splits into token IDs; embedding turns text into vectors. The embedding API does the tokenization internally.
2. Tokens are roughly 3 to 4 characters, not 100 words.
3. Vectors are compared; token IDs are arbitrary numbers and carry no similarity.
4. The vector store keeps the vector, the original text, the metadata, and an ID that links them.
5. Only retrieved text goes to the LLM.
6. Loaders: text, directory with glob, CSV, URL download, Markdown, unstructured, JSON with `jq_schema`, PDF (PyPDF, PyMuPDF, unstructured).
7. Splitters: character, recursive, language-aware recursive, Markdown header, token-based.
8. `tiktoken` counts tokens for OpenAI models only.

---

#### 12. Self-test

1. What is the difference between tokenization and embedding?
2. Where does tokenization happen when you call an OpenAI embedding model?
3. Why do token IDs not indicate similarity?
4. What four things does a RAG store keep for each chunk?
5. Which text goes to the LLM: the vector or the original text?
6. Which `jq_schema` gives one document per message, and which gives only the message content?
7. When would you choose the unstructured PDF loader over PyPDF?
8. What does `mode="elements"` do in the Markdown loader?
9. Why is `tiktoken` not exact for Gemini or Anthropic models?
10. What does the Markdown header splitter store as metadata?

**Answer key**

1. Tokenization splits text into tokens and assigns IDs. Embedding turns the text (through its tokens) into a vector of numbers that represents meaning.
2. Inside the embedding API, before the vector is produced. You do not write tokenization code.
3. Token IDs are arbitrary indexes into a vocabulary. Only the vectors produced from them carry meaning.
4. The vector, the original text, metadata (such as source and page), and an ID that links them.
5. The original text (and its metadata). The vector is used only to find it.
6. `.messages[]` gives one document per message. `.messages[].content` gives only the content string.
7. When the PDF has images, tables or scanned pages that need OCR or layout parsing.
8. It splits the file into logical elements (titles, paragraphs, lists, footers) instead of one document.
9. `tiktoken` uses OpenAI's tokenizer rules. Other providers use their own tokenizers, so counts differ.
10. The heading text (and the heading level) for each section.

---

#### 13. Hands-on exercises

**Exercise 1: Token count (15 minutes).** Use `tiktoken` for two OpenAI models on the same paragraph. Record the counts.
- Pass: you can say why they differ, or why they may not.

**Exercise 2: Chunk visualiser (15 minutes).** Use the online chunking tool with chunk sizes 25 and 40, and overlap 0 and 5.
- Pass: you can predict the chunk count before you run it.

**Exercise 3: Loaders (30 minutes).** Load one `.srt`, one CSV, one Markdown file and one JSON file. Print the metadata of each document.
- Pass: each loader gives the expected number of documents.

**Exercise 4: JSON schema (20 minutes).** Run the three `jq_schema` options on the same JSON. Print the first document of each.
- Pass: you can explain the difference in one sentence each.

**Exercise 5: Markdown headers (20 minutes).** Split a Markdown file with `MarkdownHeaderTextSplitter`. Print each chunk's metadata.
- Pass: each chunk has the heading it came from.

---

#### 14. Source gaps and open questions

- The date is 15 Nov from the transcript's folder name. Confirm against the LMS header.
- Several names are mis-transcribed (Dify, GPT-4o mini, agentic). Check the audio or Drive materials before you quote them.
- The shared Data folder (ragdata) and the temp file were not inspected in this session. Check them on Drive.
- The instructor said he would share a document on token vs vector vs embedding. Check whether it is in Drive.
- The instructor said he would share a list of loader commands for different editors. Check Drive.

---

#### 15. Coverage checklist

- [x] Recording 34 transcript read to the end.
- [x] Tokenization, vectorisation and chunking, with the three corrections.
- [x] Where the tokenizer sits and why it is invisible to the developer.
- [x] Metadata and ID linking in the store.
- [x] `tiktoken` and its limits.
- [x] Loader roundup, including JSON `jq_schema` and PDF loaders.
- [x] Unstructured modes.
- [x] Language, Markdown and token splitters.
- [x] Dify introduction.
- [x] Projects shown in class.
- [x] Gaps: token limits, credentials, URL safety, table extraction, other splitters.
- [ ] Date to confirm.
- [ ] Drive data folder and temp file to check.

#### 16. References

- LangChain document loaders: https://python.langchain.com/docs/integrations/document_loaders/
- LangChain text splitters: https://python.langchain.com/docs/concepts/text_splitters/
- OpenAI tokenizer and tiktoken: https://github.com/openai/tiktoken
- Unstructured documentation: https://docs.unstructured.io/
- jq manual: https://jqlang.github.io/jq/manual/

Check these pages for current class names and parameters before you cite them.


---


## Chapter 15: 20 Nov 2026: Simple RAG End to End (Chroma, Retriever, Augmentation, RunnablePassthrough) and the Unstructured PDF Loader

#### 20 Nov 2026: Simple RAG End to End (Chroma, Retriever, Augmentation, RunnablePassthrough) and the Unstructured PDF Loader

**Lesson date:** 20 Nov 2026 (the LMS index entry; the transcript has no date. Confirm against the LMS header.)
**LMS recording:** 35 (transcript 147,850 characters, read to the end)
**Follows:** notes/2026-11-15-tokenization-loaders-and-code-markdown-token-splitters.md (recording 34)
**Covers:** setting up the Colab environment; a JSON and a PDF source; loading and chunking; `extend` vs `append`; building a Chroma vector store with the `hnsw:space` setting; the persist directory; retriever configuration; the augmentation prompt; the `RunnablePassthrough` bridge; and the start of the multimodal section (unstructured PDF loader with `hi_res`, image and table extraction, and title-based chunking).

> **Legend.** ⚠️ **GAP** marks an important topic the class did not cover. **Correction or clarification** marks a statement that is wrong or too loose.
> **Transcript note:** the transcript mishears some names. "Gemini 3.8 Flash" is most likely a Gemini Flash model name (the instructor's exact model is unclear). Check the Colab notebook for the exact model.

---

#### 1. The simple RAG pipeline in one picture

```mermaid
flowchart TB
    subgraph Indexing: build the knowledge base once
    A[JSON + PDF sources] --> B[Load: JSON loader, PDF loader]
    B --> C[Chunk: 3000 characters, 300 overlap]
    C --> D[Embed with text-embedding-3-small]
    D --> E[(Chroma collection, persisted)]
    end
    subgraph Retrieval and generation: every question
    Q[User question] --> R[Similarity retriever, k = 5]
    E --> R
    Q --> P[RunnablePassthrough keeps the question]
    R --> F[Format retrieved context]
    F --> T[Augmentation prompt: system rules + context + question]
    P --> T
    T --> L[Chat model, GPT-4o mini]
    L --> O[Answer]
    end
```

The instructor's point: the indexing part is built once, and the question-answer part runs for every query. Augmentation is the step that stops the model from answering from general knowledge.

---

#### 2. Setup in Colab

- Install LangChain, LangChain community, LangChain OpenAI, Chroma, a text-splitter package, `gdown` (to download from Google Drive), and `pypdf`.
- Pin versions. The instructor said the newest releases of LangChain, OpenAI and Chroma did not work together in the week of the class, so he hardcoded versions for the course. Use the pinned versions in the course requirements file.
- Use the OpenAI key from a Colab secret or an environment variable. Do not write it into a cell.

**Correction or clarification (key handling).** The class pasted the key into the notebook. For a shared notebook, store the key in Colab's secrets panel or an environment variable and never commit it. The earlier 19 Dec note has the grep check for `Google-key prefix`-style keys; the same caution applies to OpenAI keys (`sk-`).

**Correction or clarification (key error).** The instructor said that after repeated use an OpenAI key can start failing, and that a new key fixes it without new payment. Check the error message first. A wrong key, extra spaces, or an expired project key each have different fixes.

⚠️ **GAP: dependency pinning.** The class did not show the exact versions. Record them in a `requirements.txt` next to the notebook, so the next session starts from the same setup.

---

#### 3. Sources

The class used two sources:
- A JSON file of Wikipedia-style entries. Each object has an `id`, a `title` and a list of `paragraphs`.
- Four PDFs: the Transformer paper ("Attention Is All You Need"), a CNN paper, a ResNet paper, and a Vision Transformer paper.

Sources come in a zip file that the notebook downloads with `gdown`.

---

#### 4. JSON loading

The JSON loader was called with:
- `jq_schema='.'`, which selects the whole content. The instructor said the dot "brings all the content".
- `text_content=False`, so the JSON structure is kept and not turned into plain text.
- `json_lines=True`, so each JSON object (the part between the curly braces) stays a separate document.

Each document has `page_content` (the paragraphs joined) and `metadata` (the `id`, `title`, and `source`).

The class then converted each entry into a LangChain `Document` by hand. It loaded each JSON object with `json.loads`, built `page_content` from the paragraphs, and stored `id`, `title` and `source` in `metadata`.

**Correction or clarification (`json.loads` on loaded documents).** The class described `json.loads` as converting a JSON string into a dictionary. That is correct for a string. If the loader already gives you parsed content, you do not need `json.loads` a second time. Check the type of each value before you parse it.

**Correction or clarification (why build `Document` by hand).** A student asked why not pass the list of paragraphs directly. The instructor's answer was that `Document.page_content` must be one string, and the paragraphs were a list. The fix is to join them into one string and keep the rest in `metadata`. This is the right reason. Note that `Document` accepts only `page_content` as text; any extra fields belong in `metadata`.

**Correction or clarification (metadata is not mandatory but should be kept).** The instructor said metadata is "a good practice" and not compulsory. For citations, debugging and filtering, keep the source, title and page. Treat it as required in any production system.

---

#### 5. PDF loading and chunking

The class wrote a function `create_simple_chunks(file_path, chunk_size, chunk_overlap)`:
1. Loads the PDF with the PDF loader.
2. Splits it with `RecursiveCharacterTextSplitter` (chunk size 3,000, overlap 300).
3. Returns the list of chunks.

It then looped over the four PDF paths with `glob("*.pdf")` and used `extend` to add each file's chunks to one list.

**Correction or clarification (chunk size rule).** The instructor said 300 is "10% of the chunk size". That is correct (300 of 3,000), and it is a common starting point, not a rule. Test with your own documents.

#### 5.1 `extend` vs `append`

- `append(x)` adds `x` as one item. If `x` is a list, you get a list inside a list.
- `extend(x)` adds each item of `x` separately.

Because the function returns a list of chunks, `extend` keeps the result as one flat list. This is what LangChain expects.

**Correction or clarification (`extend` is correct here).** The class was right. The class did not chunk the JSON entries, because they are short. That is a judgement, not a rule. Chunk any entry that is longer than the chunk size.

---

#### 6. Combining sources

The JSON documents and the PDF chunks are combined into one list called `total_docs`. This is the only input to the indexing step.

**Correction or clarification (one list is not required by Chroma).** The instructor said you "cannot pass two different things into RAG for indexing". Chroma can take several collections, or add documents in several calls. One list is a simplicity choice, not a requirement.

---

#### 7. Building the Chroma store

```python
vectorstore = Chroma.from_documents(
    documents=total_docs,
    embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
    collection_name="my_db",
    collection_metadata={"hnsw:space": "cosine"},
    persist_directory="chroma-db",
)
```

What each argument does:
- `documents`: the list to embed and store.
- `embedding`: the model used for both documents and queries.
- `collection_name`: the name of the collection (a logical table).
- `collection_metadata={"hnsw:space": "cosine"}`: chooses the distance used for the index. The class noted that cosine is the common choice; Euclidean and dot product are also possible.
- `persist_directory`: where the database is written to disk.

The class described HNSW as "hierarchical navigable small world", which is the right expansion. HNSW is the approximate nearest-neighbour index that Chroma uses to find close vectors quickly.

**Correction or clarification (what HNSW does).** HNSW is an approximate search. It can miss the exact nearest vector for speed. The class said the index is "an indexing algorithm" and did not say it is approximate. Say "approximate nearest neighbour" in interviews.

**Correction or clarification (creating the store runs embeddings).** `from_documents` calls the embedding model for every chunk. Each run costs money and time. The class said this is a one-time step, which is right for a fixed set of documents. Persist the store and reload it, rather than recreating it on each run.

**Correction or clarification (Chroma as "more robust" than FAISS).** The instructor said Chroma is more robust than FAISS. FAISS is a search library, and Chroma is a database with persistence, metadata and collections. The two serve different needs. Do not say one is always better.

#### 7.1 Persist directory and re-runs

- On Colab, the directory is temporary. It is wiped when the runtime is reset.
- The instructor said that creating the database again adds the documents again, and that repeated creation can produce duplicate hits.

**Correction or clarification (duplicates).** The class said running creation twice "adds" and "duplicates" the records. Whether it duplicates depends on the call. `from_documents` on an existing collection can add the same chunks again. Use stable IDs and `upsert` (or the store's update call) so re-runs do not duplicate.

**Correction or clarification (`add` vs `upsert`).** The class said `add` creates new records and `upsert` updates existing ones. That is the general idea. Check the current Chroma docs: adding an ID that already exists may raise an error in recent versions, and `upsert` replaces the record with that ID.

⚠️ **GAP: stable chunk IDs.** The class did not show how to give each chunk a stable ID (for example, a hash of the source and chunk index). Without it, re-indexing cannot update one record safely. This is needed before the project runs twice.

⚠️ **GAP: deleting and resetting collections.** The instructor mentioned deleting a collection and resetting the whole client, but did not run the code. Study the Chroma client's delete and reset calls and their effect on a shared store.

---

#### 8. Loading the store and making a retriever

```python
vectorstore = Chroma(
    persist_directory="chroma-db",
    embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
    collection_name="my_db",
)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})
```

- `search_type="similarity"`: rank by the distance set on the collection (cosine here).
- `k=5`: return the five best chunks.

The class noted that this step only configures the retriever. Nothing is retrieved until a question is asked.

**Correction or clarification (`k` is not a filter on score).** Top-k returns k results even if all are weak. The class did not raise this. Add a score threshold or a fallback answer before using RAG in production. (Also covered in the 14 Nov note.)

---

#### 9. Augmentation prompt

The class wrote a chat prompt template. Its system instruction said:
- Answer using only the retrieved context.
- If the answer is not in the context, say "I'm sorry, but I don't know".
- Do not invent information.
- Write in clear, simple language.

Placeholders: `{context}` (the formatted retrieved chunks) and `{question}`.

**Correction or clarification (prompting does not stop all hallucination).** The instructor said the prompt "solves" the problem of answers from outside the source. The prompt makes the model less likely to use general knowledge, but it does not guarantee it. Test with questions the source cannot answer.

---

#### 10. The chain and `RunnablePassthrough`

The chain was built with LCEL:

```python
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
```

What happens:
1. The question goes to two branches: the retriever (which returns chunks), and `RunnablePassthrough()` (which returns the question unchanged).
2. The chunks are formatted into one string.
3. The prompt receives `context` and `question`.
4. The chat model answers. The string parser returns plain text.

The class described `RunnablePassthrough` as "a temporary memory" and said "the query is lost" after the retriever. Both statements need correcting.

**Correction or clarification (`RunnablePassthrough` is not memory).** `RunnablePassthrough` passes its input on unchanged. It does not store anything. The question is not lost: it goes into the dictionary branch in parallel with the retriever. Without it, the prompt would receive only the retrieved context, because the retriever returns documents, not the original question.

**Correction or clarification (adding variables to a chain).** The instructor said you "cannot add a variable in a chain". That is wrong. LCEL lets you add values with `RunnableLambda`, `RunnablePassthrough.assign`, or a dictionary branch. Use those, not a plain Python variable outside the chain.

**Correction or clarification (where the LLM gets the question).** The class said the LLM gets only the context and the prompt. In this chain, the prompt template receives both the context and the question, and the LLM receives the filled prompt. The model never gets the question on its own.

⚠️ **GAP: testing retrieval separately from generation.** The class tested questions only through the full chain. Test `retriever.invoke(question)` on its own to see which chunks come back, before you judge the answer.

#### 10.1 Test results shown in class

- A question about machine learning for a non-technical reader was answered in simple language from the sources.
- A question about transformers in Hindi, Telugu and Bengali produced "I'm sorry, but I don't know". The instructor said this shows the prompt rule working, because the source did not cover that request.
- Before the augmentation prompt was added, a recipe question (vegetarian biryani) returned a web-style answer that was not in the documents. The instructor called this hallucination.

**Correction or clarification (what the biryani answer was).** The instructor said the answer came from "generic web data". The model answered from its training data, not a live web search. Say "general knowledge" or "training data". (Also covered in the 14 Nov note.)

---

#### 11. Multimodal RAG preview

The class introduced two types:
- **Simple RAG**: text only.
- **Multimodal RAG**: a PDF with text, images (charts and figures) and tables.

The method for multimodal RAG: convert images and tables into text (a summary or caption), then embed everything as text. The instructor's example: a chart of fires per year, where a question asks for the number of fires in 2015. A summary of the chart or table makes that number retrievable.

**Correction or clarification (summaries are not the only option).** The instructor said images and tables must be turned into text. Other methods embed images directly with a multimodal embedding model, or keep the table as structured data and query it. The summary method is the one shown here, and it is a practical choice, not the only one.

---

#### 12. Unstructured PDF loader

The class used `UnstructuredPDFLoader` with:
- `strategy="hi_res"`: the layout is parsed at high resolution, so reading order is closer to the human order.
- `extract_images_in_pdf=True` with an image output folder: images are saved as files.
- `infer_table_structure=True`: tables keep their rows and columns.
- `mode="elements"`: each element (title, text, table, image) is a separate item with a `category`.
- `chunking_strategy="by_title"`: chunks start at section titles.
- `max_characters=4000`: a hard upper limit per chunk.
- `combine_text_under_n_chars=2000`: small neighbouring chunks are merged.

The class counted the results: five text sections (by title) and two tables. The images were saved separately. Filtering on `category == "Table"` gave the two tables.

**Correction or clarification (`max_characters` and the combine setting).** The instructor described `max_characters` as "the maximum length allowed" and the combine setting as "combine smaller chunks". Both are correct. The combine setting is a soft target: a small chunk is merged with the next one when the result stays under the limit.

**Correction or clarification (no splitter needed).** The instructor said a text splitter is not needed when `by_title` chunking is used. That is right for the sections the loader can see. If a section is much longer than `max_characters`, the loader splits it, and you can still use a splitter on the output for extra control.

**Correction or clarification (`hi_res` is not GPU-only).** The instructor said to switch Colab to a GPU to make installation faster. The GPU helps the layout models. It is not required for this small PDF.

⚠️ **GAP: table summaries.** The class separated the tables but did not summarise them. The summary step, the image step, and the combining step were left for the next session.

⚠️ **GAP: Tesseract and Poppler.** The class installed Tesseract (OCR) and a utility package. It did not explain that OCR and PDF rendering need system packages, which an `apt` step or the Colab system installs provide. Note this for your own machine.

⚠️ **GAP: duplication check.** A student asked whether table text is duplicated when the table is also inside a text chunk. The instructor said the separation was for summarising, not for the index. The question is valid: check that a table is indexed once, as a summary or as a table, not both.

---

#### 13. Concept summary

1. Indexing: load, chunk (3,000 with 300 overlap), embed with `text-embedding-3-small`, persist in Chroma with cosine.
2. Retrieval: similarity retriever with `k=5`. Nothing is retrieved until a question is asked.
3. Augmentation: a prompt that asks the model to answer only from context and to say "I don't know" otherwise.
4. Chain: `RunnablePassthrough` keeps the question for the prompt. It does not store memory.
5. `extend` keeps a flat list; `append` nests it.
6. Creating the Chroma store runs the embedding model for every chunk; persist it and reload it.
7. Multimodal RAG turns images and tables into text summaries before indexing.
8. The unstructured PDF loader with `hi_res`, `infer_table_structure` and `by_title` gives sections and tables in one pass.

---

#### 14. Self-test

1. What does the indexing pipeline do, and when do you run it?
2. What does `k=5` do, and does it filter on score?
3. Why does `extend` suit the list of chunks, and what would `append` produce?
4. What does `hnsw:space` set, and what are the options?
5. What is the persist directory for, and what happens on Colab when the runtime resets?
6. Why does the chain need `RunnablePassthrough` for the question?
7. What does the augmentation prompt tell the model to do when the context does not answer?
8. Why turn a chart or table into a summary before indexing?
9. What does `by_title` chunking do, and when do you still need a text splitter?
10. What is HNSW, and why is it called approximate?

**Answer key**

1. Load, chunk, embed and store the sources in a vector database. Run it once, and again when the sources change.
2. It returns the five best matches. It does not filter on score, so weak matches can still come back.
3. `extend` adds each chunk to one flat list. `append` adds the whole list as one item, which nests the lists.
4. The distance used for the index (cosine, Euclidean, or inner product).
5. It stores the database on disk so you do not re-embed. On Colab, the disk is temporary, so the database is lost when the runtime resets.
6. The retriever returns documents, not the question. `RunnablePassthrough` passes the original question into the prompt in parallel.
7. Say "I don't know" and do not add facts that are not in the context.
8. The retriever works on text. A summary lets a question about a chart or table match a chunk.
9. It starts a new chunk at each section title, up to the maximum length. Add a splitter if a section is too long for your model.
10. A way to find near neighbours quickly by building a layered graph. It is approximate because it can miss the true nearest vector to gain speed.

---

#### 15. Hands-on exercises

**Exercise 1: Rebuild the store (30 minutes).** Build the Chroma store from your own PDF. Persist it, restart the runtime, and load it again without re-embedding.
- Pass: the loaded store answers a question without calling the embedding model on the documents.

**Exercise 2: Retrieval only (20 minutes).** Call `retriever.invoke` with three questions: one answered by the source, one partly answered, and one not answered.
- Pass: you can say which chunks came back and whether they were relevant.

**Exercise 3: Augmentation test (20 minutes).** Remove the augmentation instruction, ask the same three questions, and compare the answers.
- Pass: you can show the difference the prompt makes.

**Exercise 4: Stable IDs (30 minutes).** Give each chunk an ID made from its source name and chunk number. Re-run the indexing with `upsert`.
- Pass: running the step twice does not change the record count.

**Exercise 5: Unstructured PDF (40 minutes).** Load a PDF with `UnstructuredPDFLoader` using `hi_res` and `by_title`. Count the elements by category.
- Pass: you can say how many titles, texts, tables and images the file has.

---

#### 16. Source gaps and open questions

- The class date is 20 Nov from the LMS index. The transcript has no date.
- The class said table and image handling would continue the next day. Check recording 36 for that.
- The model name the instructor said (Gemini "3.8 Flash") is a transcription issue. Check the notebook.
- The Drive folder with the sources and the notebook copy should be checked.

---

#### 17. Coverage checklist

- [x] Recording 35 transcript read to the end.
- [x] Colab setup and version pinning.
- [x] JSON and PDF sources, JSON loader, manual `Document` building.
- [x] Chunking and `extend` vs `append`.
- [x] Chroma store, `hnsw:space`, persist directory, re-run risk.
- [x] Retriever configuration and `k`.
- [x] Augmentation prompt.
- [x] `RunnablePassthrough` and the chain (with corrections).
- [x] Multimodal preview and unstructured PDF loader (`hi_res`, `by_title`).
- [x] Gaps: key handling, pinning, stable IDs, collection delete, retrieval-only tests, table summaries, system packages, duplication check.
- [ ] Date to confirm.
- [ ] Notebook and Drive folder to check.

#### 18. References

- LangChain Chroma integration: https://python.langchain.com/docs/integrations/vectorstores/chroma/
- Chroma distance functions and HNSW settings: https://docs.trychroma.com/
- LangChain LCEL and RunnablePassthrough: https://python.langchain.com/docs/concepts/lcel/
- Unstructured PDF partitioning and chunking: https://docs.unstructured.io/

Check these pages for current class names and parameters before you cite them.


---


## Chapter 16: 21 Nov 2026: Multimodal RAG Pre-processing (Tables, Images, Summaries) and the Multi-Vector Retriever

#### 21 Nov 2026: Multimodal RAG Pre-processing (Tables, Images, Summaries) and the Multi-Vector Retriever

**Lesson date:** 21 Nov 2026 (inferred from the LMS index; the transcript has no date, so confirm against the LMS header)
**LMS recording:** 36 (transcript read to the end)
**Follows:** notes/2026-11-20-simple-rag-end-to-end-chroma-and-runnable-passthrough.md (recording 35)
**Covers:** table handling (HTML to Markdown), image extraction and Base64 encoding, LLM summaries for tables, text and images, the two-store design (Chroma for summaries, Redis for raw content), the multi-vector retriever, rendering images back from Base64, and separating retrieved results into text, tables and images.

> **Legend.** ⚠️ **GAP** marks an important topic this lesson did not cover. **Correction or clarification** marks a statement in the lesson that is wrong or too loose.
> **Transcript note:** the Colab notebook is the source of truth for names and parameters. The auto-generated transcript mis-hears some words (for example, "Base64 URL" where it means a Base64 string). Check names in the notebook.

---

#### 1. Where this lesson sits in the pipeline

This lesson is still the indexing side of multimodal RAG. Every element is turned into text-searchable form and stored. The augmentation and generation steps come later.

```mermaid
flowchart LR
    S[PDF: text, tables, images] --> U[Unstructured loader: elements]
    U --> T[Text chunks]
    U --> TB[Tables: HTML in metadata]
    U --> I[Images saved to figures folder]
    TB --> TM[Tables converted to Markdown]
    T --> SUMT[LLM summary: text]
    TM --> SUMTB[LLM summary: tables]
    I --> B64[Base64 encode]
    B64 --> SUMI[Vision LLM summary: images]
    SUMT --> VS[(Chroma: summaries + IDs)]
    SUMTB --> VS
    SUMI --> VS
    T --> DS[(Redis: raw content by ID)]
    TM --> DS
    B64 --> DS
```

The LLM is used in this pipeline as a tool that writes summaries for the retriever. It is not yet the generation step of RAG, which produces the final answer for the user.

---

#### 2. Tables: HTML to Markdown

The unstructured loader keeps each table's structure as HTML in the element metadata (`text_as_html`). The text field of the same element is a flat string. The pipeline works in three steps:
1. Split the elements by category. `Table` elements form one group and everything else (text) forms another.
2. Convert each table's HTML into Markdown with a helper function.
3. Keep both the original table and the Markdown version.

In this lesson's example the loader produced five text chunks and two tables.

**Correction or clarification (categories).** The lesson called the non-table elements "composite elements". The element category (`Title`, `NarrativeText`, `Table`, `Image` and so on) is what separates tables from text. Filter on the category, not on a chunk's shape.

⚠️ **GAP: checking converted tables.** The lesson did not check the Markdown output against the source. Merged cells and multi-line cells often lose their layout in Markdown. Check at least one complex table by eye.

---

#### 3. Images: extraction and why we summarise them

The loader saves the images as files in a `figures` folder. The pipeline lists them and filters to image files. In the example there were five image files.

A raw image cannot be searched with a text-embedding model, so the pipeline makes a text summary of each image and searches on that. A summary of a bar chart contains words such as "bar chart", "acres burned", and the years shown, and those are the words a user's question is likely to use.

**Correction or clarification (summary versus direct embedding).** The lesson said that embedding images directly is "not the right approach". That is a design choice, not a rule. Multimodal embedding models that place images and text in one vector space exist, and they cost more. The summary approach works with ordinary text embedding models. In an interview, present both options and say why you chose one.

⚠️ **GAP: multimodal embedding models.** The lesson did not show one of these models or compare its cost and quality with the summary approach.

---

#### 4. Passing an image to a vision model

The steps are:
1. Open the image file in binary mode.
2. Read the bytes.
3. Encode the bytes as Base64 text.
4. Send the Base64 text with the prompt as an image input to a vision-capable chat model.

A local file path does not help the model. The model cannot see the notebook's folder, so the image has to travel inside the request.

**Correction or clarification (Base64).** Base64 is a way of writing bytes as plain text, using 64 safe characters. It does not lose information, and the encoded text is about one-third larger than the original file. The lesson described Base64 as "changing the data type". The more useful description is that the bytes are re-expressed as text so they can sit inside a JSON request.

⚠️ **GAP: MIME type in the request.** A vision request normally says what kind of image it is (for example `image/jpeg`) alongside the Base64 data, usually as a data URL such as `data:image/jpeg;base64,...`. The lesson did not show the MIME part. Without it, the model may fail to read the image.

⚠️ **GAP: image size and cost.** Large images cost more input tokens. The lesson did not resize images before sending. Resize to a sensible width for the summary, and keep the original file for display.

**Correction or clarification (OCR).** The lesson said OCR only extracts text, while a vision summary describes what the image shows. That is right. OCR returns the words in an image, but it does not describe a chart's trend.

---

#### 5. Summaries: the prompts and the chains

#### 5.1 Text and table summaries

The summary prompt asks the model to write a summary that is useful for search, not for a reader. The chain is a prompt, then a chat model, then a string output parser. The lesson ran the chain over all items with `.batch(...)` and `max_concurrency=5`.

The lesson's counts were five text summaries and two table summaries.

**Correction or clarification (batch concurrency).** `max_concurrency=5` limits how many model calls run at the same time. It protects rate limits and speeds up the run. It does not change the quality of the summaries.

#### 5.2 Image summaries

A helper function takes the Base64 string and the prompt, builds a LangChain `HumanMessage` with a text part and an image part, and calls the chat model. A loop runs the helper over every image file and keeps two lists:
- `image_base64_list`: the original images in Base64.
- `image_summaries`: the summary text for each image.

The lesson used a bar chart of acres burned and fires per year as an example. A question about one year could match the summary, and the original image could then be shown to the user.

**Correction or clarification (example values).** The numbers quoted in the example are not checked here. Do not reuse them. Check any figure against the source image.

⚠️ **GAP: summary quality checks.** The lesson did not score the summaries against the images. Check a sample by hand, especially numbers and axis labels, because a model can misread them.

---

#### 6. Why two stores: Chroma for summaries, Redis for raw content

The lesson built a **multi-vector retriever**. It uses two stores:
- The **vector store** (Chroma) holds the summaries and their embeddings. Similarity search runs here.
- The **document store** (Redis) holds the raw content: the original text, the table (as Markdown or HTML), and the Base64 image.
- A shared ID links them. Each summary carries the ID in its metadata, and the same ID is the key of the raw item in Redis.

Search runs on the summaries, and the retriever returns the raw content.

```mermaid
sequenceDiagram
    participant U as User question
    participant C as Chroma (summaries)
    participant R as Redis (raw content)
    participant L as Chat model
    U->>C: similarity search on summaries
    C-->>U: matching summary records with doc_id
    U->>R: fetch raw items by doc_id
    R-->>U: raw text, table, or Base64 image
    U->>L: raw context for the answer (generation step, later)
```

The lesson's point is that this split is one design option. Everything can live in Chroma, or everything can live in Redis. The lesson used the split because Redis is a more natural place for raw binary content than a vector database.

**Correction or clarification (Chroma and images).** The lesson said Chroma "cannot handle raw images". Chroma is built around text, embeddings and metadata. Large binary blobs are better kept in a key-value or document store. The point is about fit, not about Chroma being unable to store the data.

**Correction or clarification (Redis and embeddings).** The lesson said Redis can also store embeddings. Some Redis editions include vector search. The code in this lesson uses Redis only as a key-value document store, and that is the role to remember.

⚠️ **GAP: Redis persistence and security.** The lesson ran Redis on localhost, on the default port 6379, with no password. Do not expose that setup to a network. If the data must survive a restart, configure persistence.

⚠️ **GAP: retrieval and generation are separate steps.** Retrieval returns raw items. The final answer needs an augmentation prompt that puts those items into the model's context, then a generation call. That is the next lesson.

---

#### 7. Building the multi-vector retriever

The notebook does the following, in order:
1. Create a Redis client and a Redis store (the document store).
2. Create the Chroma store (the vector store), with the cosine setting for its collection.
3. Generate a UUID for each raw item, so each summary can point to its raw item.
4. Make a summary document for each summary. Its metadata holds the UUID.
5. Add the summary documents to Chroma.
6. Add the raw items to Redis with `mset`, using the UUID as the key and the raw item as the value.
7. Create the `MultiVectorRetriever` from the vector store, the document store and the ID key.

**Correction or clarification (`zip` and `mset`).** `zip` pairs each ID with its raw item, and `mset` writes many key-value pairs in one call. The pairing is what makes the retriever's lookup work.

**Correction or clarification (the ID link).** The ID is the only link between the two stores. The retriever reads the ID from the summary's metadata (the `id_key`), then looks up the raw item by that ID. The ID must be the same in both places, so keep the ID logic in one function.

⚠️ **GAP: re-indexing.** Each run generates new UUIDs, so running the notebook twice stores two copies of every item. Use stable IDs (for example, a hash of the source file and the element's position), and check for existing IDs before adding. The 20 Nov note covers the same issue for simple RAG.

---

#### 8. Testing the retriever

The test asked a question about wildfire trends and acres burned. The retriever returned four documents, two of them images. The number of results depends on the limit set in the test, and the lesson set it to five.

The lesson passed `k` in the invoke call for testing. It said the cleaner approach is to set the number of results on the retriever itself, through its search arguments, which was the approach from the earlier session.

To display an image, the helper decodes the Base64 string back to bytes in memory with `BytesIO` and opens the bytes with Pillow. Nothing is written to disk. `BytesIO` is an in-memory byte buffer. It is not a cache.

**Correction or clarification (what the user sees).** The retriever returns raw items to the application. The application decides how to show them. A Base64 string is not something a user can read, so show the decoded image, and show text and tables in readable form.

---

#### 9. Separating retrieved results: text, tables, images

After retrieval, each item is text, a table or an image. The lesson separates them in two steps:
1. Check whether a string is a valid image. The check uses a regular expression for Base64 characters, then decodes the string and checks the image type.
2. Put images in one list and everything else in another.

**Correction or clarification (how to detect an image).** A regular expression on Base64 characters is not enough, because ordinary text can look like Base64. Decoding the bytes and checking the file signature is more reliable. A JPEG starts with the bytes `FF D8 FF` and a PNG starts with `89 50 4E 47`. The most reliable option is to record the type when you index the item.

⚠️ **GAP: storing the type.** Store `type: image | table | text` in the metadata at indexing time. Then the separation step reads a field, and no guessing is needed at retrieval time.

---

#### 10. Concept summary

1. Multimodal RAG turns each element into a text summary, and it embeds the summaries.
2. Tables come out of the loader as HTML in metadata. Convert them to Markdown before summarising.
3. Images are read as bytes, encoded as Base64, and sent with a prompt to a vision-capable chat model.
4. Summaries go to the vector store. Raw items go to the document store. A shared ID links them.
5. The multi-vector retriever searches the summaries and returns the raw items.
6. Before generation, separate the results into text, tables and images.
7. The LLM in this pipeline is a summariser. The final answer comes later.

---

#### 11. Self-test

1. Why does the loader store a table as HTML, and what should you do before summarising it?
2. Why can't you send an image path to the model, or embed the image file directly with a text model?
3. What does Base64 do to image bytes, and what does a vision request need beyond the Base64 data?
4. What should a summary prompt for retrieval ask for?
5. What does `max_concurrency=5` control in `.batch`?
6. Which store holds the summaries, and which holds the raw content?
7. What links a summary to its raw content?
8. Why keep raw images out of the vector store?
9. What is a more reliable way to detect an image than a pattern on Base64 characters?
10. What two steps remain before the final answer?

**Answer key**

1. It keeps rows and columns in a structured form. Convert it to Markdown (or another readable form) so the summary and the display are clear.
2. A remote model cannot read a local path. A text embedding model cannot take image bytes as input.
3. It writes the bytes as ASCII text, about one-third larger. The request also needs the image's MIME type (for example, `image/jpeg`).
4. The item's content in simple, precise language, with a one-line description and no filler words.
5. The number of model calls that can run at the same time.
6. Chroma holds the summaries and their embeddings. Redis holds the raw content.
7. The shared ID, stored in the summary's metadata and used as the key of the raw item.
8. Chroma is built for text, embeddings and metadata, not large binary objects.
9. Decode the bytes and check the file signature, or store the type in metadata at indexing time.
10. Augmentation (building the prompt from the retrieved raw items) and generation (the final answer from the chat model).

---

#### 12. Hands-on exercises

**Exercise 1: Table check (20 minutes).** Convert one table from HTML to Markdown. Compare the Markdown with the table in the PDF.
- Pass: every row and column is present, or you can list what is missing.

**Exercise 2: Image encoding (20 minutes).** Encode one image to Base64, decode it, and display it.
- Pass: the decoded image matches the original file.

**Exercise 3: Summary check (30 minutes).** Summarise one image. Check the summary against the image by hand, including every number.
- Pass: you can list each error in the summary.

**Exercise 4: Two stores (30 minutes).** Build the multi-vector retriever for one table and one image. Query Chroma, then fetch the raw item from Redis by the ID in the summary's metadata.
- Pass: the ID from the metadata returns the matching raw item.

**Exercise 5: Type metadata (20 minutes).** Store a `type` field in each summary's metadata. Filter the retrieved results by type.
- Pass: the image list and the text list are built from the metadata, not from pattern checks.

---

#### 13. Source gaps and open questions

- The lesson date is inferred. Confirm it in the LMS.
- The lesson said the code would be uploaded later with comments. Check Drive for the final version.
- The Redis setup steps were shared as a Drive file. Check that copy.
- The Chroma collection is named `mmr` in the transcript. Check the name in the notebook, because the spelling is hard to trust in the transcript.
- The augmentation and generation steps are left for the next lesson.

---

#### 14. Coverage checklist

- [x] Recording 36 transcript read to the end.
- [x] Table handling (HTML to Markdown), with the category correction.
- [x] Image extraction and Base64 encoding, with the MIME and cost gaps.
- [x] Text, table and image summaries, with the batch and LLM-as-tool notes.
- [x] Two-store design, multi-vector retriever and IDs.
- [x] Display helper and retrieval test.
- [x] Separation of results by type, with the detection correction.
- [x] Gaps: multimodal embeddings, MIME type, image size and cost, summary checks, Redis security, stable IDs, storing type metadata.
- [ ] Lesson date to confirm in the LMS.
- [ ] Notebook, Drive copy and Redis setup file to check.


---


## Chapter 17: 27 Nov 2026: Multimodal RAG Chain (Augmentation and Generation) and Retrieval Evaluation Metrics

#### 27 Nov 2026: Multimodal RAG Chain (Augmentation and Generation) and Retrieval Evaluation Metrics

**Lesson date:** 27 Nov 2026 (from the LMS index; confirm against the LMS header)
**LMS recording:** 37 (transcript read to the end; 131,580 characters)
**Follows:** notes/2026-11-21-multimodal-rag-tables-images-summaries-and-multi-vector-retriever.md (recording 36)
**Covers:** the multimodal RAG chain (item getter, runnable lambda, augmentation prompt, retrieval chain, final chain), how retrieved text and images reach the model, a demo of student projects, then the three retrieval metrics (contextual precision, recall and relevancy). The generator metrics and the RAGAS and DeepEval code were deferred to the next lesson (28 Nov).

> **Legend.** ⚠️ **GAP** marks an important topic this lesson did not cover or left open. **Correction or clarification** marks a statement in the lesson that is wrong or too loose.

---

#### 1. The whole multimodal RAG flow in one picture

Recording 36 built the indexing side. This lesson builds the query side and connects both.

```mermaid
flowchart LR
    Q[User question] --> IG1[Item getter: input]
    IG1 --> MV[Multi-vector retriever]
    MV --> CH[(Chroma: summary match)]
    CH --> RD[(Redis: raw items by ID)]
    RD --> SP[Split into text and images]
    SP --> AUG[Augmentation: build multimodal prompt]
    Q --> AUG
    AUG --> LLM[Chat model]
    LLM --> OUT[String output parser]
    OUT --> ANS[Answer]
```

Retrieval finds matching items. Augmentation puts them into one prompt with the question. Generation is the model call that writes the answer. The lesson names these three steps, and this note keeps the same order.

---

#### 2. Item getter

An item getter pulls one key out of a dictionary. In the chain, the question is one key and the retrieved context is another key. The chain passes a dictionary between steps, and each step picks the value it needs.

Example: a dictionary holding the question under `input` and the context under `context`. An item getter for `input` returns the question only.

**Correction or clarification (wording).** The lesson presented the item getter as the way "to extract a value from a dictionary". It is the standard `itemgetter` helper from Python's `operator` module, used as a LangChain step. It returns one value and passes nothing else along.

---

#### 3. Runnable pass-through and runnable lambda

Two helpers do the plumbing:
- **RunnablePassthrough** holds a value and passes it on unchanged. It is used so the user's question survives a step that does not need it, such as the retriever.
- **RunnableLambda** wraps an ordinary Python function so it can sit inside a chain. A chain cannot call a plain function directly, so the function is wrapped first.

**Correction or clarification (pass-through).** RunnablePassthrough is not a memory. It forwards its input as it is. Chat history needs a separate mechanism, as covered in the chatbot lessons.

```mermaid
sequenceDiagram
    participant Ch as Chain input
    participant PT as RunnablePassthrough
    participant RT as Retriever step
    participant FN as RunnableLambda (prompt function)
    participant M as Chat model
    Ch->>PT: question
    PT->>RT: question
    RT-->>FN: question + retrieved text and images
    FN-->>M: multimodal human message
    M-->>Ch: answer text (string output parser)
```

---

#### 4. The multimodal prompt function

The prompt function takes the dictionary and builds the message the model receives:
1. Join the text and table content into one text block.
2. Create an empty message list.
3. Add each image, as Base64 inside an image part, to the message list.
4. Add the text block and the question.
5. Add a system-style instruction. The lesson's instruction asks the model to act as an analyst who explains only what the provided text, data, tables and visuals contain, and not to invent anything.

The result is one human message with mixed parts (text and images). That message goes to the chat model.

**Correction or clarification (instructions and the model).** The instruction in the prompt is not a guarantee. A model can still add facts. A better approach is to tell the model to say so when the context does not contain the answer, and to check the output against the retrieved sources.

⚠️ **GAP: how the image part is written.** The lesson did not show the exact message format. A vision request needs the image's MIME type with the Base64 data (see the 21 Nov note, section 4).

---

#### 5. Retrieval chain and final chain

Two chains are built and joined:
- **Retrieval chain:** takes the question, sends it to the multi-vector retriever, then runs the split function from recording 36. Its output is a dictionary with text, tables and images separated.
- **Final chain:** a pass-through that assigns `context` from the retrieval chain, then passes the dictionary to the prompt function, then to the chat model, then to the string output parser.

The chains are created first and called later. Creating them does not run any model call.

**Correction or clarification (the chain runs on invoke).** Building a chain does not call the model. Calls happen on `invoke` or `batch`. The lesson said this in passing. It matters for cost, because a cell that only builds chains costs nothing.

---

#### 6. Testing the chain: what worked, what did not

The demo asked questions about the wildfire PDF.
- A question about the data returned an answer that cited the matching figures.
- A question unrelated to the document got the reply that the question was not related to the provided data. The retrieval step still attached images to that reply.

The lesson called the attached images a flaw in the design, not in the retriever. The split function does not check whether an image is relevant. It only checks whether the item is Base64 with an image signature. So any image in the top results goes to the prompt, even when it does not match the question.

⚠️ **GAP: relevance filtering before generation.** This is the main gap in the lesson, and the lesson admitted it. Fix it with three steps:
1. Sort the retrieved items by similarity score.
2. Keep items above a threshold, or keep the top K.
3. Drop the images and tables from the prompt when no kept item needs them.

**Correction or clarification (similarity is not relevance).** A similarity score says how close two embeddings are. It does not say whether an item answers the question. The filter in step 2 uses the score as a proxy, so the threshold must be tested against real questions.

---

#### 7. Similarity scores, top K and thresholds

The lesson's worked example had five chunks with scores such as 0.23, 0.40, 0.65, 0.68 and 0.57. The retriever orders them by score, then keeps the top K. A threshold removes any item below a set score.

The lesson suggested that a score above about 0.5 or 0.6 might be a good sign. That is a starting point only. A threshold is a project choice, set from a test set of questions with known answers.

**Correction or clarification (lower score).** One line in the lesson said "lower similarity score means..." and then described closeness. For cosine similarity a higher score means closer. A lower distance means closer. Check which measure the vector store returns before setting a threshold.

⚠️ **GAP: calibrating the threshold.** The lesson did not show how to pick the number. Build a small set of questions, record which chunks should match, then choose the threshold that keeps the right chunks.

---

#### 8. Why the lesson said "not a complete project yet"

The lesson said multimodal RAG takes weeks, not hours, because each step (loading, summarising, storing, retrieving, filtering, augmenting, generating, evaluating) can fail in its own way. Start with simple RAG on one or two short PDFs. Then move to the multimodal version. The lesson also advised against large PDFs because they cost tokens and time in Colab.

⚠️ **GAP: cost and runtime.** The lesson said free Colab runs out of memory and GPU time quickly. Track the number of model calls per run. Indexing calls the model once per summary, and each query costs at least one embedding call and one chat call.

---

#### 9. Retrieval evaluation metrics: the checkpoints

RAG has three steps: retrieval, augmentation and generation. Evaluation happens at the retrieval output and at the generation output. The indexing pipeline (load, chunk, embed, store) is not evaluated in this sense.

- **Checkpoint 1: retrieval.** Did the right chunks come back, in the right order, with enough information?
- **Checkpoint 2: generation.** Is the answer faithful to the context and relevant to the question?

Augmentation is treated as a pass-through: it only reshapes what retrieval gave.

```mermaid
flowchart LR
    I[Indexing pipeline: load, chunk, embed, store] --> R[Retrieval]
    R --> E1{Checkpoint 1: retrieval metrics}
    E1 --> A[Augmentation]
    A --> G[Generation]
    G --> E2{Checkpoint 2: generation metrics}
```

The lesson said each checkpoint has its own metrics. The retrieval metrics are the subject of this note. The generation metrics were deferred to 28 Nov.

---

#### 10. The three retrieval metrics

The retrieval metrics are contextual precision, contextual recall and contextual relevancy. The lesson said some books call them retrieval precision, retrieval recall and retrieval relevancy. Those names mean the same thing here.

Each metric needs labelled data, which is a question with its expected answer (the ground truth). The ground truth and the threshold are set by the developer, with the client, before deployment. They are testing measures, not user-facing ones.

| Metric | Question it answers | Formula used in the lesson |
|---|---|---|
| Contextual precision | Are the relevant chunks ranked above the irrelevant ones? | Sum over K of (relevant count up to K divided by K) times the relevance of chunk K, divided by the total number of relevant chunks |
| Contextual recall | Did the retrieved chunks contain the facts the expected answer needs? | Expected-answer statements supported by the retrieved context, divided by all statements in the expected answer |
| Contextual relevancy | How much of the retrieved content is relevant to the question? | Relevant statements in the retrieved context, divided by all statements in the retrieved context |

#### 10.1 Contextual precision

**Concept.** The retriever returns a ranked list. Precision rewards putting relevant chunks near the top.

**Worked example in the lesson.** Five chunks were retrieved for the question "Who is PM Modi?". Chunks 1 and 3 answer the question. The others are about other facts. Relevance per position is 1, 0, 1, 0, 0.
- Position 1: relevant, so the term is (1 out of 1) times 1 = 1.
- Position 2: not relevant, so the term is 0.
- Position 3: relevant, and two relevant chunks have appeared by then, so the term is (2 out of 3) times 1 = 0.667.
- Positions 4 and 5: not relevant, so the term is 0.
- Sum of terms = 1.667. Total relevant chunks = 2. Contextual precision = 1.667 divided by 2 = 0.833.

**Correction or clarification (rounding).** The lesson gave the result as 0.835. Dividing 1.667 by 2 gives 0.833. The difference is rounding, but in an interview write 0.833.

**Correction or clarification (order).** The lesson said that precision only checks order. Precision checks whether relevant items appear before irrelevant ones. It does not check whether all relevant items are present (that is recall) or whether they answer the question well (that is relevancy).

#### 10.2 Contextual recall

**Concept.** Recall asks whether the retrieved context contains what the expected answer needs. It is measured per statement in the expected answer.

**Worked example in the lesson.** The expected answer has two statements. One is supported by the retrieved chunks and the other is not. Recall = 1 out of 2 = 0.5.

**Correction or clarification (denominator).** The lesson described recall as "correct attributable statements divided by total chunks". The denominator is the number of statements in the expected answer, not the number of chunks. The lesson later corrected this in its examples, and the formula above is the one to use.

**Correction or clarification (splitting statements).** The lesson split the expected answer into statements at full stops. That is a simplification. Evaluation libraries usually use a language model to split and judge statements. Use full stops for a quick check, and use an LLM judge when you need a reliable score.

#### 10.3 Contextual relevancy

**Concept.** Relevancy asks whether the retrieved content is relevant to the question, statement by statement. It does not care about order.

**Worked example in the lesson.** The retrieved context had five statements. Three were relevant to the question "What is RAG?". Two were not (one about vector databases in general, one about another architecture). Relevancy = 3 out of 5 = 0.6.

**Correction or clarification (the question sets relevance).** A statement can be true and still be irrelevant. The lesson's example was "Ravi works in HR" for a question about Ravi's salary. The statement is factual, but it does not answer the question. Judge relevance against the question, not against the facts.

#### 10.4 How the three differ

- **Precision:** the order of relevant chunks.
- **Recall:** whether the needed information was retrieved at all.
- **Relevancy:** how much of what was retrieved is about the question.

The lesson used a recipe example. Recall asks whether all the ingredients for the dish are present. Relevancy asks how many of them the dish needs. Precision asks whether the ingredients are placed in the order they will be used.

**Correction or clarification (similarity and context).** The lesson said that the similarity score decides which chunks become context. The score ranks chunks, and the retriever (with top K or a threshold) decides which chunks become context. Context is the set that goes to the model. Keep these separate in an interview.

⚠️ **GAP: ground-truth data.** Every retrieval metric needs a question set with expected answers. The lesson did not show how to build one. Start with 20 to 30 questions, each with the expected answer and the chunk that should be retrieved.

---

#### 11. Concept summary

1. The query side is retrieval, then splitting, then augmentation, then generation.
2. Item getter and runnable helpers move values through the chain. Runnable lambda wraps a Python function.
3. The augmentation prompt is one multimodal human message: text, tables and images together.
4. Image splitting does not check relevance. Add filtering by score or top K before generation.
5. Retrieval metrics: precision (order), recall (coverage of the expected answer), relevancy (share of retrieved content that is about the question).
6. Metrics are developer tests against a ground truth set by the team, before deployment.
7. Generation metrics come next.

---

#### 12. Self-test

1. What does an item getter return from a dictionary?
2. What is the difference between RunnablePassthrough and RunnableLambda?
3. What does the augmentation prompt contain for an image?
4. Why did irrelevant images appear in the answer, and what would fix it?
5. What does a higher cosine similarity mean?
6. Given relevance per position 1, 0, 1, 0, 0, what is contextual precision?
7. What is the denominator of contextual recall?
8. A chunk is factual but does not answer the question. Does it lower relevancy?
9. Name the checkpoint at which retrieval metrics are applied.
10. Who sets the ground truth and the threshold?

**Answer key**

1. The value stored under the key it is asked for.
2. RunnablePassthrough forwards its input unchanged. RunnableLambda wraps a Python function so that it can run in the chain.
3. The image as Base64 inside an image part, with its MIME type, placed in the same human message as the text.
4. The split step only checks whether an item is an image, not whether it is relevant. Add filtering by similarity score, top K or threshold, and drop images when none of the kept items needs them.
5. The two vectors are closer in direction.
6. (1 divided by 1, times 1) + (0) + ((2 divided by 3) times 1) + 0 + 0 = 1.667, divided by 2 relevant chunks = 0.833.
7. The number of statements in the expected answer.
8. Yes. Relevancy is judged against the question, so a true but off-topic statement counts as not relevant.
9. Checkpoint 1, on the retrieved output, before augmentation and generation.
10. The developer, with the client or the organisation, before deployment.

---

#### 13. Hands-on exercises

**Exercise 1: Chain trace (30 minutes).** Run the final chain with one relevant question and one unrelated question. Print the number of images passed to the prompt in each case.
- Pass: you can point to the step that decides which images are passed.

**Exercise 2: Score filter (30 minutes).** Print the similarity score of each retrieved item. Add a threshold and check which items remain.
- Pass: the unrelated question returns no image.

**Exercise 3: Precision by hand (20 minutes).** Take five retrieved chunks with relevance labels 0, 1, 1, 0, 1. Compute contextual precision by the formula.
- Pass: your answer matches the formula result, to three decimal places.

**Exercise 4: Recall and relevancy (30 minutes).** Write an expected answer with three statements. Mark which statements the retrieved chunks support, and which retrieved statements are about the question.
- Pass: recall and relevancy are each a count divided by the correct denominator.

**Exercise 5: Small ground truth (60 minutes).** Write 10 questions for one PDF, each with its expected answer and the chunk that should be retrieved.
- Pass: you can run retrieval on the 10 questions and report which ones failed.

---

#### 14. Source gaps and open questions

- The lesson date is from the LMS index. Confirm it.
- The project demos (email composer, content summariser with a Pydantic schema, and an AI writer) were shown in this session. Those demos are not written up here.
- The student question about news returning unrelated images is covered in section 6.
- The lesson promised a Word document with worked examples for the three metrics. Check Drive for that file.
- The generation metrics (faithfulness, answer relevancy, hallucination) and the RAGAS and DeepEval code are for 28 Nov. See the next note.

---

#### 15. Coverage checklist

- [x] Recording 37 transcript read to the end.
- [x] Multimodal chain: item getter, runnable helpers, prompt function, retrieval chain, final chain.
- [x] Test results, and the image-splitting gap.
- [x] Similarity scores, top K, thresholds, with the cosine-direction correction.
- [x] Retrieval checkpoints and the three retrieval metrics, with the rounding and denominator corrections.
- [x] Gaps: relevance filtering, threshold calibration, ground truth, cost and runtime.
- [ ] Lesson date to confirm in the LMS.
- [ ] Drive Word document with worked examples to check.


---


## Chapter 18: 28 Nov 2026: Generator Metrics (Answer Relevancy, Faithfulness, Hallucination, G-Eval) and a DeepEval Evaluation Walkthrough

#### 28 Nov 2026: Generator Metrics (Answer Relevancy, Faithfulness, Hallucination, G-Eval) and a DeepEval Evaluation Walkthrough

**Lesson date:** 28 Nov 2026 (from the LMS index; confirm against the LMS header)
**LMS recording:** 38 (transcript read to the end; 137,456 characters)
**Follows:** notes/2026-11-27-multimodal-rag-chain-and-retrieval-evaluation-metrics.md (recording 37, retrieval metrics)
**Covers:** the generator metrics (answer relevancy, faithfulness, hallucination, and custom LLM-as-judge with G-Eval), a DeepEval walkthrough on a small RAG built on a 10-record CSV, the retrieval metrics applied with DeepEval, and a method for testing metrics with deliberately wrong outputs.

> **Legend.** ⚠️ **GAP** marks an important topic this lesson did not cover or left open. **Correction or clarification** marks a statement in the lesson that is wrong or too loose.

---

#### 1. Where generator metrics sit

The RAG pipeline has three steps, and checkpoint 2 sits after generation.

```mermaid
flowchart LR
    Q[Question] --> R[Retrieval]
    R --> C1{Checkpoint 1: contextual precision, recall, relevancy}
    C1 --> A[Augmentation: prompt with context]
    A --> G[Generation: chat model answer]
    G --> C2{Checkpoint 2: answer relevancy, faithfulness, hallucination, custom judge}
```

Generator metrics ask a different question from retrieval metrics. Retrieval asks whether the right context came back. Generation asks whether the answer uses that context faithfully and answers the question.

All of these are developer-side tests, run before deployment against a test set. The lesson said they are not run for every user query after release. Periodic review after release is a separate process.

---

#### 2. Answer relevancy

**Concept.** Answer relevancy asks whether the generated answer addresses the question. It is not about whether the answer is true.

The lesson described two ways to score it.

#### 2.1 LLM-based

A judge model reads the question and the answer, splits the answer into statements, and marks each statement as relevant or not. The score is relevant statements divided by all statements.

Example from the lesson: two statements about RAG, both relevant. Score = 2 out of 2 = 1.

**Correction or clarification (judge and answerer).** The lesson said "the LLM judges its own answers". That happens only when the judge and the answering model are the same. A stronger or different model as judge is the usual setup, and the lesson recommended it for that reason.

#### 2.2 Similarity-based (reverse question)

The answer is turned into questions, and each generated question is compared with the original question by cosine similarity. The score is the average of those similarities.

```mermaid
sequenceDiagram
    participant Q as Original question
    participant A as Generated answer
    participant G as Model (generate questions)
    participant E as Embedding model
    A->>G: write questions this answer would respond to
    G-->>E: generated questions (one per statement or group)
    Q->>E: embed original question
    E-->>E: cosine similarity between each generated question and the original
    E-->>Q: average similarity = answer relevancy score
```

The lesson's example: the question "What is machine learning?" and an answer about ML that yielded three generated questions. The average similarity was about 0.72.

**Correction or clarification (score form).** The lesson described answer relevancy in two ways: a share of relevant statements, and an average cosine similarity of generated questions. Those are two methods. Name which one a library uses before quoting a number.

**Correction or clarification (the interview answer).** Answer relevancy does not measure truth. An answer can be false and still relevant. Faithfulness and hallucination cover truth against the context.

⚠️ **GAP: which method DeepEval and RAGAS use.** The lesson did not confirm which formula each library implements. Read the library's documentation before quoting the formula in an interview.

---

#### 3. Faithfulness

**Concept.** Faithfulness asks whether each claim in the answer can be found in the retrieved context.

**Formula used in the lesson.** Truthful claims divided by total claims, where a claim is "truthful" when the retrieved context supports it.

**Worked example in the lesson.** Three generated claims were checked. All three appeared in the retrieved context, so faithfulness = 3 out of 3 = 1.

**Key point from the lesson.** Faithfulness does not check whether the context is correct. If the knowledge base says something wrong and the answer repeats it, faithfulness is 1. The fault then sits in the indexing pipeline, not in the generator.

```mermaid
flowchart LR
    CTX[Retrieved context] --> CHECK{Is each claim in the context?}
    ANS[Generated answer] --> CHECK
    CHECK -->|yes| F[Counts as truthful]
    CHECK -->|no| U[Counts as unsupported]
    F --> S[Faithfulness = truthful / total claims]
    U --> S
```

**Correction or clarification (the word "truthful").** In the formula, "truthful" means supported by the context. It does not mean true in the world. The lesson said this as well, but the formula line used the word "truthful" without that qualifier.

**Correction or clarification (textbook example).** The lesson compared faithfulness with a student copying a wrong sentence from a textbook. That is a fair picture of faithfulness, but it describes a generator that is faithful and wrong. The fix is in the knowledge base.

---

#### 4. Hallucination

**Concept.** Hallucination asks whether the answer contradicts the context. A contradiction is stronger than "not in the context".

**Formula used in the lesson.** Number of contradicted contexts divided by total contexts. A score of 0 is the target.

**Worked example in the lesson.** Three context chunks about AI. The answer repeated two of them in a way that contradicted the context, and matched one. Result: 2 contradictions out of 3 contexts, so hallucination = 2 out of 3.

**Key point.** A hallucination score of 0 with a faithfulness score of 1 is the ideal pair, as the lesson said.

**Correction or clarification (contradiction and absence).** Unsupported statements are not always contradictions. Faithfulness counts a statement as unsupported when it is missing from the context. Hallucination counts only statements that conflict with the context. A statement can lower faithfulness without raising hallucination.

**Correction or clarification (hallucination definition).** The lesson said hallucination is "generating something other than what it is supposed to be". The clearer definition is that the answer conflicts with the source. An off-topic answer (the lesson's example about an unrelated person) is an answer-relevancy failure first, and a hallucination only if it contradicts the context.

---

#### 5. Custom LLM-as-judge with G-Eval

**Concept.** A judge model scores the answer against criteria you write in plain language. This is useful when the standard metrics do not measure what you care about, such as tone or a medical assistant that should not give direct prescriptions.

**How the method works.**
1. Write the evaluation criteria in natural language (for example, "the answer should be polite, should not prescribe medicine, should recommend a doctor").
2. The framework turns the criteria into evaluation steps.
3. The judge model follows the steps (chain of thought) against the test case fields.
4. The judge returns a score and a reason. A threshold decides pass or fail.

```mermaid
sequenceDiagram
    participant D as Developer
    participant F as G-Eval (DeepEval)
    participant J as Judge model
    participant T as Test case (input, actual output, expected output, context)
    D->>F: criteria in plain language
    F->>J: build evaluation steps from criteria
    T->>J: fields to judge
    J-->>F: step-by-step reasoning and score
    F-->>D: score, reason, pass or fail against threshold
```

**Lesson example.** A polite medical-assistant bot. A response that said "go and ask a medical shop" failed the medical-assistant criterion. A response that gave a suggestion and asked the user to see a doctor passed.

**Correction or clarification (judge model).** The lesson used a larger model as the judge and a smaller one as the RAG model. The judge's choice affects the score. Pin the judge's version and temperature so the same test gives the same score across runs.

⚠️ **GAP: judge reliability.** The lesson did not measure how often the judge agrees with a human reviewer. Score 20 to 30 answers by hand, and compare with the judge before you trust it.

---

#### 6. The small RAG used for the walkthrough

- **Data:** a CSV with 10 records (ID, title, content) about topics such as machine learning, natural language processing, photosynthesis and quantum mechanics.
- **Documents:** each row becomes a LangChain `Document`. The text is `page_content`, and the ID and title go in `metadata`. A DataFrame cannot be passed to LangChain directly.
- **Vector store:** Chroma with cosine similarity, in a persistent directory.
- **Retriever:** `similarity_score_threshold` with a threshold of 0.3 and `k = 3`. Chunks below 0.3 are dropped first, and then the top three are kept.
- **Augmentation:** a prompt that tells the model to answer from the retrieved pieces only.
- **Chain:** a dictionary with the context (formatted by a RunnableLambda that joins the page content) and the question, then the prompt, the chat model and the string output parser. The final chain uses `RunnablePassthrough.assign` to keep the retrieved context and the answer together.

**Correction or clarification (threshold convention).** `similarity_score_threshold` in LangChain expects a relevance score where higher means closer. Chroma's cosine distance is lower for closer items. Confirm which convention your version uses before you set 0.3, because the two conventions give opposite results.

**Correction or clarification (threshold and k).** The lesson said that top three and threshold work together, with the threshold applied first. That is the intended behaviour for this retriever type. Check the output: with a threshold of 0.3, the test query returned one item, not three, which shows the threshold removing results.

**Lesson result.** With the threshold, the question "What is AI?" returned one document. Without the threshold, the same question returned more. The lesson said the augmentation step had not run yet, so this was a retrieval-only comparison.

⚠️ **GAP: the dataset is too small.** Ten records cannot show how the metrics behave on real questions. Use at least 30 to 50 questions with expected answers before you trust the scores.

---

#### 7. DeepEval: the test case

DeepEval checks a RAG system through test cases. An `LLMTestCase` holds the fields the metrics read:
- `input`: the question.
- `actual_output`: the generated answer.
- `expected_output`: the ground truth answer, written by the developer.
- `retrieval_context`: the chunks the retriever returned.
- `context` (optional): the reference material for the judge.

The lesson used the same test case shape for all metrics. Only the metric class changed.

```mermaid
flowchart LR
    TC[LLMTestCase: input, actual_output, expected_output, retrieval_context] --> M1[ContextualPrecisionMetric]
    TC --> M2[ContextualRecallMetric]
    TC --> M3[ContextualRelevancyMetric]
    TC --> M4[AnswerRelevancyMetric]
    TC --> M5[FaithfulnessMetric]
    TC --> M6[HallucinationMetric]
    TC --> M7[GEval custom criteria]
```

**Parameters used in the lesson.** `threshold=0.5` (the minimum passing score), `model` (the judge model, for example a GPT-4o mini class model), `include_reason=True` (the judge returns the reason), and `verbose_mode=True` (prints the steps).

**Correction or clarification (`threshold` is not an accuracy).** A threshold is a pass or fail line on the metric's score. It is not a target accuracy for the system. Set it from your test data.

⚠️ **GAP: the lesson did not show `evaluate` output format.** The results include a score, a pass or fail result and a reason per metric. Store these in a table, so the scores can be compared across versions.

---

#### 8. Testing metrics with deliberately wrong inputs

The lesson's main teaching method was to force a bad input and check that the metric catches it. This is a sound way to test a metric, because a good generator rarely gives a bad answer on its own.

| Test | Forced input | Expected result |
|---|---|---|
| Contextual precision | Put an off-topic chunk first | Score drops below 1 |
| Contextual recall | Add context that does not cover the expected answer | Score drops |
| Contextual relevancy | Add off-topic statements to the context | Score drops |
| Faithfulness | Answer with a claim not in the context | Score drops |
| Hallucination | Answer that contradicts the context | Score rises above 0 |
| Answer relevancy | Answer about an unrelated topic | Score drops |

The lesson's examples: a precision score of 0.58 when an irrelevant chunk was placed first. A recall score of 0.5 from a test case that added off-topic context. A relevancy score of 83 percent with three added statements, against a score of 1 with the original context.

**Correction or clarification (what a forced test shows).** A forced input shows whether a metric responds to a known failure. It does not show how often the real system fails. Use real failures, collected from test runs, for that.

**Correction or clarification (the "same test case" trap).** The lesson combined two test cases in one call during one demo, and the average hid which case failed. Run each test case on its own when you compare.

---

#### 9. Retrieval metrics: the notes from this lesson

The lesson repeated the three retrieval metrics from recording 37, with DeepEval code:
- **Contextual precision.** Order of relevant chunks. Score falls when an irrelevant chunk sits above a relevant one.
- **Contextual recall.** Coverage of the expected answer. Score falls when a fact in the expected answer is not in the context.
- **Contextual relevancy.** Share of retrieved statements that are about the question.

**Correction or clarification (recall in the examples).** In one example the lesson said recall was 0.5 for a test case in which the forced context was about "NVIDIA chips", and then mentioned that the second test case "would have given the wrong one". Recall measures coverage of the expected answer, not whether the added context is wrong. A wrong statement added to the context lowers relevancy and precision more than recall.

---

#### 10. Concept summary

1. Retrieval metrics (checkpoint 1) judge the context. Generator metrics (checkpoint 2) judge the answer.
2. Answer relevancy: does the answer address the question?
3. Faithfulness: is each claim in the context?
4. Hallucination: does the answer contradict the context?
5. G-Eval: a judge model scores against your own criteria.
6. Faithfulness can be 1 when the knowledge base is wrong. Check the indexing pipeline when that happens.
7. Force bad inputs to test a metric before trusting it.

---

#### 11. Self-test

1. What is the difference between answer relevancy and faithfulness?
2. An answer is faithful to the context, but the context is wrong. What is the faithfulness score, and where is the fault?
3. What does a hallucination score of 0 mean?
4. Name two ways answer relevancy can be computed.
5. When is G-Eval the right choice over a standard metric?
6. Why use a stronger model as the judge?
7. What does the threshold do in a DeepEval metric?
8. Why test metrics with forced bad inputs?
9. Which retrieval metric checks the order of chunks?
10. Which retrieval metric checks whether the expected answer is covered?

**Answer key**

1. Answer relevancy asks whether the answer addresses the question. Faithfulness asks whether the answer's claims appear in the context.
2. 1 (the claims match the context). The fault is in the knowledge base or indexing pipeline.
3. The answer does not contradict the retrieved context.
4. The share of relevant statements, or the average cosine similarity between questions generated from the answer and the original question.
5. When the standard metrics do not measure what you need, such as tone, policy or a domain rule.
6. So the judge is not grading its own answers and can apply the criteria more carefully. Pin its version too.
7. It is the pass or fail line on the metric's score.
8. A good generator rarely gives a bad answer, so the metric must be shown to catch known failures.
9. Contextual precision.
10. Contextual recall.

---

#### 12. Hands-on exercises

**Exercise 1: Metric matrix (30 minutes).** Build the 10-record RAG. Run six questions and record the six metric scores for each answer in a table.
- Pass: the table has 6 rows and 6 score columns, each with a reason.

**Exercise 2: Forced failure (40 minutes).** For one question, force each failure type from section 8. Confirm each metric drops for its own failure type.
- Pass: each forced test moves the expected metric, and no other metric moves much.

**Exercise 3: Judge check (40 minutes).** Write one G-Eval criterion (for example, "answers must be concise and cite a source"). Score 10 answers with the judge and by hand.
- Pass: you can list where the judge and your scores disagree.

**Exercise 4: Threshold (30 minutes).** Print the similarity score for each retrieved chunk, then try thresholds of 0.2, 0.3 and 0.5 on the same question.
- Pass: you can state which threshold keeps the right chunk and drops the wrong one.

**Exercise 5: Real test set (90 minutes).** Write 30 questions with expected answers for your own PDF. Run the pipeline and record the metrics for each question.
- Pass: you can point to the three questions that score lowest and say why.

---

#### 13. Source gaps and open questions

- The lesson date is from the LMS index. Confirm it.
- The lesson's code and the reference PDF were shared in Drive for this date. Check them.
- The lesson mentioned RAGAS as another metrics library, and the synthesizer as a way to make test data. Neither was run here.
- The lesson said some LangChain packages conflicted with LangGraph, and the fix was to uninstall LangGraph for this code. Note the versions used before reusing this code.
- Student project demos were shown in the last 15 minutes (an email composer, a Streamlit deployment, and a text summariser with a length setting). They are not written up here.
- The lesson said the next session covers the remaining metrics and a short coding review, and then transformers and LoRA/QLoRA.

---

#### 14. Coverage checklist

- [x] Recording 38 transcript read to the end.
- [x] Generator metrics: answer relevancy (two methods), faithfulness, hallucination, G-Eval.
- [x] DeepEval test case fields, metric parameters, forced-failure testing.
- [x] RAG walkthrough: documents, Chroma, threshold retriever, augmentation, chain.
- [x] Retrieval metrics recap, with the recall example correction.
- [x] Gaps: metric formulas per library, judge reliability, dataset size, threshold convention, LangGraph conflict, judge versions.
- [ ] Lesson date to confirm in the LMS.
- [ ] Drive code and reference PDF to check.


---


## Chapter 19: 4 Dec 2026: Golden Datasets for Automated RAG Evaluation, Stable Diffusion Basics, and Hugging Face Models

#### 4 Dec 2026: Golden Datasets for Automated RAG Evaluation, Stable Diffusion Basics, and Hugging Face Models

**Lesson date:** 4 Dec 2026 (from the LMS index; confirm against the LMS header)
**LMS recording:** 39 (transcript read to the end; 138,481 characters)
**Follows:** notes/2026-11-28-generator-metrics-deepeval-and-rag-evaluation-code.md (recording 38)
**Covers:** student project demos (text summariser and email composer), the golden dataset as a way to generate test cases automatically with DeepEval's synthesizer, running the whole RAG and metric set over those cases, a concept walk through diffusion models (Stable Diffusion and Flux), and how models are found and loaded from Hugging Face.

> **Legend.** ⚠️ **GAP** marks an important topic this lesson did not cover or left open. **Correction or clarification** marks a statement in the lesson that is wrong or too loose.
> **Transcript note:** the auto-generated transcript mis-hears some product names. "Diffy.ai" is most likely Dify, an open-source LLM app builder. Check before you cite it.

---

#### 1. Student demos

Students showed projects built on the course code. One showed a text summariser and an email tool backed by a database. Another showed an email generator with a downloadable EML file and a text summariser with a length setting, deployed with Streamlit.

The lesson's advice to students was to understand the code they use and to be able to debug it.

⚠️ **GAP: guardrails in student projects.** The lesson did not cover how to check model outputs in a demo app, such as a guardrail on the answer. Treat the demo as a starting point.

---

#### 2. Why we need a golden dataset

Recording 38 used a test case written by hand for each question, with a human-written expected answer (the ground truth). That does not scale. A system that handles production traffic needs many test cases, and writing 10 or 20 by hand is not enough to show that it works.

The **golden dataset** is a set of test cases that is generated automatically from the source documents. Each golden holds:
- an input question,
- an expected output (the reference answer), and
- the context the answer came from.

The name is DeepEval's term. The lesson called each generated test case a golden.

```mermaid
flowchart LR
    DOC[Source documents, as contexts] --> SYN[DeepEval synthesizer: generate goldens from contexts]
    SYN --> G[Golden: input, expected output, context]
    G --> RAG[RAG pipeline: retrieve and generate]
    RAG --> TC[Test case: input, actual output, expected output, retrieval context]
    TC --> M[Metrics: precision, recall, relevancy, faithfulness, answer relevancy]
    M --> D{Pass rate meets the agreed bar?}
    D -->|yes| DEP[Deploy]
    D -->|no| FIX[Fix retrieval or generation, re-run]
```

**Correction or clarification (what the golden is for).** A golden is test data for evaluation. It is not training data and it is not a train-test split. The lesson made this point directly, and it matters in an interview because the term "test data" usually means something different in machine learning.

**Correction or clarification (the pass bar).** The lesson used "98 out of 100 tests must pass" as an example of a deployment bar. The number is set by the team and the client, not a standard. Another project may use a different bar, or a different metric.

---

#### 3. Generating goldens with the synthesizer

The synthesizer is a DeepEval component that uses a language model (GPT-4o mini in the lesson) to write questions and answers from context. The lesson's call was `generate_goldens_from_contexts` with two settings:
- `max_goldens_per_context`: how many questions to create from each context. The lesson used 1.
- `include_expected_output`: asks for a reference answer with each question.

The number of goldens equals the number of contexts times the setting. The lesson's example: 10 contexts with 2 goldens each gives 20 goldens.

The lesson also set a timeout, because generation can run for a long time on a small free runtime.

**Correction or clarification (runtime limits).** The lesson said generation on Colab's free tier handles about three to ten goldens, and that more would crash the session. That depends on the runtime's memory and on the model's rate limits. Do not treat the number as a fixed limit. Keep batches small and save the results after each batch.

**Correction or clarification (cost).** Each golden costs at least one model call, and the RAG run and every metric add more calls. The lesson mentioned cost only briefly. Estimate the number of calls before you run a large batch.

⚠️ **GAP: golden quality review.** A model writes the questions and the expected answers, so the goldens can be wrong. The lesson did not show a review step. Sample 10 goldens, check each answer against its context by hand, and keep a log of the errors you find.

---

#### 4. Running the whole evaluation in one pass

The lesson moved from one-by-one test cases to a loop:
1. For each golden, send its input to the RAG pipeline and record the answer and the retrieved context.
2. Build an `LLMTestCase` with the golden's input, the RAG answer as actual output, the golden's expected output, and the retrieved context.
3. Collect the test cases in a list.
4. Run `evaluate` on the list with the chosen metrics, each with a threshold and a judge model.

The lesson also showed how to print the results. Each test case has a pass or fail result per metric.

**Correction or clarification (what was automated).** The lesson said the golden dataset automates the typing of questions, and then the metric runs stay the same. The metrics are the same ones from recording 38. The new part is the loop and the generated inputs. The metrics do not change.

⚠️ **GAP: evaluation cost in a loop.** Six metrics on 100 test cases can mean several hundred judge calls. The lesson mentioned the time but not the cost. Count the calls before a large run.

⚠️ **GAP: production monitoring.** The lesson said evaluation happens before deployment, and that after release the team re-evaluates now and then (for example, once a quarter). Live monitoring of real queries is a separate practice, and the lesson did not cover it.

---

#### 5. Stable Diffusion: how image generation works

Stable Diffusion and Flux are image generation models. Both take a text prompt and produce an image. The lesson said Flux is generally regarded as stronger and more expensive, and that Stable Diffusion is slightly easier to run.

The process the lesson described:
1. The prompt is encoded as numbers by a text encoder.
2. The model starts from a random noisy representation.
3. A denoising network removes the noise in steps, guided by the prompt.
4. The final image is decoded from that representation.

```mermaid
sequenceDiagram
    participant U as User prompt
    participant E as Text encoder
    participant N as Noise (random start)
    participant D as Denoising steps
    participant V as Image decoder
    U->>E: prompt text
    E-->>D: prompt as numbers
    N->>D: noisy starting representation
    loop each step
        D->>D: remove a little noise, guided by the prompt
    end
    D->>V: cleaned representation
    V-->>U: final image
```

The lesson called this "latent diffusion": the denoising runs on a compressed representation of the image, not on the pixels. That is why it is faster than working on full-size images.

**Correction or clarification (compressed representation).** The lesson described latent diffusion as "a compressed representation of images". That is right in outline. An autoencoder (usually a variational autoencoder, VAE) compresses the image into a latent space, the diffusion runs there, and the decoder turns the result back into pixels.

**Correction or clarification (the denoiser).** The lesson did not name the network that does the denoising. In Stable Diffusion this is usually a U-Net. Name it in an interview.

**Correction or clarification (text output of GPT).** The lesson said the output of a GPT model "is always text", then said that GPT models can generate images. Both can be true for different models. Text-only language models output text. Some multimodal models also output images, using a different mechanism. Do not generalise from one model to all.

**Correction or clarification (speed and quality).** The lesson said Flux is "the ultimate one" and that Stable Diffusion has "issues". That is a judgement from one session. Compare models on your own prompts, with your own quality checks, before you choose.

⚠️ **GAP: licence and gated models.** The lesson mentioned that some models need an access request, and that some are paid. It did not cover the model's licence terms or the rules for commercial use. Read the model card before you use a model in a product.

⚠️ **GAP: safety.** Image generation can produce harmful or copyrighted content. The lesson did not cover safety filters or policy.

---

#### 6. Hugging Face: finding and loading models

Hugging Face is a hub for models, datasets and demos. A model page lists its tasks (text generation, text to image, embeddings and so on), its licence, whether access is gated, and its files.

The lesson's steps:
1. Find the model by task on the Models page.
2. Check the licence, whether access is gated, and the model size (which decides memory needs).
3. Load it with a library. The lesson used the `diffusers` pipeline to load the model and run a prompt.
4. Support libraries used: `accelerate` (speeds up loading and moves the model to the right device) and `hf_transfer` (faster downloads).

Where the model runs depends on how it is loaded:
- **Locally or in Colab:** the model runs on your machine or the notebook's GPU or CPU. You pay for compute (for Colab, through the runtime).
- **Through a Hugging Face inference API:** the model runs on Hugging Face's servers. You send the input and receive the output. A free token is available for limited use.

**Correction or clarification (where the cost sits).** The lesson said that using a free embedding model from Hugging Face costs zero. Free tiers have rate and usage limits, and the lesson's advice that the cost is zero holds only inside those limits.

**Correction or clarification (switching embedding models).** The lesson said that an open-source embedding model needs no OpenAI model to read it, and that the API is now Hugging Face. The important rule is different. Documents and queries must be embedded by the same model. Switching the embedding model means you re-embed every document, rebuild the index, and re-run evaluation. You cannot mix two embedding models in one index.

⚠️ **GAP: GPU and memory.** The lesson showed a large model that did not fit in the free Colab memory, and a CUDA check (`torch.cuda.is_available()`) that returned false on some runtimes. The fix was to restart the runtime with a GPU selected. Record the GPU type and the memory size next to each result.

⚠️ **GAP: keeping tokens out of notebooks.** Hugging Face tokens and API keys should never be pasted into a notebook or committed to a repo, since a shared or committed notebook leaks them. Use Colab's secrets manager or an environment variable. Before you commit, check that no key strings are in the files.

---

#### 7. Concept summary

1. A golden dataset gives you test inputs and reference answers without manual writing.
2. Build test cases by running the RAG on the goldens, then run the metric set in one `evaluate` call.
3. Set the pass bar with the client before you start, and check the goldens by hand.
4. Diffusion models make images by removing noise step by step, guided by a text encoding.
5. Stable Diffusion and Flux both use latent diffusion. Name the denoising network and the decoder in an interview.
6. Hugging Face hosts models. Check the licence and the memory before you load one.
7. Embedding models must match between indexing and querying.

---

#### 8. Self-test

1. What is a golden, and what three fields does it hold?
2. Why is a golden not training data?
3. In DeepEval's synthesizer, what does `max_goldens_per_context` control?
4. What does the test case hold, and how does it differ from a golden?
5. What is the role of the denoising steps in a diffusion model?
6. What does "latent" mean in latent diffusion?
7. What must match between indexing and querying in a RAG system?
8. What should you check on a Hugging Face model page before using it?
9. Why should the Hugging Face token stay out of the notebook?
10. What is the difference between running a model locally and calling its inference API?

**Answer key**

1. A test case generated from a context, holding an input question, an expected output, and the context it came from.
2. It is used only for evaluation. It is not used to train the model.
3. The number of goldens generated from each context.
4. The test case holds the input, the RAG's actual output, the expected output and the retrieval context. The golden holds the question, the expected answer and the source context. The test case is built by running the RAG on a golden.
5. They remove a little noise at each step, guided by the prompt, until the image forms.
6. The diffusion runs on a compressed representation of the image, not on the pixels.
7. The embedding model used for documents and queries.
8. The licence, whether access is gated, the model size and its memory needs, and the tasks it supports.
9. A token in a notebook can be shared or committed by accident. Use a secrets manager or an environment variable.
10. Local runs use your machine or Colab's hardware. The inference API runs the model on the provider's servers, and you send requests and receive outputs.

---

#### 9. Hands-on exercises

**Exercise 1: Golden generation (30 minutes).** Generate 3 goldens from your own PDF's contexts with `max_goldens_per_context=1`. Save them to a CSV.
- Pass: each golden has an input, an expected output and a context.

**Exercise 2: Golden review (30 minutes).** Check each of the 3 goldens against its context by hand. Mark any error.
- Pass: you can name the error type for each mark (wrong fact, question not answered by the context, or vague wording).

**Exercise 3: Batch evaluation (40 minutes).** Run the RAG on the goldens, build test cases and run two metrics with a threshold.
- Pass: each test case shows a pass or fail result per metric, with a reason.

**Exercise 4: Diffusion trace (30 minutes).** Load a small text-to-image model. Generate one image at 10 steps and one at 30 steps from the same prompt and seed.
- Pass: you can describe the visible difference between the two images.

**Exercise 5: Model card reading (20 minutes).** Pick one Hugging Face model. Write down its licence, gate status, size and tasks.
- Pass: you can say whether the model fits your memory and your use.

---

#### 10. Source gaps and open questions

- The lesson date is from the LMS index. Confirm it.
- The lesson said the code would be walked through again the next day, and the Stable Diffusion code was run in class. Check the code in Drive.
- The lesson said transformers code and Hugging Face token use would come next week. Those are in the next recordings.
- The lesson mentioned a no-code RAG tool (transcribed as "Diffy.ai", probably Dify; verify the name), MCP and guardrails as later topics.
- The lesson said fine-tuning comes after transformers coding and before agentic AI. It did not give details.

---

#### 11. Coverage checklist

- [x] Recording 39 transcript read to the end.
- [x] Student demos, with the guardrail gap.
- [x] Golden dataset, synthesizer settings, batch evaluation loop, pass bar.
- [x] Stable Diffusion concept, latent diffusion, with the denoiser and VAE corrections.
- [x] Hugging Face models, tasks, licences, local versus API, embedding-model rule.
- [x] Gaps: golden review, evaluation cost, production monitoring, licence and safety, GPU and memory, token handling.
- [ ] Lesson date to confirm in the LMS.
- [ ] Drive code (Stable Diffusion and golden dataset) to check.


---


## Chapter 20: 5 Dec 2026: Stable Diffusion Code Review, Language Modelling Objectives, and the Path from RNN to Transformer

#### 5 Dec 2026: Stable Diffusion Code Review, Language Modelling Objectives, and the Path from RNN to Transformer

**Lesson date:** 5 Dec 2026 (from the LMS index; confirm against the LMS header)
**LMS recording:** 40 (In-depth Technical Review of Stable Diffusion and Transformers; transcript read to the end, 135,016 characters)
**Follows:** notes/2026-12-04-golden-datasets-synthetic-test-cases-and-stable-diffusion-basics.md (recording 39)
**Covers:** how the Stable Diffusion code is structured (diffusers, transformers, accelerate, hf_transfer, pipeline loading), Hugging Face access tokens and model cards, autoregressive versus autoencoding language modelling, the history from RNN and LSTM to attention and then the transformer, the encoder and decoder blocks, positional encoding, multi-head attention, cross-attention, transfer learning and fine-tuning.

> **Legend.** ⚠️ **GAP** marks an important topic this lesson did not cover or left open. **Correction or clarification** marks a statement in the lesson that is wrong, loose, or needs a qualifier.
> **Transcript note:** the auto-generated transcript mis-hears some names. Check spellings against the paper titles.

---

#### 1. The Stable Diffusion code, read line by line

The lesson re-read the code from recording 39. It had three parts.

**Installs.** The notebook installs `diffusers` and `transformers` (Hugging Face libraries), `accelerate`, and `hf_transfer`.
- `diffusers` supplies the diffusion pipeline: the noise schedule, the denoising loop, and image generation.
- `transformers` supplies the text encoder that turns the prompt into numbers.
- `accelerate` helps with memory and device placement.
- `hf_transfer` speeds up downloads from the Hugging Face Hub.

**Load the pipeline.** The key line is `DiffusionPipeline.from_pretrained(model_id, use_safetensors=True)`. It finds the model on the Hub, downloads it, loads its components into memory, and returns a ready pipeline. `use_safetensors=True` asks the loader to read weights stored in the safetensors format.

**Run it.** The pipeline is moved to the GPU with `.to("cuda")`, then called with a text prompt. The lesson's reply to a question about `.to("cuda")`: it tells the model to run on the GPU instead of the CPU.

```mermaid
flowchart TD
    A[pip install diffusers transformers accelerate hf_transfer] --> B[DiffusionPipeline.from_pretrained model_id use_safetensors=True]
    B --> C[Hub: download model files]
    C --> D[Load components: text encoder, scheduler, denoiser, decoder]
    D --> E[pipeline.to cuda]
    E --> F[pipeline prompt: encode text, denoise, decode image]
    F --> G[Image returned]
```

**Correction or clarification (what accelerate does).** In recording 39 the lesson described `accelerate` as just for faster downloads. In this lesson it was described as memory optimisation and CPU or GPU offloading. The second description is the accurate one. `hf_transfer` is the library that speeds up downloads. Keep the two apart in an interview.

**Correction or clarification (diffusers and transformers are libraries, not models).** The lesson said so, and it is right. Each model is downloaded separately from the Hub. The libraries define how to load and run it.

⚠️ **GAP: the denoiser architecture.** The lesson did not say which network does the denoising in the model it loaded. In Stable Diffusion this is usually a U-Net, and in newer models it can be a transformer. Check the model card.

⚠️ **GAP: the scheduler.** The lesson mentioned noise scheduling but did not explain the scheduler, which sets how much noise is removed at each step. Changing the scheduler changes the output and the speed.

---

#### 2. Hugging Face: model pages, access tokens, and inference

The lesson showed how to pick a model on the Hub:
1. Start at the Models page and filter by task (for example, text to image).
2. Check the licence, the reviews, and whether access is gated.
3. Read the model card. The card shows the base model, the architecture, the file sizes, and the version history.
4. Check the backend code if the model is open source.

A model can be fine-tuned from a base model. The lesson compared a community model with the base model it was built from, to show how a user can add functionality on top.

Two ways to use a model:
- **Download and run locally** (or in Colab). The model's weights are on your machine, and the cost is your compute.
- **Call it through an inference API.** The model runs on Hugging Face's servers, and you send requests and receive outputs. An access token is needed. The lesson said the free token covers small tasks, and a paid tier exists.

```mermaid
sequenceDiagram
    participant You
    participant Hub as Hugging Face Hub
    participant Local as Local or Colab runtime
    participant API as Inference API
    You->>Hub: find model by task, check licence and card
    alt Run locally
        Hub->>Local: download weights
        You->>Local: prompt
        Local-->>You: output (your compute)
    else Call the API
        You->>API: prompt with access token
        API-->>You: output (provider's compute)
    end
```

**Correction or clarification (the access token).** The lesson said the Hugging Face token is free. The free tier has rate and usage limits, so "free" holds only for small tasks. This is the same point as in recording 39.

⚠️ **GAP: token handling.** The lesson did not show where to keep the access token. Use an environment variable or a secrets manager, and never paste it into a notebook you may share or commit.

⚠️ **GAP: licence checks.** The lesson said to check whether a model is gated or paid. It did not explain commercial-use licences (for example, a model that is free for research but not for production). Read the licence before use.

---

#### 3. Language modelling objectives: autoregressive versus autoencoding

A **model** captures a relationship between inputs and outputs, so that it can predict an outcome for a new input. A **language model** captures the sequential relationship between words and sentences. An **LLM** is a language model trained on a very large corpus.

The lesson named three architecture families for language models: RNN, LSTM, and transformer. RNN and LSTM still have uses where data is small.

Two training objectives:

| | Autoregressive | Autoencoding |
|---|---|---|
| Task | predict the next token from the previous tokens | reconstruct masked or corrupted tokens from both sides |
| Direction | unidirectional (left to right) | bidirectional |
| Masking | future tokens hidden | some tokens replaced by a mask token |
| Typical models | GPT family, most LLMs | BERT, RoBERTa, ALBERT |
| Typical uses | text generation, chat, code generation | classification, fill-in-the-blank, extraction |

```mermaid
sequenceDiagram
    participant AR as Autoregressive (GPT)
    participant AE as Autoencoding (BERT)
    Note over AR: "I am learning ..."
    AR->>AR: see "I" -> predict "am"
    AR->>AR: see "I am" -> predict "learning"
    AR->>AR: future tokens hidden at each step
    Note over AE: "I am [MASK] modeling"
    AE->>AE: read left context and right context
    AE->>AE: predict [MASK] = "learning"
```

The lesson used two analogies: an autoregressive model is a storyteller who makes things up word by word and cannot look ahead, and an autoencoding model is a detective who looks at the clues on both sides of a gap.

**Correction or clarification (autocomplete and email correction).** The lesson said that keyboard autocomplete, spelling correction, and email drafting are all autoregressive. Autocomplete and drafting are autoregressive. Spelling correction and the filling of gaps are closer to the masked (autoencoding) style, so the split is not clean. Treat the lesson's claim as an approximation.

**Correction or clarification (the mask in autoregressive models).** The lesson described the mask on the full sentence as a way to hide future tokens. In a decoder-only model, the mask is a causal (triangular) attention mask applied during training and generation. It is not a special token inserted into the input.

**Correction or clarification ("hardly use BERT").** The lesson said BERT-type models are hardly used now. They are still common for classification, search embeddings, and extraction, where a small encoder is cheaper than a large generator. The lesson's point that generative LLMs dominate is correct for chat and generation.

⚠️ **GAP: the BERT training objective.** The lesson described masked prediction but did not name the second BERT objective (next sentence prediction) or the masking percentage (15 percent in the original BERT). Name them if asked.

---

#### 4. History: from RNN to attention to the transformer

The lesson followed one thread: each step fixed a limit of the step before it.

```mermaid
flowchart LR
    A[ANN and n-gram models] --> B[RNN: sequential, fading memory]
    B --> C[LSTM: gates, longer memory, still sequential]
    C --> D[Seq2seq encoder-decoder 2014: one fixed context vector]
    D --> E[Bahdanau attention 2014/2015: decoder looks at all encoder states]
    E --> F[Self-attention: each token attends to all tokens]
    F --> G[Transformer 2017: attention only, parallel, positional encoding]
    G --> H[Pre-training then fine-tuning 2018]
```

**Problems the lesson identified:**
- **RNN and LSTM:** one token at a time. Long inputs lose information (the "fading memory" problem). The lesson's analogy: a message passed through a chain of people (the game of Chinese whispers) changes as it goes.
- **Plain encoder-decoder (seq2seq):** the encoder compresses the whole input into one fixed-length context vector. Long inputs lose information. Stacking more RNN layers helped a little but did not remove the sequential bottleneck.
- **Bahdanau attention:** the decoder receives all encoder hidden states and computes a weight for each, so it can focus on the relevant input words at each step. This removed the single-vector bottleneck, but the encoder RNNs still ran one step at a time.
- **Transformer:** removes recurrence entirely. Every token is processed in parallel, and attention relates every token to every other token.

**Correction or clarification (paper date).** The lesson said the Bahdanau paper was from 2015. The paper "Neural Machine Translation by Jointly Learning to Align and Translate" first appeared on arXiv in 2014 and was published at ICLR 2015. Cite it as 2014/2015.

**Correction or clarification (the sequence-to-sequence paper).** The lesson's paper title was "Sequence to Sequence Learning with Neural Networks". That paper is from 2014 (Sutskever, Vinyals, Le). It is separate from the Bahdanau paper.

**Correction or clarification (what "attention" computes).** The lesson said the attention mechanism "decides how relevant each hidden state is to the decoder's current state". That is right in outline. The calculation is a dot product between a query and each key, scaled, passed through a softmax to give weights, and then used to form a weighted sum of the values. The lesson deferred the calculation, so see §5 below.

**Correction or clarification (the 0/1 dot product example).** The lesson used vectors of 0s and 1s to show that a dot product is high when two vectors point the same way. Real embeddings are dense, real-valued vectors. The example shows the idea only.

⚠️ **GAP: why the transformer scales.** The lesson said parallel processing lets transformers scale, but did not show the cost. Self-attention is quadratic in the sequence length, so long contexts are expensive. Know this for interview questions about context windows.

---

#### 5. Transformer architecture: encoder, decoder, and the attention blocks

The original transformer (2017) has an encoder stack and a decoder stack. Each stack repeats a block several times.

**Encoder block.**
1. Input tokens are converted to embedding vectors.
2. Positional encoding is added, so the model knows word order.
3. Multi-head self-attention: the sequence attends to itself.
4. Feedforward network with activation functions (the lesson mentioned ReLU, GELU and softmax as examples).

**Decoder block.**
1. Input tokens are embedded, and positional encoding is added.
2. Masked multi-head self-attention: each position attends only to earlier positions. The mask stops the model from seeing future tokens, because generation is autoregressive.
3. Cross-attention: the decoder's queries attend to the encoder's output (keys and values).
4. Feedforward network.

```mermaid
flowchart TD
    subgraph Encoder
        E1[Input tokens] --> E2[Embedding]
        E2 --> E3[Add positional encoding]
        E3 --> E4[Multi-head self-attention]
        E4 --> E5[Feedforward with activation]
    end
    subgraph Decoder
        D1[Previous output tokens] --> D2[Embedding and positional encoding]
        D2 --> D3[Masked multi-head self-attention]
        D3 --> D4[Cross-attention: Q from decoder, K and V from encoder]
        D4 --> D5[Feedforward with activation]
        D5 --> D6[Next token probabilities]
    end
    E5 -->|encoder output| D4
```

**Positional encoding.** Self-attention looks at all tokens at once, so it has no built-in notion of order. Positional encoding adds a position signal to each embedding. The lesson's example: "dog bites man" and "man bites dog" use the same words, but order changes the meaning. Interview answer: positional encoding restores order information that recurrence used to supply implicitly.

**Multi-head attention.** Several attention heads run in parallel, each with its own learned projections. The lesson said each head can learn a different pattern (for example, one head for grammar relations and another for another relation). The original transformer used eight heads.

**Correction or clarification (the number of attention blocks).** The lesson said there were eight self-attentions in the encoder. The eight is the number of heads in each attention layer. The number of stacked layers (for example, six encoder layers and six decoder layers in the original) is a separate number. Keep these apart.

**Correction or clarification (the cross-attention inputs).** The lesson said the decoder sends a query and the encoder provides keys. In cross-attention, the keys and the values both come from the encoder's output. The query comes from the decoder. Make sure you can state all three sources.

**Correction or clarification (the feedforward layer).** The lesson said the feedforward network applies "different activation functions" as a choice. In the standard transformer, the feedforward layer is two linear transformations with a non-linearity in between, applied to each position on its own. Name the layer this way in an interview.

**Correction or clarification (which models use which blocks).** The lesson said GPT models are decoder-only, BERT is encoder-only, and T5, BART and MarianMT use both. That is accurate for the models named.

⚠️ **GAP: residual connections and layer normalisation.** The lesson did not mention these two parts of every transformer block. Each sub-layer is wrapped in a residual connection and followed by layer normalisation (in the original paper, after the sub-layer; many modern models put it before). Learn them before the transformer coding session.

⚠️ **GAP: the scaled dot-product formula.** The lesson deferred the QKV calculation to a later session. The standard form is `Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V`. The square-root scaling keeps the softmax from saturating when the vectors are long. Recording 41 or later should cover it.

---

#### 6. Autoregressive generation step by step

The lesson described the decoder as producing one token at a time. A step is:
1. Take the tokens generated so far.
2. Run the decoder with the masked self-attention, then cross-attention to the encoder output (for an encoder-decoder model), then the feedforward layers.
3. Produce a probability for every token in the vocabulary.
4. Pick one token (greedy choice, or sampling).
5. Append it to the sequence and repeat until an end token.

```mermaid
sequenceDiagram
    participant Prompt
    participant Decoder
    participant Output
    Prompt->>Decoder: "Once upon a time"
    Decoder->>Output: probability over vocabulary, pick "there"
    Output->>Decoder: "Once upon a time there"
    Decoder->>Output: pick "was"
    Output->>Decoder: continue until end token
```

**Correction or clarification (choice of token).** The lesson said the model picks the token with the highest probability (the example: 70 percent). This is greedy decoding. Production systems often sample, with settings such as temperature and top-p, so the same prompt can produce different outputs. The lesson did not cover sampling, so it is a gap.

⚠️ **GAP: sampling settings.** Temperature, top-k, top-p, and max tokens are not covered in this lesson. They are the settings most often asked about in interviews on generation.

---

#### 7. Transfer learning and fine-tuning

- **Transfer learning:** reuse knowledge learned on one task to improve a related task. The lesson's analogy: learning to ride a bicycle helps with riding a motorbike, but learning to ride a bicycle does not help with flying a plane.
- **Pre-training:** the model learns from a large corpus with a general objective (for example, next-token prediction).
- **Fine-tuning:** adjust the pre-trained model on a smaller, task-specific dataset. The lesson's gloss: tuning hyperparameters is part of building the model, and fine-tuning is what you do after that if the model still falls short.

The lesson placed 2017 (the transformer) and 2018 (the ULMFiT paper, which used language-model pre-training then fine-tuning for text classification) as the two base steps for modern LLMs.

**Correction or clarification (fine-tuning versus hyperparameter tuning).** The lesson used "fine-tuning" loosely, close to "tuning after building". In current usage, fine-tuning means updating the model's weights on new data. Hyperparameter tuning changes settings such as learning rate or depth, without changing weights on new data. Use the stricter meaning in interviews.

⚠️ **GAP: parameter-efficient fine-tuning.** The lesson did not cover LoRA, QLoRA, or other methods that update a small number of weights. These matter on small GPUs.

⚠️ **GAP: cost per token.** The lesson showed a pricing page with input and output prices per million tokens. It described the figure as "per token", which is wrong by a factor of a million. Read the unit on the page.

---

#### 8. Concept summary

1. Stable Diffusion code: install, load the pipeline from the Hub, move to GPU, prompt.
2. `accelerate` handles memory and placement. `hf_transfer` speeds downloads.
3. Autoregressive models predict the next token from the left. Autoencoding models predict masked tokens from both sides.
4. RNN and LSTM read one token at a time and lose long-range information. Attention lets a model look at all positions. The transformer removes recurrence.
5. Positional encoding gives the model order, because attention alone has none.
6. The encoder builds a representation of the input. The decoder generates output with masked self-attention, then cross-attention to the encoder.
7. Cross-attention: query from the decoder, keys and values from the encoder.
8. Pre-training gives a general model. Fine-tuning adapts it to a task.

---

#### 9. Self-test

1. What does `use_safetensors=True` ask the loader to do?
2. What does `accelerate` do, and what does `hf_transfer` do?
3. What is the difference between an autoregressive and an autoencoding model?
4. Name one model from each family.
5. Why did attention replace the single context vector in seq2seq models?
6. Why does a transformer need positional encoding?
7. Why is the decoder's self-attention masked?
8. In cross-attention, where do the query, key and value come from?
9. What does the number eight mean in the original transformer's attention?
10. What is the difference between transfer learning and fine-tuning?

**Answer key**

1. It asks the loader to read weights stored in the safetensors format.
2. `accelerate` helps with memory and device placement. `hf_transfer` speeds up downloads from the Hub.
3. Autoregressive models predict the next token from the previous tokens only. Autoencoding models reconstruct masked tokens using context from both sides.
4. Autoregressive: GPT (decoder-only). Autoencoding: BERT (encoder-only).
5. A single fixed-length vector loses information on long inputs. Attention lets the decoder look at every encoder state and weight them.
6. Attention processes all tokens at once and has no built-in order. Positional encoding gives each token a position signal.
7. So that a position cannot see future tokens, which keeps training and generation consistent with next-token prediction.
8. The query comes from the decoder. The keys and values come from the encoder output.
9. The number of attention heads in each attention layer. The number of stacked layers is separate.
10. Transfer learning reuses knowledge from one task for a related task. Fine-tuning updates a pre-trained model's weights on a task-specific dataset.

---

#### 10. Hands-on exercises

**Exercise 1: Load and inspect (30 minutes).** Load a small text-to-image pipeline with `from_pretrained`. Print the names of its components.
- Pass: you can name the text encoder, the denoiser, and the decoder.

**Exercise 2: Autoregressive trace (30 minutes).** Use a small decoder-only model to generate 20 tokens. Print the top 5 probabilities at each step.
- Pass: you can point to the step where the choice changed the meaning.

**Exercise 3: Masked fill (30 minutes).** Use a BERT-type model to fill a masked word in three sentences.
- Pass: you can explain why BERT can see both sides of the gap and a decoder cannot.

**Exercise 4: Attention by hand (45 minutes).** Use three 2-dimensional vectors as Q, K and V. Compute scaled dot-product attention with a calculator or NumPy.
- Pass: you get the weighted sum and can explain each step.

**Exercise 5: Model card review (20 minutes).** For one encoder-decoder model (T5 or BART), write down its architecture, its pre-training objective, and its licence.
- Pass: you can say which block each part of the model uses.

---

#### 11. Source gaps and open questions

- The lesson date is from the LMS index. Confirm it.
- The lesson said the next session would cover the QKV calculation, the transformer coding, BERT, and evaluation metrics. Recording 41 onwards.
- The lesson said a PDF of the slides would be uploaded. Check Drive.
- The lesson's student question about the connection between transformers and generative AI was answered in the lesson: generative models such as GPT are decoders.
- The Stable Diffusion code was not re-run in this lesson. Recording 39's run is the reference.

---

#### 12. Coverage checklist

- [x] Recording 40 transcript read to the end.
- [x] Stable Diffusion code walk-through, with the accelerate correction.
- [x] Hugging Face model pages, tokens, local versus API.
- [x] Autoregressive versus autoencoding, with the autocomplete and mask corrections.
- [x] History from RNN to transformer, with the paper-date correction.
- [x] Encoder, decoder, positional encoding, multi-head, cross-attention, with the QKV source correction.
- [x] Transfer learning and fine-tuning, with the terminology correction.
- [x] Gaps: denoiser and scheduler, token handling, licences, BERT objectives, residual and layer norm, scaled dot product, sampling, PEFT, context-length cost, pricing units.
- [ ] Lesson date to confirm in the LMS.
- [ ] Slides PDF in Drive to check.


---


## Chapter 21: 12 Dec 2026: Query, Key, Value, Contextual Embeddings, and BERT Architecture and Pre-training

#### 12 Dec 2026: Query, Key, Value, Contextual Embeddings, and BERT Architecture and Pre-training

**Lesson date:** 12 Dec 2026 (the lesson's own date reference, and the Drive folder "12th dec QKV & BERT")
**LMS recording:** 41 (transcript read to the end, 113,626 characters)
**Follows:** notes/2026-12-05-transformers-autoregressive-vs-autoencoding-and-attention-history.md (recording 40)
**Covers:** static versus contextual embeddings; the query, key and value (QKV) matrices; dot-product attention scores, softmax weights, and the contextual output; why QKV is used; learned parameters; BERT base and large; the three BERT embeddings (token with WordPiece, segment, position); masked language modelling with the 80/10/10 rule; next sentence prediction; the transformer evaluation metrics were deferred to 13 Dec.

> **Legend.** ⚠️ **GAP** marks an important topic this lesson did not cover or left open. **Correction or clarification** marks a statement in the lesson that is wrong, loose, or needs a qualifier.
> **Transcript note:** the auto-generated transcript mis-hears some words ("halogenation" for "hallucination" was a side comment). The lesson's arithmetic example was garbled in the room; the corrected version is in §6.

---

#### 1. Static and contextual embeddings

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

#### 2. Query, key and value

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

#### 3. Attention scores, softmax, and the contextual output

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

#### 4. Why QKV rather than one matrix

The lesson's reasons:
- Separate projections let the model learn different relations (syntactic, semantic) in different spaces.
- Several heads, each with its own projections, learn different patterns in parallel.
- A single fixed embedding comparison would give one fixed way of relating tokens.

The point to say in an interview: QKV turns one embedding into three roles, so that matching (query against key) and content (value) can be learned separately.

---

#### 5. Where the learned parameters sit

The lesson's answer to "what is the 110 million?": the total learned parameters of the BERT base model. These include:
- the token, segment and position embedding tables,
- the W_Q, W_K and W_V matrices in every head of every layer,
- the output projection and the feedforward weights,
- biases and layer normalisation parameters.

The lesson's notebook analogy: an empty notebook that fills up as the model trains. The parameters start random (or near zero) and are updated by gradient descent and backpropagation.

**Correction or clarification (the feedforward and output projections).** The lesson mentioned QKV and the embedding tables, and only briefly mentioned the feedforward network. Both the output projection after the heads and the two feedforward matrices are parameters. In BERT base they are a large share of the 110 million.

**Correction or clarification ("parameters are weights, not words").** The lesson's correction stands: a parameter is a number that is learned, not a word.

---

#### 6. BERT base and BERT large

| | BERT base | BERT large |
|---|---|---|
| Encoder layers | 12 | 24 |
| Attention heads per layer | 12 | 16 |
| Hidden size (vector dimension per token) | 768 | 1024 |
| Parameters (lesson's figures) | 110 million | 340 million |

**Correction or clarification (layers and heads are separate).** The lesson said "12 attention heads means 12 layers stacked on top of each other". That is wrong. 12 is the number of layers and also the number of heads per layer. Layers are stacked. Heads run in parallel inside a layer. The two numbers are both 12 in BERT base, which is why the mix-up is easy.

**Correction or clarification (the MLM arithmetic).** In the room the lesson said that 15 percent of 1,000 tokens is 850. That is wrong. 15 percent of 1,000 is 150. Of those 150, 80 percent (120) are replaced with the mask token, 10 percent (15) are replaced with a random token, and 10 percent (15) are left unchanged.

---

#### 7. BERT input: three embeddings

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

#### 8. Masked language modelling (MLM)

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

#### 9. Next sentence prediction (NSP)

The second pre-training objective is binary. The model receives two sentences, with `[SEP]` between them, and predicts whether sentence B follows sentence A in the original text. In the lesson's example, "I went to the restaurant. I ordered a pizza." is a positive pair, and "I went into the restaurant. The river is flowing." is a negative pair.

**Correction or clarification (the activation function).** The lesson said BERT's activation moved from sigmoid to ReLU to GELU. The part that is correct: BERT uses GELU in its feedforward layers. The sigmoid and ReLU part is not a history of BERT. The original transformer used ReLU. NSP uses a classifier on the `[CLS]` output, not a sigmoid.

**Correction or clarification (NSP's status).** The lesson presented NSP as a standard part of BERT. Later work (RoBERTa, 2019) found that dropping NSP did not hurt and sometimes helped. Name this if the interviewer asks about BERT's training.

⚠️ **GAP: the BERT fine-tuning recipe.** The lesson planned to fine-tune BERT in the next session. It did not show how the `[CLS]` vector is used for classification, or how the classifier head is added.

---

#### 10. Concept summary

1. A static embedding is the input vector for a token. A contextual embedding is the output after attention.
2. Q, K and V are computed from each token using three learned matrices, one set per head.
3. Attention = softmax of scaled query-key scores, used to weight the values. Include the square-root scaling.
4. BERT base has 12 layers and 12 heads per layer, with hidden size 768 and about 110 million parameters. BERT large has 24 layers, 16 heads and hidden size 1024, with about 340 million.
5. BERT's input is the sum of token, segment and position embeddings. Tokens come from WordPiece with `[CLS]` and `[SEP]`.
6. MLM selects 15 percent of tokens, with an 80/10/10 replacement rule.
7. NSP predicts whether sentence B follows sentence A.
8. BERT is an encoder model and is bidirectional, so it is suited to understanding tasks, not open-ended generation.

---

#### 11. Self-test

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

#### 12. Hands-on exercises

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

#### 13. Source gaps and open questions

- The lesson date is from the LMS index and the lesson's own reference. Confirm it.
- The lesson said the evaluation metrics for transformers would be covered on 13 Dec. Recording 42.
- The lesson said the QKV slides and the PDF would be uploaded to the Drive folder. Check.
- The lesson's student answer on data exposure (RAG and hosted LLM providers) is covered in §14.
- The lesson gave parameter counts for closed models (for example, estimates in the trillions). These are not disclosed by the vendors. Treat them as unverified and do not cite them.

---

#### 14. Data exposure in RAG (a student question)

A student asked whether using a hosted LLM exposes internal data. The lesson's answer, in outline:
- In RAG, the model receives the user question, the retrieved chunks, and the system instruction. Not the whole document store.
- Sending data to a provider does not mean the provider trains on it. This depends on the provider's terms and API settings.
- Protection options the lesson named: access controls, and personal-identifier masking before the data is sent.

⚠️ **GAP: data governance.** The lesson did not cover retention settings, data-processing agreements, on-premises or private-endpoint deployment, or how to check a provider's terms. For a regulated client, these decide whether a hosted model is allowed at all.

---

#### 15. Coverage checklist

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


---


## Chapter 22: 13 Dec 2026: Transformer Evaluation Metrics, Hugging Face Pipelines, Embeddings, and Flux Access

#### 13 Dec 2026: Transformer Evaluation Metrics, Hugging Face Pipelines, Embeddings, and Flux Access

**Lesson date:** 13 Dec 2026 (LMS index and the Drive folder "13thdec BERT EVAL METRICS")
**LMS recording:** 42 (transcript read to the end, 125,598 characters)
**Follows:** notes/2026-12-12-qkv-attention-bert-architecture-and-pretraining.md (recording 41)
**Covers:** what each language-model metric measures (perplexity, BLEU, METEOR, ROUGE and ROUGE-L, GLUE and SuperGLUE), the NLTK demo that scores a generated sentence, Hugging Face `pipeline` tasks (sentiment, zero-shot question answering, summarisation, named-entity recognition, extractive question answering, translation), sentence embeddings with cosine similarity, and an attempt to run FLUX through a gated model.

> **Legend.** ⚠️ **GAP** marks an important topic this lesson did not cover or left open. **Correction or clarification** marks a statement in the lesson that is wrong, loose, or needs a qualifier.
> **Transcript note:** some product names and counts in the room were approximate. The counts below come from the lesson's own screen and are time-dependent.

---

#### 1. Which metric for which task

The lesson's rule: choose the metric by the task, not by habit. Most teams do not train a language model from scratch, so the metrics are used to check a pre-trained model on the task it will do.

| Task | Typical metric |
|---|---|
| Classification (for example, sentiment) | accuracy, precision, recall, F1 |
| Machine translation | BLEU (and METEOR) |
| Summarisation | ROUGE, ROUGE-L |
| Language understanding (for a model's general ability) | GLUE, SuperGLUE |
| Language model quality on held-out text | perplexity |
| Question answering | exact match (and F1 on tokens) |
| RAG answer quality | the RAG metrics from recordings 37 and 38 (faithfulness, answer relevancy, contextual precision and recall) |

```mermaid
flowchart TD
    A[What does the model do?] --> B{Task type}
    B -->|Classify| C[Accuracy, precision, recall, F1]
    B -->|Translate| D[BLEU, METEOR]
    B -->|Summarise| E[ROUGE-1, ROUGE-2, ROUGE-L]
    B -->|Language model quality| F[Perplexity]
    B -->|General understanding| G[GLUE, SuperGLUE benchmarks]
    B -->|RAG answer| H[RAG metrics: faithfulness, relevancy]
```

The lesson's example: a team that adapts a pre-trained model into a PDF summariser should look at ROUGE, because the question is how much of the reference summary's content the output recovers.

**Correction or clarification (classic ML metrics).** The lesson said F1, AUC, accuracy, precision and recall are important for machine learning. They are. The lesson also said they are "hardly" used now. For classifiers they are still the standard. Keep them in your notes for interviews.

---

#### 2. Perplexity

Perplexity measures how well a language model predicts a held-out sequence. It is the exponential of the average negative log-likelihood per token:

`perplexity = exp( -(1/N) * sum log p(token_i | previous tokens) )`

Lower is better. A perplexity of 1 means the model predicts every token with certainty. Higher means the model spreads its probability over many options.

The lesson's example: a model predicts the word after "I drink ___ every morning". If "coffee" gets 0.88 and "water" 0.79, the model is confident and the perplexity is low. If "coffee", "apple", "water" and "boil" all get about 0.82 to 0.85, the model is confused and the perplexity is high.

**Correction or clarification (the examples are not perplexity values).** The percentages in the lesson are illustrative probabilities for the next word, not perplexity scores. The perplexity is computed over a whole test set from these probabilities. Do not quote the example numbers as perplexity.

**Correction or clarification (the spoken error).** At one point the lesson said a model that is highly confident has "high quality", which means high perplexity. That is wrong. High confidence on the right word gives low perplexity, and low perplexity is good. The lesson corrected the direction in the same session, but the note should state it plainly.

**Correction or clarification (perplexity as "quality of generation").** The lesson described perplexity as a measure of text generation quality. Perplexity measures predictive fit on text, not how useful or correct the generated answers are. A model can have low perplexity and still produce false statements.

⚠️ **GAP: perplexity in practice.** The lesson did not cover how to compute perplexity with a library, or that perplexity values depend on the tokenizer. Two models with different tokenizers cannot be compared on perplexity directly.

---

#### 3. BLEU

BLEU (bilingual evaluation understudy) scores a machine translation against one or more reference translations. It counts the overlap of n-grams (1 to 4 words) between the candidate and the reference, then combines the precisions.

The lesson's NLTK demo used:
- Reference: "The cat is sitting on the mat" (7 tokens).
- Candidate: "The cat is on the mat" (6 tokens).

Correct counts for this pair:
- Unigrams: 6 of 6 match.
- Bigrams: 4 of 5 match.
- Trigrams: 2 of 4 match ("the cat is", "on the mat").
- 4-grams: 0 of 3 match.

```mermaid
flowchart LR
    C[Candidate n-grams] --> P1[1-gram precision 6 of 6]
    C --> P2[2-gram precision 4 of 5]
    C --> P3[3-gram precision 2 of 4]
    C --> P4[4-gram precision 0 of 3]
    P1 --> G[Geometric mean of the four precisions]
    P2 --> G
    P3 --> G
    P4 --> G
    G --> BP[Times brevity penalty]
    BP --> B[BLEU]
```

Because the 4-gram precision is zero, the geometric mean is zero. The NLTK call returned a very small non-zero number (about 8 times 10 to the power of minus 78) and warned that the hypothesis has zero 4-gram counts. The number is a numerical artifact. The honest reading is zero.

**Correction or clarification (trigram count).** The lesson said trigram overlap is "three out of four". The correct count is two of four.

**Correction or clarification (mean versus geometric mean).** The lesson said BLEU takes the mean of the four precisions, so one zero makes the whole score zero. BLEU uses the geometric mean, which is a product of the four precisions raised to one quarter. Any zero makes the product zero. The conclusion holds, but the name and the reason are geometric.

**Correction or clarification (the lesson's "high BLEU is close to one").** BLEU is between 0 and 1 (often shown as 0 to 100). Both are used in practice, so state the scale when you report it.

⚠️ **GAP: smoothing.** On short sentences, a zero count at high n-gram order is common. NLTK provides `SmoothingFunction` for this. The lesson did not mention smoothing, and its warning about zero 4-gram counts is exactly the case smoothing exists for.

⚠️ **GAP: brevity penalty.** The lesson did not explain that BLEU penalises candidates shorter than the reference. The candidate here is shorter, so the brevity penalty also applies.

---

#### 4. METEOR

METEOR matches words beyond exact form. It uses stems (for example, "running" and "runs"), synonyms from WordNet, and paraphrase matches, and it combines precision and recall. The lesson's demo showed a METEOR score of about 0.85 for the same pair where BLEU was near zero, because METEOR gives credit for the matching words and the order errors.

**Correction or clarification (the scale).** The lesson said METEOR is "85 percent". The METEOR score is between 0 and 1, so 0.85 is the right way to read it.

**Correction or clarification (the NLTK input).** The lesson passed the reference and candidate as lists of tokens. The NLTK METEOR function needs the WordNet data downloaded first (the lesson downloaded WordNet and a multilingual WordNet). Keep that setup step in the notes.

---

#### 5. ROUGE and ROUGE-L

ROUGE (recall-oriented understudy for gisting evaluation) was introduced in 2004 and is used mainly for summarisation. It measures the overlap between a generated summary and a reference summary, and it is recall-oriented: it asks how much of the reference content the summary captured.

- **ROUGE-1 and ROUGE-2:** overlap of unigrams and bigrams.
- **ROUGE-L:** the longest common subsequence (LCS), which keeps the order of words but allows gaps.

The lesson's example: "The cat is sitting on the mat" against "The cat is on the mat". The LCS is "the cat is on the mat" (6 words in order), so ROUGE-L is high. Against "The mat is where the cat was sitting", the order changes and the LCS is short, so ROUGE-L is low.

```mermaid
flowchart TD
    R[Reference summary] --> O1[ROUGE-1: shared unigrams]
    S[Generated summary] --> O1
    R --> O2[ROUGE-2: shared bigrams]
    S --> O2
    R --> O3[ROUGE-L: longest common subsequence]
    S --> O3
    O1 --> P[Precision, recall, F1]
    O2 --> P
    O3 --> P
```

**Correction or clarification (what ROUGE measures).** The lesson said ROUGE is about "how much important information is captured". That is the recall idea. ROUGE also has precision and F1 variants, and the library reports all three. The lesson's demo showed precision 1 and recall 0 on one line, which is consistent with a short candidate against a long reference.

**Correction or clarification (ROUGE-L and order).** The lesson correctly said ROUGE-L requires the order to match. A candidate with the same words in a different order scores lower.

⚠️ **GAP: ROUGE's known limits.** ROUGE rewards word overlap, so a faithful paraphrase scores low and a copy of the source can score high. The lesson did not say this. Pair ROUGE with a faithfulness check (recording 38) for summaries.

---

#### 6. GLUE and SuperGLUE

GLUE (General Language Understanding Evaluation, 2018) is a benchmark of tasks that test whether a model understands language. Its tasks include:
- **CoLA:** grammatical acceptability (Corpus of Linguistic Acceptability).
- **SST-2:** binary sentiment classification.
- **MRPC:** whether two sentences are paraphrases.
- **QQP:** whether two questions are duplicates (Quora Question Pairs).
- **MNLI:** whether one sentence entails, contradicts or is neutral to another (Multi-Genre Natural Language Inference).
- **STS-B:** semantic similarity between two sentences.
- **QNLI:** whether a sentence answers a question.
- **RTE:** whether a hypothesis follows from a premise.

The lesson's point: BERT was evaluated on this benchmark, and the score is the average across tasks. SuperGLUE is a harder successor.

**Correction or clarification (names of the tasks).** The lesson said CoLA is "Corpus of Linguistic Ability" and MNLI is "Multi-Journal". The correct names are Corpus of Linguistic Acceptability and Multi-Genre Natural Language Inference. Use the correct names in your notes and in interviews.

**Correction or clarification (retraining after a low score).** The lesson said BERT "was retrained if there was a low score anywhere". The benchmark is a measure, not a training loop. Teams may choose how to improve a model after an evaluation, but the benchmark does not drive retraining by itself.

**Correction or clarification (activation names).** In the room, the lesson said there is "ALU, exponential linear unit". The correct name is ELU (exponential linear unit). SELU is the scaled version. The lesson's point that the names have no shared history is fair.

⚠️ **GAP: GLUE's scope.** GLUE is about English understanding. Many current models are evaluated on other benchmarks (for example, MMLU for knowledge, or domain-specific sets). The lesson did not mention them.

---

#### 7. Hugging Face pipelines

A `pipeline` is a ready-made workflow in the Hugging Face `transformers` library. It bundles the tokenizer, the model, and the post-processing for one task.

```mermaid
sequenceDiagram
    participant You
    participant Pipe as pipeline(task, model)
    participant Tok as Tokenizer
    participant M as Model
    participant Post as Post-processing
    You->>Pipe: text
    Pipe->>Tok: tokenize (adds special tokens)
    Tok->>M: input ids and attention mask
    M->>Post: logits or token scores
    Post-->>You: label, score, span or text
```

The tasks the lesson ran:

**Sentiment (text classification).** DistilBERT fine-tuned on SST-2 returns POSITIVE or NEGATIVE with a score. The lesson's sentence "I am sleeping" through a movie was labelled NEGATIVE. The model was trained on two classes only, so it cannot say "neutral". The lesson's explanation was that it has no neutral class in its label set.

**Zero-shot or yes/no question answering (BoolQ).** A DistilBERT model fine-tuned on BoolQ answers yes or no. The lesson's test "Is Earth a planet?" returned false with a score. A BoolQ item is a question paired with a passage, and the model answers from the passage. The lesson passed a question with no passage, so the false answers are partly an input-format problem.

**Correction or clarification (BoolQ input).** The lesson presented the false answers as weak model behaviour. The BoolQ model expects a passage and a question. Without a passage, the test does not measure the model's reading ability. Check the model card for the expected input format before judging the output.

**Summarisation.** The default summarisation model (a distilled BART) shortened the editorial and the internship email to two or three lines.

**Correction or clarification (default models).** The lesson used `pipeline("task")` without naming a model, and said the library picked one. Defaults change between library versions. Pin the model name in code you will keep, and record which model was used.

**Named-entity recognition (NER).** The default NER model tagged "Apple is planning to buy Samsung" with organisations and "India" with a location. The lesson's labels were person, location, organisation and miscellaneous.

**Extractive question answering.** The model returned an answer span, a confidence score, and the start and end character positions of the span in the context. The lesson's question "How many children does Yoruba and Bani have?" returned "521" with about 96 percent confidence.

**Correction or clarification (hallucination).** The lesson called the "521" answer a hallucination. An extractive model chooses a span from the given context and cannot write new text. A wrong span is a wrong extraction, not generation. The right description is: the model picked a number from the passage that does not answer the question. Use the term hallucination for generative models.

**Translation.** The lesson ran an English to French translation and needed to raise the maximum length. Translation quality should be checked by a speaker of the target language, because the lesson did not measure it.

⚠️ **GAP: how to choose a model.** The lesson's method was to filter by task, downloads, reviews and licence. Downloads and likes are popularity signals, not quality measures. Evaluate the candidate on your own data before you choose.

⚠️ **GAP: pinning and versions.** The lesson pinned an older `transformers` version because some tasks had moved. Pinning is a fix for the lesson, not a practice. Record the library version and the model revision in your notes and code.

---

#### 8. Sentence embeddings and semantic search

The lesson used a sentence-transformer model to embed 10 short documents, then embedded a query "What is artificial intelligence?" and ranked the documents by cosine similarity. The steps:

1. Load a sentence-transformer model (the lesson's model maps text to 384 dimensions and has about 22.7 million parameters).
2. Encode each document into a 384-dimensional vector.
3. Encode the query the same way.
4. Compute the cosine similarity between the query and each document, and return the top-k.

```mermaid
sequenceDiagram
    participant Docs as 10 documents
    participant Enc as Sentence-transformer encoder
    participant Q as Query
    participant Idx as Vectors (10 by 384)
    participant Cos as Cosine similarity
    Docs->>Enc: encode each document
    Enc->>Idx: 10 vectors of size 384
    Q->>Enc: encode query
    Enc->>Cos: query vector
    Idx->>Cos: document vectors
    Cos-->>Q: top-k documents by score
```

The lesson's point: the same idea is used by the embedding models of the OpenAI family and by the default embedding in a vector store. The model differs, but the search is the same.

**Correction or clarification (Chroma's embedding).** The lesson said Chroma "is not really using any transformer" for embeddings. Chroma uses an embedding function. If you do not supply one, its default is a small transformer-based sentence embedding model. Check which function a collection uses before you compare results across stores.

**Correction or clarification (dimensions as features).** The lesson described 384 dimensions as 384 "features" of a word, by analogy with describing a person. A dimension is a learned coordinate, not a named feature. The analogy helps with the idea that a vector holds many properties, but no single dimension has a readable meaning.

**Correction or clarification (Hugging Face and OpenAI or Claude).** A student asked whether Hugging Face uses OpenAI or Claude models internally. The lesson said no. Hugging Face hosts models from many organisations, and the models run on their own weights. The "supermarket" analogy in the lesson is a fair picture of the hub.

**Correction or clarification (free versus paid).** The lesson said the Hugging Face models are free. The hub is free to browse and many models are free to download. Inference through a provider and some gated or hosted models are paid or limited. The lesson later said so for hosted demos.

⚠️ **GAP: evaluating retrieval.** The lesson showed top-k results but did not measure retrieval quality. Use recall@k and the RAG metrics from recording 38 before you rely on the ranking.

⚠️ **GAP: embedding model drift.** Documents and queries must use the same embedding model (recording 39). The lesson did not repeat this rule in the semantic-search demo.

---

#### 9. FLUX through a gated model

FLUX (from Black Forest Labs) is an image model. The model page is gated, so a user must:
1. Log in to Hugging Face.
2. Open the model page and accept the terms ("Agree and access repository").
3. Wait for approval, which the lesson said can take from a few minutes to about 24 hours.
4. Log in from the notebook with a token.

Without access, the download returns an authorisation error (HTTP 403). After access is granted, the download is large (the lesson's Colab runs were at 14 to 93 percent before stopping), and the generation step ran out of memory on the free GPU.

**Correction or clarification (the 403).** The lesson described the 403 as "a queue error" at first, then as an access error. A 403 means access is refused, which is an authorisation problem, not a queue. A queue shows as a waiting message, not a 403.

**Correction or clarification (memory).** The lesson said FLUX needs about 20 to 25 gigabytes. The exact requirement depends on precision and offloading. The out-of-memory error in the room is the practical fact to note.

⚠️ **GAP: memory and precision.** The lesson did not cover reduced precision (fp16, bf16), CPU offload, or quantised weights, which are the usual ways to fit large diffusion models on smaller GPUs.

⚠️ **GAP: hosted spaces and paid compute.** The lesson showed a free hosted FLUX demo with a queue and a usage limit, and mentioned a paid cloud GPU service. It did not say how to estimate cost or set a spending limit. The lesson said a paid session keeps running until it is stopped and logged out. Check the billing settings before you start any paid session.

---

#### 10. Student project: document intelligence with RAG evaluation

A student showed a document intelligence app built alone. The app chunks an uploaded document (with a chunk size up to about 2,000), stores embeddings in a vector database, answers questions with a relevance threshold, shows top-k results, and reports a RAG evaluation score.

The lesson's points on the demo:
- A high relevance threshold returns no answer when the stored score of the correct chunk is below it.
- A higher similarity score is not a guarantee that the chunk contains the answer. Two chunks can score 0.80 and 0.60, and the 0.60 chunk may hold the answer.
- The student's own explanation of the token count (six words in a sentence, so an embedding size below six is poor) is a misreading. The number of tokens and the embedding size are separate settings. The embedding size is fixed by the model (for example, 384 or 768), and the number of tokens is the input length.

**Correction or clarification (token count and embedding size).** The student and the lesson discussed token count and embedding dimension together. They are separate. A sentence with six words usually has more than six tokens after WordPiece. The embedding dimension is a property of the model, not of the sentence.

⚠️ **GAP: threshold calibration.** The lesson did not show how to calibrate a relevance threshold on labelled examples. Recording 37 covered the idea. Set the threshold from a labelled set, not by trial.

---

#### 11. Concept summary

1. Choose the metric by the task.
2. Perplexity: lower is better. It measures predictive fit, not usefulness.
3. BLEU: n-gram precision with a brevity penalty. Zero at any n-gram order makes it zero without smoothing.
4. METEOR: credits stems, synonyms and paraphrase. Usually higher than BLEU on the same pair.
5. ROUGE: recall-oriented overlap for summaries. ROUGE-L uses the longest common subsequence.
6. GLUE and SuperGLUE: benchmark averages over many understanding tasks.
7. `pipeline` wraps tokenizer, model and post-processing. Pin the model name.
8. Extractive QA returns a span from the context. It does not generate text.
9. Sentence embeddings with cosine similarity give semantic search. Use the same embedding model for documents and queries.
10. Gated models need acceptance on the model page before a token works.

---

#### 12. Self-test

1. Which metric would you use for a PDF summariser, and why?
2. Does lower perplexity mean the model is better?
3. Why is BLEU zero for "The cat is on the mat" against "The cat is sitting on the mat"?
4. What does ROUGE-L measure that ROUGE-1 does not?
5. Name two tasks in GLUE and what each tests.
6. What does a `pipeline` bundle?
7. Why is the "521" answer a wrong span rather than a hallucination?
8. What is cosine similarity between two vectors?
9. What does a 403 error mean for a gated model?
10. Why must documents and queries use the same embedding model?

**Answer key**

1. ROUGE (and ROUGE-L), because the question is how much of the reference summary's content the output recovers.
2. No. It means better predictive fit on the test text. It does not guarantee the generated answers are correct.
3. The 4-gram precision is zero, so the geometric mean is zero (without smoothing).
4. ROUGE-L uses the longest common subsequence, so it rewards matching words in the same order. ROUGE-1 counts words regardless of order.
5. For example, SST-2 (binary sentiment) and MRPC (paraphrase detection).
6. The tokenizer, the model, and the post-processing for one task.
7. The model selected a span from the context. It did not write new text, so the error is a wrong extraction.
8. The cosine of the angle between the vectors: the dot product divided by the product of their lengths.
9. Access is refused. The user must accept the model's terms on its page and wait for approval.
10. Vectors from different models live in different spaces, so their similarity scores are not comparable.

---

#### 13. Hands-on exercises

**Exercise 1: Metric table (30 minutes).** Take one translation pair and one summary pair. Compute BLEU, METEOR and ROUGE-L with NLTK or the `evaluate` library.
- Pass: you can explain each number from its n-gram or subsequence counts.

**Exercise 2: Perplexity (30 minutes).** Compute perplexity for a small model on 20 test sentences, using the model's own loss.
- Pass: you can state the tokenizer and the model used, and say why the value only compares with the same tokenizer.

**Exercise 3: Pipeline pinning (20 minutes).** Replace an unpinned `pipeline("sentiment-analysis")` with a named model. Print the model name and its revision.
- Pass: the code runs the same way on two days.

**Exercise 4: Gated model access (20 minutes).** Accept the terms on a gated model page. Confirm access with a single download call.
- Pass: the call succeeds, or you can explain the 403 you got.

**Exercise 5: Semantic search (40 minutes).** Embed 50 of your own notes with a sentence-transformer. Query with 5 questions. Record the top-3 results and whether each is correct.
- Pass: you can report recall@3 for your 5 questions.

---

#### 14. Source gaps and open questions

- The lesson date is from the LMS index. Confirm it.
- The lesson said fine-tuning, PEFT, LoRA and QLoRA would be covered next, then Azure and agentic AI. Recording 43 onward.
- The lesson said it would share the FLUX code and the RAG and transformer interview questions in Drive. Check.
- The lesson mentioned a paid cloud GPU service and an approximate minimum spend. The lesson itself was not sure of the figure. Do not quote it.
- Counts on the Hugging Face hub (for example, about 131,000 text-classification models and about 77,000 base models) were read from the live page during the lesson. They change daily.

---

#### 15. Coverage checklist

- [x] Recording 42 transcript read to the end.
- [x] Metric choice by task.
- [x] Perplexity, with the direction correction.
- [x] BLEU, with the trigram count and geometric-mean corrections, and smoothing gap.
- [x] METEOR, with the scale correction.
- [x] ROUGE and ROUGE-L, with the recall and order points.
- [x] GLUE, with the task-name corrections, and SuperGLUE.
- [x] Pipelines: sentiment, BoolQ, summarisation, NER, extractive QA (hallucination correction), translation.
- [x] Embeddings and cosine similarity, with the Chroma and dimension corrections.
- [x] FLUX access, with the 403 correction.
- [x] Student project: document intelligence with RAG evaluation.
- [ ] Lesson date to confirm in the LMS.
- [ ] Drive code (FLUX, metrics) and interview sheet to check.


---

## Open gaps and unread material

### Recordings not yet read (Phases A and B)

Recordings 1 to 20 (4 Jul to 19 Sep 2026) have LMS summaries only in the course index. Their full transcripts have not been read, so no notes exist yet for: analytics types and the ML workflow, data preparation and imputation, encoding and outliers, scaling, PyCaret and metrics, regression and decision trees, deep learning basics, ANN and CNN, RNN and LSTM concepts, bag of words and TF-IDF, Naive Bayes, and Word2Vec. Recordings 4 and 32 have no LMS title. Recording 3 appears under two titles.

### Important topics flagged as GAP in the session notes

- Chapter 12 (1 Nov 2026: Text Splitters, Embeddings, and Vector Stores (FAISS)): **GAP: size measured in tokens, not characters.** The class measured size in characters. Models limit tokens, so the more useful measure in production is tokens. LangChain has a token-based splitter (`TokenTextSplitter`) and splitters that count tokens with the model's tokenizer. Study how token counts differ from character counts (one token is often about four characters in English, but this varies).
- Chapter 12 (1 Nov 2026: Text Splitters, Embeddings, and Vector Stores (FAISS)): **GAP: other splitters.** The class mentioned token, NLTK and recursive splitters, and said that character and recursive are the ones used most. Important splitters it did not cover:
- Chapter 12 (1 Nov 2026: Text Splitters, Embeddings, and Vector Stores (FAISS)): **GAP: chunk ids and deduplication.** The class did not show how to give each chunk an id. In production you need stable ids so you can update or delete a chunk when the source changes, and so that duplicate chunks from re-running the pipeline are not stored twice.
- Chapter 12 (1 Nov 2026: Text Splitters, Embeddings, and Vector Stores (FAISS)): **GAP: similarity metric.** The class did not name the measure used to compare vectors. Common measures are cosine similarity (the angle between vectors), dot product, and Euclidean distance. Many embedding models are designed for cosine similarity. Study what the measure means and how it changes the ranking. This is important for interview questions about retrieval.
- Chapter 12 (1 Nov 2026: Text Splitters, Embeddings, and Vector Stores (FAISS)): **GAP: embedding cost and rate limits.** Embedding many chunks costs money and may hit rate limits. The class did not cover batching, retries, or how to estimate cost before you embed a large document.
- Chapter 12 (1 Nov 2026: Text Splitters, Embeddings, and Vector Stores (FAISS)): **GAP: relevance thresholds and no-answer handling.** The class showed that the search always returns the top-k results. It did not show how to reject results that are not relevant enough (for example, with a score threshold), or how to tell the model to say "not found". This is the next topic and is central to RAG answer quality.
- Chapter 12 (1 Nov 2026: Text Splitters, Embeddings, and Vector Stores (FAISS)): **GAP: vector store index types.** FAISS offers index types (for example, flat index for exact search and approximate indexes for large data). The class used the default. For large collections, index choice affects speed and recall. Study this when you reach scale questions.
- Chapter 13 (14 Nov 2026: Retrievers, Similarity Search, and the RAG Architecture): **GAP: normalised vectors.** The class did not explain that cosine similarity equals the dot product of unit-length vectors. This explains why some systems normalise vectors and then use the faster dot product. This is a common interview question.
- Chapter 13 (14 Nov 2026: Retrievers, Similarity Search, and the RAG Architecture): **GAP: relevance thresholds.** The class did not show that a score threshold can reject weak matches. Top-k always returns k results, even when all of them are unrelated. A threshold (for example, keep only chunks with a score above a set value) or a fallback answer is needed. This is a main source of wrong answers in RAG.
- Chapter 13 (14 Nov 2026: Retrievers, Similarity Search, and the RAG Architecture): **GAP: reranking and hybrid search.** The class mentioned keyword search, hybrid search and reranking only briefly. Study these:
- Chapter 13 (14 Nov 2026: Retrievers, Similarity Search, and the RAG Architecture): **GAP: score interpretation.** Euclidean gives a distance (lower = better), while cosine gives a similarity (higher = better). The sort order is opposite. Mixing them up gives wrong rankings. The class did not state this.
- Chapter 14 (15 Nov 2026: Tokenization, Chunking vs Embedding, More Document Loaders, and Specialised Splitters): **GAP: model context limits and budgets.** The class did not show how to check an embedding model's maximum input tokens, or how to set a budget on chunk size against that limit. Look up the limit for the model you use before choosing a chunk size.
- Chapter 14 (15 Nov 2026: Tokenization, Chunking vs Embedding, More Document Loaders, and Specialised Splitters): **GAP: private sources and credentials.** The class mentioned that private GitHub or document sources need credentials, and did not show how to store them. Keep tokens in environment variables or a secrets manager, never in notebooks or repos.
- Chapter 14 (15 Nov 2026: Tokenization, Chunking vs Embedding, More Document Loaders, and Specialised Splitters): **GAP: untrusted URLs.** Downloading from a URL the user supplies is a security risk (for example, it can fetch internal addresses or huge files). Add an allowlist of domains, a size limit and a timeout.
- Chapter 14 (15 Nov 2026: Tokenization, Chunking vs Embedding, More Document Loaders, and Specialised Splitters): **GAP: table and image extraction quality.** The class said unstructured reads tables and images, but did not compare the output for a real table. Test it on your own PDF before you rely on it. This matters for the multimodal project in recording 36.
- Chapter 14 (15 Nov 2026: Tokenization, Chunking vs Embedding, More Document Loaders, and Specialised Splitters): **GAP: other splitters.** The class mentioned that LangChain has many more splitters (for example, semantic splitting, HTML, and JSON). It did not show them. Check the LangChain text-splitter reference before you pick one.
- Chapter 15 (20 Nov 2026: Simple RAG End to End (Chroma, Retriever, Augmentation, RunnablePassthrough) and the Unstructured PDF Loader): **GAP: dependency pinning.** The class did not show the exact versions. Record them in a `requirements.txt` next to the notebook, so the next session starts from the same setup.
- Chapter 15 (20 Nov 2026: Simple RAG End to End (Chroma, Retriever, Augmentation, RunnablePassthrough) and the Unstructured PDF Loader): **GAP: stable chunk IDs.** The class did not show how to give each chunk a stable ID (for example, a hash of the source and chunk index). Without it, re-indexing cannot update one record safely. This is needed before the project runs twice.
- Chapter 15 (20 Nov 2026: Simple RAG End to End (Chroma, Retriever, Augmentation, RunnablePassthrough) and the Unstructured PDF Loader): **GAP: deleting and resetting collections.** The instructor mentioned deleting a collection and resetting the whole client, but did not run the code. Study the Chroma client's delete and reset calls and their effect on a shared store.
- Chapter 15 (20 Nov 2026: Simple RAG End to End (Chroma, Retriever, Augmentation, RunnablePassthrough) and the Unstructured PDF Loader): **GAP: testing retrieval separately from generation.** The class tested questions only through the full chain. Test `retriever.invoke(question)` on its own to see which chunks come back, before you judge the answer.
- Chapter 15 (20 Nov 2026: Simple RAG End to End (Chroma, Retriever, Augmentation, RunnablePassthrough) and the Unstructured PDF Loader): **GAP: table summaries.** The class separated the tables but did not summarise them. The summary step, the image step, and the combining step were left for the next session.
- Chapter 15 (20 Nov 2026: Simple RAG End to End (Chroma, Retriever, Augmentation, RunnablePassthrough) and the Unstructured PDF Loader): **GAP: Tesseract and Poppler.** The class installed Tesseract (OCR) and a utility package. It did not explain that OCR and PDF rendering need system packages, which an `apt` step or the Colab system installs provide. Note this for your own machine.
- Chapter 15 (20 Nov 2026: Simple RAG End to End (Chroma, Retriever, Augmentation, RunnablePassthrough) and the Unstructured PDF Loader): **GAP: duplication check.** A student asked whether table text is duplicated when the table is also inside a text chunk. The instructor said the separation was for summarising, not for the index. The question is valid: check that a table is indexed once, as a summary or as a table, not both.
- Chapter 16 (21 Nov 2026: Multimodal RAG Pre-processing (Tables, Images, Summaries) and the Multi-Vector Retriever): **GAP: checking converted tables.** The lesson did not check the Markdown output against the source. Merged cells and multi-line cells often lose their layout in Markdown. Check at least one complex table by eye.
- Chapter 16 (21 Nov 2026: Multimodal RAG Pre-processing (Tables, Images, Summaries) and the Multi-Vector Retriever): **GAP: multimodal embedding models.** The lesson did not show one of these models or compare its cost and quality with the summary approach.
- Chapter 16 (21 Nov 2026: Multimodal RAG Pre-processing (Tables, Images, Summaries) and the Multi-Vector Retriever): **GAP: MIME type in the request.** A vision request normally says what kind of image it is (for example `image/jpeg`) alongside the Base64 data, usually as a data URL such as `data:image/jpeg;base64,...`. The lesson did not show the MIME part. Without it, the model may fail to read the image.
- Chapter 16 (21 Nov 2026: Multimodal RAG Pre-processing (Tables, Images, Summaries) and the Multi-Vector Retriever): **GAP: image size and cost.** Large images cost more input tokens. The lesson did not resize images before sending. Resize to a sensible width for the summary, and keep the original file for display.
- Chapter 16 (21 Nov 2026: Multimodal RAG Pre-processing (Tables, Images, Summaries) and the Multi-Vector Retriever): **GAP: summary quality checks.** The lesson did not score the summaries against the images. Check a sample by hand, especially numbers and axis labels, because a model can misread them.
- Chapter 16 (21 Nov 2026: Multimodal RAG Pre-processing (Tables, Images, Summaries) and the Multi-Vector Retriever): **GAP: Redis persistence and security.** The lesson ran Redis on localhost, on the default port 6379, with no password. Do not expose that setup to a network. If the data must survive a restart, configure persistence.
- Chapter 16 (21 Nov 2026: Multimodal RAG Pre-processing (Tables, Images, Summaries) and the Multi-Vector Retriever): **GAP: retrieval and generation are separate steps.** Retrieval returns raw items. The final answer needs an augmentation prompt that puts those items into the model's context, then a generation call. That is the next lesson.
- Chapter 16 (21 Nov 2026: Multimodal RAG Pre-processing (Tables, Images, Summaries) and the Multi-Vector Retriever): **GAP: re-indexing.** Each run generates new UUIDs, so running the notebook twice stores two copies of every item. Use stable IDs (for example, a hash of the source file and the element's position), and check for existing IDs before adding. The 20 Nov note covers the same issue for simple RAG.
- Chapter 16 (21 Nov 2026: Multimodal RAG Pre-processing (Tables, Images, Summaries) and the Multi-Vector Retriever): **GAP: storing the type.** Store `type: image | table | text` in the metadata at indexing time. Then the separation step reads a field, and no guessing is needed at retrieval time.
- Chapter 17 (27 Nov 2026: Multimodal RAG Chain (Augmentation and Generation) and Retrieval Evaluation Metrics): **GAP: how the image part is written.** The lesson did not show the exact message format. A vision request needs the image's MIME type with the Base64 data (see the 21 Nov note, section 4).
- Chapter 17 (27 Nov 2026: Multimodal RAG Chain (Augmentation and Generation) and Retrieval Evaluation Metrics): **GAP: relevance filtering before generation.** This is the main gap in the lesson, and the lesson admitted it. Fix it with three steps:
- Chapter 17 (27 Nov 2026: Multimodal RAG Chain (Augmentation and Generation) and Retrieval Evaluation Metrics): **GAP: calibrating the threshold.** The lesson did not show how to pick the number. Build a small set of questions, record which chunks should match, then choose the threshold that keeps the right chunks.
- Chapter 17 (27 Nov 2026: Multimodal RAG Chain (Augmentation and Generation) and Retrieval Evaluation Metrics): **GAP: cost and runtime.** The lesson said free Colab runs out of memory and GPU time quickly. Track the number of model calls per run. Indexing calls the model once per summary, and each query costs at least one embedding call and one chat call.
- Chapter 17 (27 Nov 2026: Multimodal RAG Chain (Augmentation and Generation) and Retrieval Evaluation Metrics): **GAP: ground-truth data.** Every retrieval metric needs a question set with expected answers. The lesson did not show how to build one. Start with 20 to 30 questions, each with the expected answer and the chunk that should be retrieved.
- Chapter 18 (28 Nov 2026: Generator Metrics (Answer Relevancy, Faithfulness, Hallucination, G-Eval) and a DeepEval Evaluation Walkthrough): **GAP: which method DeepEval and RAGAS use.** The lesson did not confirm which formula each library implements. Read the library's documentation before quoting the formula in an interview.
- Chapter 18 (28 Nov 2026: Generator Metrics (Answer Relevancy, Faithfulness, Hallucination, G-Eval) and a DeepEval Evaluation Walkthrough): **GAP: judge reliability.** The lesson did not measure how often the judge agrees with a human reviewer. Score 20 to 30 answers by hand, and compare with the judge before you trust it.
- Chapter 18 (28 Nov 2026: Generator Metrics (Answer Relevancy, Faithfulness, Hallucination, G-Eval) and a DeepEval Evaluation Walkthrough): **GAP: the dataset is too small.** Ten records cannot show how the metrics behave on real questions. Use at least 30 to 50 questions with expected answers before you trust the scores.
- Chapter 18 (28 Nov 2026: Generator Metrics (Answer Relevancy, Faithfulness, Hallucination, G-Eval) and a DeepEval Evaluation Walkthrough): **GAP: the lesson did not show `evaluate` output format.** The results include a score, a pass or fail result and a reason per metric. Store these in a table, so the scores can be compared across versions.
- Chapter 19 (4 Dec 2026: Golden Datasets for Automated RAG Evaluation, Stable Diffusion Basics, and Hugging Face Models): **GAP: guardrails in student projects.** The lesson did not cover how to check model outputs in a demo app, such as a guardrail on the answer. Treat the demo as a starting point.
- Chapter 19 (4 Dec 2026: Golden Datasets for Automated RAG Evaluation, Stable Diffusion Basics, and Hugging Face Models): **GAP: golden quality review.** A model writes the questions and the expected answers, so the goldens can be wrong. The lesson did not show a review step. Sample 10 goldens, check each answer against its context by hand, and keep a log of the errors you find.
- Chapter 19 (4 Dec 2026: Golden Datasets for Automated RAG Evaluation, Stable Diffusion Basics, and Hugging Face Models): **GAP: evaluation cost in a loop.** Six metrics on 100 test cases can mean several hundred judge calls. The lesson mentioned the time but not the cost. Count the calls before a large run.
- Chapter 19 (4 Dec 2026: Golden Datasets for Automated RAG Evaluation, Stable Diffusion Basics, and Hugging Face Models): **GAP: production monitoring.** The lesson said evaluation happens before deployment, and that after release the team re-evaluates now and then (for example, once a quarter). Live monitoring of real queries is a separate practice, and the lesson did not cover it.
- Chapter 19 (4 Dec 2026: Golden Datasets for Automated RAG Evaluation, Stable Diffusion Basics, and Hugging Face Models): **GAP: licence and gated models.** The lesson mentioned that some models need an access request, and that some are paid. It did not cover the model's licence terms or the rules for commercial use. Read the model card before you use a model in a product.
- Chapter 19 (4 Dec 2026: Golden Datasets for Automated RAG Evaluation, Stable Diffusion Basics, and Hugging Face Models): **GAP: safety.** Image generation can produce harmful or copyrighted content. The lesson did not cover safety filters or policy.
- Chapter 19 (4 Dec 2026: Golden Datasets for Automated RAG Evaluation, Stable Diffusion Basics, and Hugging Face Models): **GAP: GPU and memory.** The lesson showed a large model that did not fit in the free Colab memory, and a CUDA check (`torch.cuda.is_available()`) that returned false on some runtimes. The fix was to restart the runtime with a GPU selected. Record the GPU type and the memory size next to each result.
- Chapter 19 (4 Dec 2026: Golden Datasets for Automated RAG Evaluation, Stable Diffusion Basics, and Hugging Face Models): **GAP: keeping tokens out of notebooks.** Hugging Face tokens and API keys should never be pasted into a notebook or committed to a repo, since a shared or committed notebook leaks them. Use Colab's secrets manager or an environment variable. Before you commit, check that no key strings are in the files.
- Chapter 20 (5 Dec 2026: Stable Diffusion Code Review, Language Modelling Objectives, and the Path from RNN to Transformer): **GAP: the denoiser architecture.** The lesson did not say which network does the denoising in the model it loaded. In Stable Diffusion this is usually a U-Net, and in newer models it can be a transformer. Check the model card.
- Chapter 20 (5 Dec 2026: Stable Diffusion Code Review, Language Modelling Objectives, and the Path from RNN to Transformer): **GAP: the scheduler.** The lesson mentioned noise scheduling but did not explain the scheduler, which sets how much noise is removed at each step. Changing the scheduler changes the output and the speed.
- Chapter 20 (5 Dec 2026: Stable Diffusion Code Review, Language Modelling Objectives, and the Path from RNN to Transformer): **GAP: token handling.** The lesson did not show where to keep the access token. Use an environment variable or a secrets manager, and never paste it into a notebook you may share or commit.
- Chapter 20 (5 Dec 2026: Stable Diffusion Code Review, Language Modelling Objectives, and the Path from RNN to Transformer): **GAP: licence checks.** The lesson said to check whether a model is gated or paid. It did not explain commercial-use licences (for example, a model that is free for research but not for production). Read the licence before use.
- Chapter 20 (5 Dec 2026: Stable Diffusion Code Review, Language Modelling Objectives, and the Path from RNN to Transformer): **GAP: the BERT training objective.** The lesson described masked prediction but did not name the second BERT objective (next sentence prediction) or the masking percentage (15 percent in the original BERT). Name them if asked.
- Chapter 20 (5 Dec 2026: Stable Diffusion Code Review, Language Modelling Objectives, and the Path from RNN to Transformer): **GAP: why the transformer scales.** The lesson said parallel processing lets transformers scale, but did not show the cost. Self-attention is quadratic in the sequence length, so long contexts are expensive. Know this for interview questions about context windows.
- Chapter 20 (5 Dec 2026: Stable Diffusion Code Review, Language Modelling Objectives, and the Path from RNN to Transformer): **GAP: residual connections and layer normalisation.** The lesson did not mention these two parts of every transformer block. Each sub-layer is wrapped in a residual connection and followed by layer normalisation (in the original paper, after the sub-layer; many modern models put it before). Learn them before the transformer coding session.
- Chapter 20 (5 Dec 2026: Stable Diffusion Code Review, Language Modelling Objectives, and the Path from RNN to Transformer): **GAP: the scaled dot-product formula.** The lesson deferred the QKV calculation to a later session. The standard form is `Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V`. The square-root scaling keeps the softmax from saturating when the vectors are long. Recording 41 or later should cover it.
- Chapter 20 (5 Dec 2026: Stable Diffusion Code Review, Language Modelling Objectives, and the Path from RNN to Transformer): **GAP: sampling settings.** Temperature, top-k, top-p, and max tokens are not covered in this lesson. They are the settings most often asked about in interviews on generation.
- Chapter 20 (5 Dec 2026: Stable Diffusion Code Review, Language Modelling Objectives, and the Path from RNN to Transformer): **GAP: parameter-efficient fine-tuning.** The lesson did not cover LoRA, QLoRA, or other methods that update a small number of weights. These matter on small GPUs.
- Chapter 20 (5 Dec 2026: Stable Diffusion Code Review, Language Modelling Objectives, and the Path from RNN to Transformer): **GAP: cost per token.** The lesson showed a pricing page with input and output prices per million tokens. It described the figure as "per token", which is wrong by a factor of a million. Read the unit on the page.
- Chapter 21 (12 Dec 2026: Query, Key, Value, Contextual Embeddings, and BERT Architecture and Pre-training): **GAP: the scaling factor.** The lesson omitted the division by the square root of the key dimension. Without it, the dot products grow with dimension and softmax saturates, which weakens gradients. The formula is `Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V`. This is the form to write in an interview.
- Chapter 21 (12 Dec 2026: Query, Key, Value, Contextual Embeddings, and BERT Architecture and Pre-training): **GAP: the sequence length limit.** BERT's learned positions stop at 512 tokens. The lesson did not say what happens to longer inputs (they are truncated or chunked). This matters for RAG chunk sizes.
- Chapter 21 (12 Dec 2026: Query, Key, Value, Contextual Embeddings, and BERT Architecture and Pre-training): **GAP: how the loss is computed.** The lesson did not say that the loss is computed only on the selected 15 percent, which is why MLM is slower to learn than next-token prediction.
- Chapter 21 (12 Dec 2026: Query, Key, Value, Contextual Embeddings, and BERT Architecture and Pre-training): **GAP: the BERT fine-tuning recipe.** The lesson planned to fine-tune BERT in the next session. It did not show how the `[CLS]` vector is used for classification, or how the classifier head is added.
- Chapter 21 (12 Dec 2026: Query, Key, Value, Contextual Embeddings, and BERT Architecture and Pre-training): **GAP: data governance.** The lesson did not cover retention settings, data-processing agreements, on-premises or private-endpoint deployment, or how to check a provider's terms. For a regulated client, these decide whether a hosted model is allowed at all.
- Chapter 22 (13 Dec 2026: Transformer Evaluation Metrics, Hugging Face Pipelines, Embeddings, and Flux Access): **GAP: perplexity in practice.** The lesson did not cover how to compute perplexity with a library, or that perplexity values depend on the tokenizer. Two models with different tokenizers cannot be compared on perplexity directly.
- Chapter 22 (13 Dec 2026: Transformer Evaluation Metrics, Hugging Face Pipelines, Embeddings, and Flux Access): **GAP: smoothing.** On short sentences, a zero count at high n-gram order is common. NLTK provides `SmoothingFunction` for this. The lesson did not mention smoothing, and its warning about zero 4-gram counts is exactly the case smoothing exists for.
- Chapter 22 (13 Dec 2026: Transformer Evaluation Metrics, Hugging Face Pipelines, Embeddings, and Flux Access): **GAP: brevity penalty.** The lesson did not explain that BLEU penalises candidates shorter than the reference. The candidate here is shorter, so the brevity penalty also applies.
- Chapter 22 (13 Dec 2026: Transformer Evaluation Metrics, Hugging Face Pipelines, Embeddings, and Flux Access): **GAP: ROUGE's known limits.** ROUGE rewards word overlap, so a faithful paraphrase scores low and a copy of the source can score high. The lesson did not say this. Pair ROUGE with a faithfulness check (recording 38) for summaries.
- Chapter 22 (13 Dec 2026: Transformer Evaluation Metrics, Hugging Face Pipelines, Embeddings, and Flux Access): **GAP: GLUE's scope.** GLUE is about English understanding. Many current models are evaluated on other benchmarks (for example, MMLU for knowledge, or domain-specific sets). The lesson did not mention them.
- Chapter 22 (13 Dec 2026: Transformer Evaluation Metrics, Hugging Face Pipelines, Embeddings, and Flux Access): **GAP: how to choose a model.** The lesson's method was to filter by task, downloads, reviews and licence. Downloads and likes are popularity signals, not quality measures. Evaluate the candidate on your own data before you choose.
- Chapter 22 (13 Dec 2026: Transformer Evaluation Metrics, Hugging Face Pipelines, Embeddings, and Flux Access): **GAP: pinning and versions.** The lesson pinned an older `transformers` version because some tasks had moved. Pinning is a fix for the lesson, not a practice. Record the library version and the model revision in your notes and code.
- Chapter 22 (13 Dec 2026: Transformer Evaluation Metrics, Hugging Face Pipelines, Embeddings, and Flux Access): **GAP: evaluating retrieval.** The lesson showed top-k results but did not measure retrieval quality. Use recall@k and the RAG metrics from recording 38 before you rely on the ranking.
- Chapter 22 (13 Dec 2026: Transformer Evaluation Metrics, Hugging Face Pipelines, Embeddings, and Flux Access): **GAP: embedding model drift.** Documents and queries must use the same embedding model (recording 39). The lesson did not repeat this rule in the semantic-search demo.
- Chapter 22 (13 Dec 2026: Transformer Evaluation Metrics, Hugging Face Pipelines, Embeddings, and Flux Access): **GAP: memory and precision.** The lesson did not cover reduced precision (fp16, bf16), CPU offload, or quantised weights, which are the usual ways to fit large diffusion models on smaller GPUs.
- Chapter 22 (13 Dec 2026: Transformer Evaluation Metrics, Hugging Face Pipelines, Embeddings, and Flux Access): **GAP: hosted spaces and paid compute.** The lesson showed a free hosted FLUX demo with a queue and a usage limit, and mentioned a paid cloud GPU service. It did not say how to estimate cost or set a spending limit. The lesson said a paid session keeps running until it is stopped and logged out. Check the billing settings before you start any paid session.
- Chapter 22 (13 Dec 2026: Transformer Evaluation Metrics, Hugging Face Pipelines, Embeddings, and Flux Access): **GAP: threshold calibration.** The lesson did not show how to calibrate a relevance threshold on labelled examples. Recording 37 covered the idea. Set the threshold from a labelled set, not by trial.
