# 13 Dec 2026: Transformer Evaluation Metrics, Hugging Face Pipelines, Embeddings, and Flux Access

**Lesson date:** 13 Dec 2026 (LMS index and the Drive folder "13thdec BERT EVAL METRICS")
**LMS recording:** 42 (transcript read to the end, 125,598 characters)
**Follows:** notes/2026-12-12-qkv-attention-bert-architecture-and-pretraining.md (recording 41)
**Covers:** what each language-model metric measures (perplexity, BLEU, METEOR, ROUGE and ROUGE-L, GLUE and SuperGLUE), the NLTK demo that scores a generated sentence, Hugging Face `pipeline` tasks (sentiment, zero-shot question answering, summarisation, named-entity recognition, extractive question answering, translation), sentence embeddings with cosine similarity, and an attempt to run FLUX through a gated model.

> **Legend.** ⚠️ **GAP** marks an important topic this lesson did not cover or left open. **Correction or clarification** marks a statement in the lesson that is wrong, loose, or needs a qualifier.
> **Transcript note:** some product names and counts in the room were approximate. The counts below come from the lesson's own screen and are time-dependent.

---

## 1. Which metric for which task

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

## 2. Perplexity

Perplexity measures how well a language model predicts a held-out sequence. It is the exponential of the average negative log-likelihood per token:

`perplexity = exp( -(1/N) * sum log p(token_i | previous tokens) )`

Lower is better. A perplexity of 1 means the model predicts every token with certainty. Higher means the model spreads its probability over many options.

The lesson's example: a model predicts the word after "I drink ___ every morning". If "coffee" gets 0.88 and "water" 0.79, the model is confident and the perplexity is low. If "coffee", "apple", "water" and "boil" all get about 0.82 to 0.85, the model is confused and the perplexity is high.

**Correction or clarification (the examples are not perplexity values).** The percentages in the lesson are illustrative probabilities for the next word, not perplexity scores. The perplexity is computed over a whole test set from these probabilities. Do not quote the example numbers as perplexity.

**Correction or clarification (the spoken error).** At one point the lesson said a model that is highly confident has "high quality", which means high perplexity. That is wrong. High confidence on the right word gives low perplexity, and low perplexity is good. The lesson corrected the direction in the same session, but the note should state it plainly.

**Correction or clarification (perplexity as "quality of generation").** The lesson described perplexity as a measure of text generation quality. Perplexity measures predictive fit on text, not how useful or correct the generated answers are. A model can have low perplexity and still produce false statements.

⚠️ **GAP: perplexity in practice.** The lesson did not cover how to compute perplexity with a library, or that perplexity values depend on the tokenizer. Two models with different tokenizers cannot be compared on perplexity directly.

---

## 3. BLEU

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

## 4. METEOR

METEOR matches words beyond exact form. It uses stems (for example, "running" and "runs"), synonyms from WordNet, and paraphrase matches, and it combines precision and recall. The lesson's demo showed a METEOR score of about 0.85 for the same pair where BLEU was near zero, because METEOR gives credit for the matching words and the order errors.

**Correction or clarification (the scale).** The lesson said METEOR is "85 percent". The METEOR score is between 0 and 1, so 0.85 is the right way to read it.

**Correction or clarification (the NLTK input).** The lesson passed the reference and candidate as lists of tokens. The NLTK METEOR function needs the WordNet data downloaded first (the lesson downloaded WordNet and a multilingual WordNet). Keep that setup step in the notes.

---

## 5. ROUGE and ROUGE-L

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

## 6. GLUE and SuperGLUE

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

## 7. Hugging Face pipelines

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

## 8. Sentence embeddings and semantic search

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

## 9. FLUX through a gated model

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

## 10. Student project: document intelligence with RAG evaluation

A student showed a document intelligence app built alone. The app chunks an uploaded document (with a chunk size up to about 2,000), stores embeddings in a vector database, answers questions with a relevance threshold, shows top-k results, and reports a RAG evaluation score.

The lesson's points on the demo:
- A high relevance threshold returns no answer when the stored score of the correct chunk is below it.
- A higher similarity score is not a guarantee that the chunk contains the answer. Two chunks can score 0.80 and 0.60, and the 0.60 chunk may hold the answer.
- The student's own explanation of the token count (six words in a sentence, so an embedding size below six is poor) is a misreading. The number of tokens and the embedding size are separate settings. The embedding size is fixed by the model (for example, 384 or 768), and the number of tokens is the input length.

**Correction or clarification (token count and embedding size).** The student and the lesson discussed token count and embedding dimension together. They are separate. A sentence with six words usually has more than six tokens after WordPiece. The embedding dimension is a property of the model, not of the sentence.

⚠️ **GAP: threshold calibration.** The lesson did not show how to calibrate a relevance threshold on labelled examples. Recording 37 covered the idea. Set the threshold from a labelled set, not by trial.

---

## 11. Concept summary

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

## 12. Self-test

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

## 13. Hands-on exercises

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

## 14. Source gaps and open questions

- The lesson date is from the LMS index. Confirm it.
- The lesson said fine-tuning, PEFT, LoRA and QLoRA would be covered next, then Azure and agentic AI. Recording 43 onward.
- The lesson said it would share the FLUX code and the RAG and transformer interview questions in Drive. Check.
- The lesson mentioned a paid cloud GPU service and an approximate minimum spend. The lesson itself was not sure of the figure. Do not quote it.
- Counts on the Hugging Face hub (for example, about 131,000 text-classification models and about 77,000 base models) were read from the live page during the lesson. They change daily.

---

## 15. Coverage checklist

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
