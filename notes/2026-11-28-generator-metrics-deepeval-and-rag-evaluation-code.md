# 28 Nov 2026: Generator Metrics (Answer Relevancy, Faithfulness, Hallucination, G-Eval) and a DeepEval Evaluation Walkthrough

**Lesson date:** 28 Nov 2026 (from the LMS index; confirm against the LMS header)
**LMS recording:** 38 (transcript read to the end; 137,456 characters)
**Follows:** notes/2026-11-27-multimodal-rag-chain-and-retrieval-evaluation-metrics.md (recording 37, retrieval metrics)
**Covers:** the generator metrics (answer relevancy, faithfulness, hallucination, and custom LLM-as-judge with G-Eval), a DeepEval walkthrough on a small RAG built on a 10-record CSV, the retrieval metrics applied with DeepEval, and a method for testing metrics with deliberately wrong outputs.

> **Legend.** ⚠️ **GAP** marks an important topic this lesson did not cover or left open. **Correction or clarification** marks a statement in the lesson that is wrong or too loose.

---

## 1. Where generator metrics sit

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

## 2. Answer relevancy

**Concept.** Answer relevancy asks whether the generated answer addresses the question. It is not about whether the answer is true.

The lesson described two ways to score it.

### 2.1 LLM-based

A judge model reads the question and the answer, splits the answer into statements, and marks each statement as relevant or not. The score is relevant statements divided by all statements.

Example from the lesson: two statements about RAG, both relevant. Score = 2 out of 2 = 1.

**Correction or clarification (judge and answerer).** The lesson said "the LLM judges its own answers". That happens only when the judge and the answering model are the same. A stronger or different model as judge is the usual setup, and the lesson recommended it for that reason.

### 2.2 Similarity-based (reverse question)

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

## 3. Faithfulness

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

## 4. Hallucination

**Concept.** Hallucination asks whether the answer contradicts the context. A contradiction is stronger than "not in the context".

**Formula used in the lesson.** Number of contradicted contexts divided by total contexts. A score of 0 is the target.

**Worked example in the lesson.** Three context chunks about AI. The answer repeated two of them in a way that contradicted the context, and matched one. Result: 2 contradictions out of 3 contexts, so hallucination = 2 out of 3.

**Key point.** A hallucination score of 0 with a faithfulness score of 1 is the ideal pair, as the lesson said.

**Correction or clarification (contradiction and absence).** Unsupported statements are not always contradictions. Faithfulness counts a statement as unsupported when it is missing from the context. Hallucination counts only statements that conflict with the context. A statement can lower faithfulness without raising hallucination.

**Correction or clarification (hallucination definition).** The lesson said hallucination is "generating something other than what it is supposed to be". The clearer definition is that the answer conflicts with the source. An off-topic answer (the lesson's example about an unrelated person) is an answer-relevancy failure first, and a hallucination only if it contradicts the context.

---

## 5. Custom LLM-as-judge with G-Eval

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

## 6. The small RAG used for the walkthrough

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

## 7. DeepEval: the test case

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

## 8. Testing metrics with deliberately wrong inputs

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

## 9. Retrieval metrics: the notes from this lesson

The lesson repeated the three retrieval metrics from recording 37, with DeepEval code:
- **Contextual precision.** Order of relevant chunks. Score falls when an irrelevant chunk sits above a relevant one.
- **Contextual recall.** Coverage of the expected answer. Score falls when a fact in the expected answer is not in the context.
- **Contextual relevancy.** Share of retrieved statements that are about the question.

**Correction or clarification (recall in the examples).** In one example the lesson said recall was 0.5 for a test case in which the forced context was about "NVIDIA chips", and then mentioned that the second test case "would have given the wrong one". Recall measures coverage of the expected answer, not whether the added context is wrong. A wrong statement added to the context lowers relevancy and precision more than recall.

---

## 10. Concept summary

1. Retrieval metrics (checkpoint 1) judge the context. Generator metrics (checkpoint 2) judge the answer.
2. Answer relevancy: does the answer address the question?
3. Faithfulness: is each claim in the context?
4. Hallucination: does the answer contradict the context?
5. G-Eval: a judge model scores against your own criteria.
6. Faithfulness can be 1 when the knowledge base is wrong. Check the indexing pipeline when that happens.
7. Force bad inputs to test a metric before trusting it.

---

## 11. Self-test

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

## 12. Hands-on exercises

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

## 13. Source gaps and open questions

- The lesson date is from the LMS index. Confirm it.
- The lesson's code and the reference PDF were shared in Drive for this date. Check them.
- The lesson mentioned RAGAS as another metrics library, and the synthesizer as a way to make test data. Neither was run here.
- The lesson said some LangChain packages conflicted with LangGraph, and the fix was to uninstall LangGraph for this code. Note the versions used before reusing this code.
- Student project demos were shown in the last 15 minutes (an email composer, a Streamlit deployment, and a text summariser with a length setting). They are not written up here.
- The lesson said the next session covers the remaining metrics and a short coding review, and then transformers and LoRA/QLoRA.

---

## 14. Coverage checklist

- [x] Recording 38 transcript read to the end.
- [x] Generator metrics: answer relevancy (two methods), faithfulness, hallucination, G-Eval.
- [x] DeepEval test case fields, metric parameters, forced-failure testing.
- [x] RAG walkthrough: documents, Chroma, threshold retriever, augmentation, chain.
- [x] Retrieval metrics recap, with the recall example correction.
- [x] Gaps: metric formulas per library, judge reliability, dataset size, threshold convention, LangGraph conflict, judge versions.
- [ ] Lesson date to confirm in the LMS.
- [ ] Drive code and reference PDF to check.
