# 27 Nov 2026: Multimodal RAG Chain (Augmentation and Generation) and Retrieval Evaluation Metrics

**Lesson date:** 27 Nov 2026 (from the LMS index; confirm against the LMS header)
**LMS recording:** 37 (transcript read to the end; 131,580 characters)
**Follows:** notes/2026-11-21-multimodal-rag-tables-images-summaries-and-multi-vector-retriever.md (recording 36)
**Covers:** the multimodal RAG chain (item getter, runnable lambda, augmentation prompt, retrieval chain, final chain), how retrieved text and images reach the model, a demo of student projects, then the three retrieval metrics (contextual precision, recall and relevancy). The generator metrics and the RAGAS and DeepEval code were deferred to the next lesson (28 Nov).

> **Legend.** ⚠️ **GAP** marks an important topic this lesson did not cover or left open. **Correction or clarification** marks a statement in the lesson that is wrong or too loose.

---

## 1. The whole multimodal RAG flow in one picture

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

## 2. Item getter

An item getter pulls one key out of a dictionary. In the chain, the question is one key and the retrieved context is another key. The chain passes a dictionary between steps, and each step picks the value it needs.

Example: a dictionary holding the question under `input` and the context under `context`. An item getter for `input` returns the question only.

**Correction or clarification (wording).** The lesson presented the item getter as the way "to extract a value from a dictionary". It is the standard `itemgetter` helper from Python's `operator` module, used as a LangChain step. It returns one value and passes nothing else along.

---

## 3. Runnable pass-through and runnable lambda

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

## 4. The multimodal prompt function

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

## 5. Retrieval chain and final chain

Two chains are built and joined:
- **Retrieval chain:** takes the question, sends it to the multi-vector retriever, then runs the split function from recording 36. Its output is a dictionary with text, tables and images separated.
- **Final chain:** a pass-through that assigns `context` from the retrieval chain, then passes the dictionary to the prompt function, then to the chat model, then to the string output parser.

The chains are created first and called later. Creating them does not run any model call.

**Correction or clarification (the chain runs on invoke).** Building a chain does not call the model. Calls happen on `invoke` or `batch`. The lesson said this in passing. It matters for cost, because a cell that only builds chains costs nothing.

---

## 6. Testing the chain: what worked, what did not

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

## 7. Similarity scores, top K and thresholds

The lesson's worked example had five chunks with scores such as 0.23, 0.40, 0.65, 0.68 and 0.57. The retriever orders them by score, then keeps the top K. A threshold removes any item below a set score.

The lesson suggested that a score above about 0.5 or 0.6 might be a good sign. That is a starting point only. A threshold is a project choice, set from a test set of questions with known answers.

**Correction or clarification (lower score).** One line in the lesson said "lower similarity score means..." and then described closeness. For cosine similarity a higher score means closer. A lower distance means closer. Check which measure the vector store returns before setting a threshold.

⚠️ **GAP: calibrating the threshold.** The lesson did not show how to pick the number. Build a small set of questions, record which chunks should match, then choose the threshold that keeps the right chunks.

---

## 8. Why the lesson said "not a complete project yet"

The lesson said multimodal RAG takes weeks, not hours, because each step (loading, summarising, storing, retrieving, filtering, augmenting, generating, evaluating) can fail in its own way. Start with simple RAG on one or two short PDFs. Then move to the multimodal version. The lesson also advised against large PDFs because they cost tokens and time in Colab.

⚠️ **GAP: cost and runtime.** The lesson said free Colab runs out of memory and GPU time quickly. Track the number of model calls per run. Indexing calls the model once per summary, and each query costs at least one embedding call and one chat call.

---

## 9. Retrieval evaluation metrics: the checkpoints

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

## 10. The three retrieval metrics

The retrieval metrics are contextual precision, contextual recall and contextual relevancy. The lesson said some books call them retrieval precision, retrieval recall and retrieval relevancy. Those names mean the same thing here.

Each metric needs labelled data, which is a question with its expected answer (the ground truth). The ground truth and the threshold are set by the developer, with the client, before deployment. They are testing measures, not user-facing ones.

| Metric | Question it answers | Formula used in the lesson |
|---|---|---|
| Contextual precision | Are the relevant chunks ranked above the irrelevant ones? | Sum over K of (relevant count up to K divided by K) times the relevance of chunk K, divided by the total number of relevant chunks |
| Contextual recall | Did the retrieved chunks contain the facts the expected answer needs? | Expected-answer statements supported by the retrieved context, divided by all statements in the expected answer |
| Contextual relevancy | How much of the retrieved content is relevant to the question? | Relevant statements in the retrieved context, divided by all statements in the retrieved context |

### 10.1 Contextual precision

**Concept.** The retriever returns a ranked list. Precision rewards putting relevant chunks near the top.

**Worked example in the lesson.** Five chunks were retrieved for the question "Who is PM Modi?". Chunks 1 and 3 answer the question. The others are about other facts. Relevance per position is 1, 0, 1, 0, 0.
- Position 1: relevant, so the term is (1 out of 1) times 1 = 1.
- Position 2: not relevant, so the term is 0.
- Position 3: relevant, and two relevant chunks have appeared by then, so the term is (2 out of 3) times 1 = 0.667.
- Positions 4 and 5: not relevant, so the term is 0.
- Sum of terms = 1.667. Total relevant chunks = 2. Contextual precision = 1.667 divided by 2 = 0.833.

**Correction or clarification (rounding).** The lesson gave the result as 0.835. Dividing 1.667 by 2 gives 0.833. The difference is rounding, but in an interview write 0.833.

**Correction or clarification (order).** The lesson said that precision only checks order. Precision checks whether relevant items appear before irrelevant ones. It does not check whether all relevant items are present (that is recall) or whether they answer the question well (that is relevancy).

### 10.2 Contextual recall

**Concept.** Recall asks whether the retrieved context contains what the expected answer needs. It is measured per statement in the expected answer.

**Worked example in the lesson.** The expected answer has two statements. One is supported by the retrieved chunks and the other is not. Recall = 1 out of 2 = 0.5.

**Correction or clarification (denominator).** The lesson described recall as "correct attributable statements divided by total chunks". The denominator is the number of statements in the expected answer, not the number of chunks. The lesson later corrected this in its examples, and the formula above is the one to use.

**Correction or clarification (splitting statements).** The lesson split the expected answer into statements at full stops. That is a simplification. Evaluation libraries usually use a language model to split and judge statements. Use full stops for a quick check, and use an LLM judge when you need a reliable score.

### 10.3 Contextual relevancy

**Concept.** Relevancy asks whether the retrieved content is relevant to the question, statement by statement. It does not care about order.

**Worked example in the lesson.** The retrieved context had five statements. Three were relevant to the question "What is RAG?". Two were not (one about vector databases in general, one about another architecture). Relevancy = 3 out of 5 = 0.6.

**Correction or clarification (the question sets relevance).** A statement can be true and still be irrelevant. The lesson's example was "Ravi works in HR" for a question about Ravi's salary. The statement is factual, but it does not answer the question. Judge relevance against the question, not against the facts.

### 10.4 How the three differ

- **Precision:** the order of relevant chunks.
- **Recall:** whether the needed information was retrieved at all.
- **Relevancy:** how much of what was retrieved is about the question.

The lesson used a recipe example. Recall asks whether all the ingredients for the dish are present. Relevancy asks how many of them the dish needs. Precision asks whether the ingredients are placed in the order they will be used.

**Correction or clarification (similarity and context).** The lesson said that the similarity score decides which chunks become context. The score ranks chunks, and the retriever (with top K or a threshold) decides which chunks become context. Context is the set that goes to the model. Keep these separate in an interview.

⚠️ **GAP: ground-truth data.** Every retrieval metric needs a question set with expected answers. The lesson did not show how to build one. Start with 20 to 30 questions, each with the expected answer and the chunk that should be retrieved.

---

## 11. Concept summary

1. The query side is retrieval, then splitting, then augmentation, then generation.
2. Item getter and runnable helpers move values through the chain. Runnable lambda wraps a Python function.
3. The augmentation prompt is one multimodal human message: text, tables and images together.
4. Image splitting does not check relevance. Add filtering by score or top K before generation.
5. Retrieval metrics: precision (order), recall (coverage of the expected answer), relevancy (share of retrieved content that is about the question).
6. Metrics are developer tests against a ground truth set by the team, before deployment.
7. Generation metrics come next.

---

## 12. Self-test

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

## 13. Hands-on exercises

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

## 14. Source gaps and open questions

- The lesson date is from the LMS index. Confirm it.
- The project demos (email composer, content summariser with a Pydantic schema, and an AI writer) were shown in this session. Those demos are not written up here.
- The student question about news returning unrelated images is covered in section 6.
- The lesson promised a Word document with worked examples for the three metrics. Check Drive for that file.
- The generation metrics (faithfulness, answer relevancy, hallucination) and the RAGAS and DeepEval code are for 28 Nov. See the next note.

---

## 15. Coverage checklist

- [x] Recording 37 transcript read to the end.
- [x] Multimodal chain: item getter, runnable helpers, prompt function, retrieval chain, final chain.
- [x] Test results, and the image-splitting gap.
- [x] Similarity scores, top K, thresholds, with the cosine-direction correction.
- [x] Retrieval checkpoints and the three retrieval metrics, with the rounding and denominator corrections.
- [x] Gaps: relevance filtering, threshold calibration, ground truth, cost and runtime.
- [ ] Lesson date to confirm in the LMS.
- [ ] Drive Word document with worked examples to check.
