# 14 Nov 2026: Retrievers, Similarity Search, and the RAG Architecture

**Lesson date:** Sat 14 Nov 2026 (the instructor's remark in the transcript refers to 14 November). The LMS index says 13 to 14 Nov. Confirm against the LMS header.
**LMS recording:** 33 (transcript 146,324 characters, read to the end). The class continued the next day for doubts; that part is not in this recording.
**Follows:** notes/2026-11-01-text-splitters-embeddings-and-vector-stores.md (recording 32)
**Covers:** what a retriever is, similarity search (cosine, Euclidean, dot product), `top_k`, `similarity_search` vs `as_retriever`, the reason for RAG (private data and hallucination), the two RAG pipelines (indexing and retrieval-augmentation-generation), and the calls made in each.

> **Legend.** ⚠️ **GAP** marks an important topic the class did not cover. **Correction or clarification** marks a statement that is wrong or too loose.

---

## 1. Where the retriever sits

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

## 2. Similarity search and its measures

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

## 3. Top-k retrieval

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

## 4. Keyword search and similarity search

The instructor compared a keyword search for "fruits" with a similarity search for "which fruits do I like?" over three sentences:
- "I love eating apples."
- "I enjoy eating mangoes."
- "Fruit grows on trees."

A keyword search matches the word "fruit" and returns only the third sentence. A similarity search compares meaning and returns the first two as the closest matches.

The point: embeddings match meaning, not exact words. Keyword matching misses synonyms and paraphrases.

---

## 5. `similarity_search` vs `as_retriever`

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

## 6. Where the distance measure is set

The instructor said the distance measure (cosine, Euclidean or dot product) is set when the vector store is defined, not in the retriever code. This is right in general, but the class did not name the default.

**Correction or clarification (store defaults).** In LangChain's FAISS wrapper, the default index uses Euclidean (L2) distance, and cosine needs normalised vectors or a different setup. Chroma's default is also squared L2; cosine is chosen when the collection is created (for example, with the `hnsw:space` metadata set to `cosine`). Defaults differ between stores and versions, so check the current docs. The class's FAISS example therefore ranked by Euclidean distance, not cosine.

⚠️ **GAP: score interpretation.** Euclidean gives a distance (lower = better), while cosine gives a similarity (higher = better). The sort order is opposite. Mixing them up gives wrong rankings. The class did not state this.

---

## 7. Why RAG exists

The instructor's reasons:
1. **Private data.** A general LLM has not seen an organisation's internal documents (for example, an HR policy or an internal audit report). It cannot answer from them without help.
2. **Hallucination.** Without a source, a model may generate a plausible but wrong answer. Giving the model the right source text reduces this.

The instructor said RAG retrieves from a given source, not from the open web. This is the core idea.

**Correction or clarification (training data vs live web).** The instructor said an LLM "gets its data from the whole web". A model learns patterns from training data collected before a cut-off date. It does not browse the web on each question, unless a tool does that. Say "training data" in interviews.

**Correction or clarification (hallucination).** The instructor said RAG "prevents hallucination". RAG reduces hallucination when the right chunks are retrieved and the model follows the instruction to answer only from them. It does not remove hallucination. A wrong retrieval, or a model that ignores the context, can still give a wrong answer. Say "reduces" in interviews.

**Correction or clarification (the job-search and sick-leave examples).** The instructor gave two examples: internal audit reports and the number of jobs posted. The sick-leave answer ("12 per month") was an illustration of a generic answer, not a fact. Do not quote it as a real policy.

---

## 8. The RAG architecture: two pipelines

RAG has two pipelines.

```mermaid
flowchart TB
    subgraph Indexing pipeline: build the knowledge base, rerun when the source changes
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

### Indexing pipeline

- Also called "building the knowledge base".
- Steps: load the source, split it, embed the chunks, and store the vectors with their metadata.
- Runs once, and again whenever the source changes.
- Makes one embedding call per chunk.

### Retrieval-augmentation-generation pipeline

- Runs on every user question.
- **Retrieval:** embed the question (one embedding call), search the store, return the top-k chunks.
- **Augmentation:** build a prompt from a system instruction, the retrieved chunks (the "context"), and the question.
- **Generation:** the chat model (one generation call) writes the answer from the augmented prompt.

**Correction or clarification.** The instructor said the indexing pipeline is "one-time". It runs once per document set and again only when the source changes. The class also said it is an expensive step if repeated often, which is correct.

**Correction or clarification (what augmentation means).** The instructor said augmentation is "prompt engineering". Augmentation is the step that adds the retrieved context to the prompt. Prompt engineering is one part of building that prompt. Keep the two terms separate.

**Correction or clarification (retrieval is not generation).** RAG makes three model calls in total: one for each chunk at indexing time, one for the question, and one for the answer. The question and chunk calls use the embedding model. Only the last uses a chat model.

### How to explain RAG in an interview (from class)

1. RAG has two pipelines: indexing and retrieval-augmentation-generation.
2. Indexing builds the knowledge base: load, split, embed, store.
3. At question time: embed the question, retrieve the top-k chunks, augment the prompt with them, and generate the answer.
4. Tell the model to say "I don't know" when the context does not contain the answer.
5. Keep the terms "knowledge base" and "context" in the answer.

---

## 9. Concept summary

1. A retriever returns the most relevant stored chunks for a query. It is a reusable component.
2. Similarity search uses cosine similarity (1 same, 0 unrelated, -1 opposite), Euclidean distance (smaller is closer), or dot product.
3. `top_k` returns the k best matches. It saves tokens and cost.
4. `as_retriever` makes a reusable retriever object. `similarity_search` returns documents directly.
5. Retrieval uses an embedding model. Generation uses a chat model.
6. RAG reduces hallucination and lets a model use private data.
7. Indexing pipeline: load, split, embed, store. Retrieval-augmentation-generation pipeline: embed question, retrieve, augment, generate.
8. The model should say "I don't know" when the context does not answer the question.

---

## 10. Self-test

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

## 11. Hands-on practice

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

## 12. Source gaps and open questions

- The date (14 Nov) comes from the transcript. The LMS index says 13 to 14 Nov.
- The class ended with a promise to answer doubts the next day. That session is not in this recording.
- The screenshot of the architecture diagram was mentioned. Check Drive for the image and the Excel version.
- The class ran a PDF example (with a question about factorial). Check Drive for the code, and compare the default distance measure with section 6.
- The instructor said the RAG coding would take at least three sessions. Recording 34 starts the RAG architecture in detail.

---

## 13. Coverage checklist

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

## 14. References

- LangChain retrievers: https://python.langchain.com/docs/concepts/retrievers/
- LangChain vector stores: https://python.langchain.com/docs/concepts/vectorstores/
- FAISS (distance metrics and index types): https://github.com/facebookresearch/faiss/wiki
- Cosine similarity: https://en.wikipedia.org/wiki/Cosine_similarity

Check these pages for current class names, defaults and distance options before you cite them.
