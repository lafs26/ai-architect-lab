# 1 Nov 2026: Text Splitters, Embeddings, and Vector Stores (FAISS)

**Lesson date:** Sunday 1 Nov 2026 (inferred from the transcript: the opening says "happy November" and the class is on the Rajyotsava holiday. The LMS index says 31 Oct. Confirm against the LMS header.)
**LMS recording:** 32 (transcript 141,329 characters, read to the end). The LMS title is not set; the transcript opens with "text splitters".
**Follows:** notes/2026-10-30-langchain-output-parsers-pydantic-and-document-loaders.md (recording 31)
**Covers:** why documents must be split, chunk size and chunk overlap, the character and recursive character splitters, splitting a PDF, embeddings (`embed_query` and `embed_documents`), OpenAI embedding models and dimensions, and a FAISS vector store with a similarity search.

> **Legend.** ⚠️ **GAP** marks an important topic the class did not cover. Each gap has a short explanation so you can study it. A **Correction or clarification** label marks a statement that needs fixing or more precision.

---

## 1. Why split at all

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

## 2. Chunk size and chunk overlap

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

## 3. Character text splitter

`CharacterTextSplitter` splits on one separator, then merges pieces up to the chunk size.

The class showed that with no separator and a chunk size of 5, the splitter cuts mid-word ("ARTIF", "ICIAL"). This damages meaning.

**Correction or clarification.** The instructor said the character splitter splits on a new line by default. In the LangChain version used in class, the default separator is a blank line (`"\n\n"`), not a single new line. Check the current docs. When a separator is given, the splitter uses it first and the chunk size second, so a separator can produce chunks that are far smaller or larger than the chunk size. This is what the class showed.

---

## 4. Recursive character text splitter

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

## 5. Splitting a PDF

The class used the same Python PDF from recording 31. The steps:
1. Load the PDF with `PyPDFLoader`. The result is 43 documents (one per page).
2. Create a `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)`.
3. Call `split_documents(docs)`, not `split_text`. `split_text` works on a plain string. `split_documents` works on the list of `Document` objects and keeps their metadata.
4. The result is 77 documents.

Metadata is copied to each chunk. The page number may change, but the source file name stays the same. This is what lets a later answer say which file and page a fact came from.

**Correction or clarification.** The instructor said that a page can become one chunk or three, depending on content. This is correct for the recursive splitter. A page shorter than the chunk size can stay as one chunk, and a long page is split. Some chunks may hold text from one page only. Check the metadata before you assume a chunk comes from one page.

⚠️ **GAP: chunk ids and deduplication.** The class did not show how to give each chunk an id. In production you need stable ids so you can update or delete a chunk when the source changes, and so that duplicate chunks from re-running the pipeline are not stored twice.

---

## 6. Embeddings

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

### embed_query and embed_documents

| Method | Input | Output | Use it for |
|---|---|---|---|
| `embed_query(text)` | One string | One vector | The user's question |
| `embed_documents(list)` | A list of strings | A list of vectors | The chunks in the knowledge base |

The instructor explained this distinction. In the class code, the documents were embedded with the documents method, and the query with the query method.

**Correction or clarification.** Use the method names that match the current LangChain embedding interface, and check the docs before writing them down.

### OpenAI embedding models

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

## 7. Vector stores and FAISS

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

### Save and load

The class saved the store to a local folder (`save_local`). The folder has an index file and a pickle file. The instructor said you cannot read them directly.

**Correction or clarification (security).** A pickle file can run code when it is loaded. Load a FAISS store only from a source you trust. Do not load a pickle file someone else sent you. Newer library versions require you to opt in to loading pickle files. Check the current FAISS integration docs.

### Similarity search

The class searched the store for "explain AI" and got back the chunk about artificial intelligence, although the words differ. It also searched for "unsupervised learning" and "NLP", and got results that were not in the stored text. The instructor said this shows that retrieval must be controlled. A nearest-vector search always returns something, even when nothing relevant exists.

⚠️ **GAP: relevance thresholds and no-answer handling.** The class showed that the search always returns the top-k results. It did not show how to reject results that are not relevant enough (for example, with a score threshold), or how to tell the model to say "not found". This is the next topic and is central to RAG answer quality.

**Correction or clarification.** The instructor said that similarity search "finds the vectors close to each other, which have the same meaning". Closeness is a measure of similarity in the embedding space. It does not guarantee the same meaning. Describe it that way in an interview.

⚠️ **GAP: vector store index types.** FAISS offers index types (for example, flat index for exact search and approximate indexes for large data). The class used the default. For large collections, index choice affects speed and recall. Study this when you reach scale questions.

---

## 8. Concept summary

1. A loader returns one document per page or file. Large documents must be split before embedding.
2. Chunk size is a limit. Chunk overlap repeats text between chunks to keep context. Both are settings you choose and then test.
3. The character splitter uses one separator. The recursive splitter uses a list of separators from paragraph to character.
4. `split_documents` keeps metadata. `split_text` works on plain strings.
5. An embedding model turns text into a fixed-length vector. Different models give different vectors and lengths.
6. `embed_query` embeds a single question. `embed_documents` embeds a list of chunks.
7. A vector store holds vectors, text and metadata, and returns the nearest vectors for a query.
8. Similarity search always returns results. Relevance control is a separate step.

---

## 9. Self-test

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

## 10. Hands-on practice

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

## 11. Source gaps and open questions

- The date (1 Nov, inferred) needs checking against the LMS. The index says 31 Oct.
- The class did not show the complete splitting code. The instructor said the code is in Drive. Check the Drive folder for the splitter and FAISS code and compare it with sections 4 and 7.
- The instructor said ChromaDB would come later in the RAG sessions. Not covered here.
- The instructor said retrievers come next, after the festival break. The retrieval topics are planned for recording 33.

---

## 12. Coverage checklist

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

## 13. References

- LangChain text splitters: https://python.langchain.com/docs/concepts/text_splitters/
- LangChain embedding models: https://python.langchain.com/docs/concepts/embedding_models/
- LangChain vector stores: https://python.langchain.com/docs/concepts/vectorstores/
- OpenAI embeddings guide: https://platform.openai.com/docs/guides/embeddings
- FAISS: https://github.com/facebookresearch/faiss

Check these pages for current class names, defaults and pricing before you cite them.
