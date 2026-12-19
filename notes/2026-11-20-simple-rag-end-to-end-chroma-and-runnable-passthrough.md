# 20 Nov 2026: Simple RAG End to End (Chroma, Retriever, Augmentation, RunnablePassthrough) and the Unstructured PDF Loader

**Lesson date:** 20 Nov 2026 (the LMS index entry; the transcript has no date. Confirm against the LMS header.)
**LMS recording:** 35 (transcript 147,850 characters, read to the end)
**Follows:** notes/2026-11-15-tokenization-loaders-and-code-markdown-token-splitters.md (recording 34)
**Covers:** setting up the Colab environment; a JSON and a PDF source; loading and chunking; `extend` vs `append`; building a Chroma vector store with the `hnsw:space` setting; the persist directory; retriever configuration; the augmentation prompt; the `RunnablePassthrough` bridge; and the start of the multimodal section (unstructured PDF loader with `hi_res`, image and table extraction, and title-based chunking).

> **Legend.** ⚠️ **GAP** marks an important topic the class did not cover. **Correction or clarification** marks a statement that is wrong or too loose.
> **Transcript note:** the transcript mishears some names. "Gemini 3.8 Flash" is most likely a Gemini Flash model name (the instructor's exact model is unclear). Check the Colab notebook for the exact model.

---

## 1. The simple RAG pipeline in one picture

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

## 2. Setup in Colab

- Install LangChain, LangChain community, LangChain OpenAI, Chroma, a text-splitter package, `gdown` (to download from Google Drive), and `pypdf`.
- Pin versions. The instructor said the newest releases of LangChain, OpenAI and Chroma did not work together in the week of the class, so he hardcoded versions for the course. Use the pinned versions in the course requirements file.
- Use the OpenAI key from a Colab secret or an environment variable. Do not write it into a cell.

**Correction or clarification (key handling).** The class pasted the key into the notebook. For a shared notebook, store the key in Colab's secrets panel or an environment variable and never commit it. The earlier 19 Dec note has the grep check for `Google-key prefix`-style keys; the same caution applies to OpenAI keys (`sk-`).

**Correction or clarification (key error).** The instructor said that after repeated use an OpenAI key can start failing, and that a new key fixes it without new payment. Check the error message first. A wrong key, extra spaces, or an expired project key each have different fixes.

⚠️ **GAP: dependency pinning.** The class did not show the exact versions. Record them in a `requirements.txt` next to the notebook, so the next session starts from the same setup.

---

## 3. Sources

The class used two sources:
- A JSON file of Wikipedia-style entries. Each object has an `id`, a `title` and a list of `paragraphs`.
- Four PDFs: the Transformer paper ("Attention Is All You Need"), a CNN paper, a ResNet paper, and a Vision Transformer paper.

Sources come in a zip file that the notebook downloads with `gdown`.

---

## 4. JSON loading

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

## 5. PDF loading and chunking

The class wrote a function `create_simple_chunks(file_path, chunk_size, chunk_overlap)`:
1. Loads the PDF with the PDF loader.
2. Splits it with `RecursiveCharacterTextSplitter` (chunk size 3,000, overlap 300).
3. Returns the list of chunks.

It then looped over the four PDF paths with `glob("*.pdf")` and used `extend` to add each file's chunks to one list.

**Correction or clarification (chunk size rule).** The instructor said 300 is "10% of the chunk size". That is correct (300 of 3,000), and it is a common starting point, not a rule. Test with your own documents.

### 5.1 `extend` vs `append`

- `append(x)` adds `x` as one item. If `x` is a list, you get a list inside a list.
- `extend(x)` adds each item of `x` separately.

Because the function returns a list of chunks, `extend` keeps the result as one flat list. This is what LangChain expects.

**Correction or clarification (`extend` is correct here).** The class was right. The class did not chunk the JSON entries, because they are short. That is a judgement, not a rule. Chunk any entry that is longer than the chunk size.

---

## 6. Combining sources

The JSON documents and the PDF chunks are combined into one list called `total_docs`. This is the only input to the indexing step.

**Correction or clarification (one list is not required by Chroma).** The instructor said you "cannot pass two different things into RAG for indexing". Chroma can take several collections, or add documents in several calls. One list is a simplicity choice, not a requirement.

---

## 7. Building the Chroma store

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

### 7.1 Persist directory and re-runs

- On Colab, the directory is temporary. It is wiped when the runtime is reset.
- The instructor said that creating the database again adds the documents again, and that repeated creation can produce duplicate hits.

**Correction or clarification (duplicates).** The class said running creation twice "adds" and "duplicates" the records. Whether it duplicates depends on the call. `from_documents` on an existing collection can add the same chunks again. Use stable IDs and `upsert` (or the store's update call) so re-runs do not duplicate.

**Correction or clarification (`add` vs `upsert`).** The class said `add` creates new records and `upsert` updates existing ones. That is the general idea. Check the current Chroma docs: adding an ID that already exists may raise an error in recent versions, and `upsert` replaces the record with that ID.

⚠️ **GAP: stable chunk IDs.** The class did not show how to give each chunk a stable ID (for example, a hash of the source and chunk index). Without it, re-indexing cannot update one record safely. This is needed before the project runs twice.

⚠️ **GAP: deleting and resetting collections.** The instructor mentioned deleting a collection and resetting the whole client, but did not run the code. Study the Chroma client's delete and reset calls and their effect on a shared store.

---

## 8. Loading the store and making a retriever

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

## 9. Augmentation prompt

The class wrote a chat prompt template. Its system instruction said:
- Answer using only the retrieved context.
- If the answer is not in the context, say "I'm sorry, but I don't know".
- Do not invent information.
- Write in clear, simple language.

Placeholders: `{context}` (the formatted retrieved chunks) and `{question}`.

**Correction or clarification (prompting does not stop all hallucination).** The instructor said the prompt "solves" the problem of answers from outside the source. The prompt makes the model less likely to use general knowledge, but it does not guarantee it. Test with questions the source cannot answer.

---

## 10. The chain and `RunnablePassthrough`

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

### 10.1 Test results shown in class

- A question about machine learning for a non-technical reader was answered in simple language from the sources.
- A question about transformers in Hindi, Telugu and Bengali produced "I'm sorry, but I don't know". The instructor said this shows the prompt rule working, because the source did not cover that request.
- Before the augmentation prompt was added, a recipe question (vegetarian biryani) returned a web-style answer that was not in the documents. The instructor called this hallucination.

**Correction or clarification (what the biryani answer was).** The instructor said the answer came from "generic web data". The model answered from its training data, not a live web search. Say "general knowledge" or "training data". (Also covered in the 14 Nov note.)

---

## 11. Multimodal RAG preview

The class introduced two types:
- **Simple RAG**: text only.
- **Multimodal RAG**: a PDF with text, images (charts and figures) and tables.

The method for multimodal RAG: convert images and tables into text (a summary or caption), then embed everything as text. The instructor's example: a chart of fires per year, where a question asks for the number of fires in 2015. A summary of the chart or table makes that number retrievable.

**Correction or clarification (summaries are not the only option).** The instructor said images and tables must be turned into text. Other methods embed images directly with a multimodal embedding model, or keep the table as structured data and query it. The summary method is the one shown here, and it is a practical choice, not the only one.

---

## 12. Unstructured PDF loader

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

## 13. Concept summary

1. Indexing: load, chunk (3,000 with 300 overlap), embed with `text-embedding-3-small`, persist in Chroma with cosine.
2. Retrieval: similarity retriever with `k=5`. Nothing is retrieved until a question is asked.
3. Augmentation: a prompt that asks the model to answer only from context and to say "I don't know" otherwise.
4. Chain: `RunnablePassthrough` keeps the question for the prompt. It does not store memory.
5. `extend` keeps a flat list; `append` nests it.
6. Creating the Chroma store runs the embedding model for every chunk; persist it and reload it.
7. Multimodal RAG turns images and tables into text summaries before indexing.
8. The unstructured PDF loader with `hi_res`, `infer_table_structure` and `by_title` gives sections and tables in one pass.

---

## 14. Self-test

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

## 15. Hands-on exercises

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

## 16. Source gaps and open questions

- The class date is 20 Nov from the LMS index. The transcript has no date.
- The class said table and image handling would continue the next day. Check recording 36 for that.
- The model name the instructor said (Gemini "3.8 Flash") is a transcription issue. Check the notebook.
- The Drive folder with the sources and the notebook copy should be checked.

---

## 17. Coverage checklist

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

## 18. References

- LangChain Chroma integration: https://python.langchain.com/docs/integrations/vectorstores/chroma/
- Chroma distance functions and HNSW settings: https://docs.trychroma.com/
- LangChain LCEL and RunnablePassthrough: https://python.langchain.com/docs/concepts/lcel/
- Unstructured PDF partitioning and chunking: https://docs.unstructured.io/

Check these pages for current class names and parameters before you cite them.
