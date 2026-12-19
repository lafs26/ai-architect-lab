# 21 Nov 2026: Multimodal RAG Pre-processing (Tables, Images, Summaries) and the Multi-Vector Retriever

**Lesson date:** 21 Nov 2026 (inferred from the LMS index; the transcript has no date, so confirm against the LMS header)
**LMS recording:** 36 (transcript read to the end)
**Follows:** notes/2026-11-20-simple-rag-end-to-end-chroma-and-runnable-passthrough.md (recording 35)
**Covers:** table handling (HTML to Markdown), image extraction and Base64 encoding, LLM summaries for tables, text and images, the two-store design (Chroma for summaries, Redis for raw content), the multi-vector retriever, rendering images back from Base64, and separating retrieved results into text, tables and images.

> **Legend.** ⚠️ **GAP** marks an important topic this lesson did not cover. **Correction or clarification** marks a statement in the lesson that is wrong or too loose.
> **Transcript note:** the Colab notebook is the source of truth for names and parameters. The auto-generated transcript mis-hears some words (for example, "Base64 URL" where it means a Base64 string). Check names in the notebook.

---

## 1. Where this lesson sits in the pipeline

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

## 2. Tables: HTML to Markdown

The unstructured loader keeps each table's structure as HTML in the element metadata (`text_as_html`). The text field of the same element is a flat string. The pipeline works in three steps:
1. Split the elements by category. `Table` elements form one group and everything else (text) forms another.
2. Convert each table's HTML into Markdown with a helper function.
3. Keep both the original table and the Markdown version.

In this lesson's example the loader produced five text chunks and two tables.

**Correction or clarification (categories).** The lesson called the non-table elements "composite elements". The element category (`Title`, `NarrativeText`, `Table`, `Image` and so on) is what separates tables from text. Filter on the category, not on a chunk's shape.

⚠️ **GAP: checking converted tables.** The lesson did not check the Markdown output against the source. Merged cells and multi-line cells often lose their layout in Markdown. Check at least one complex table by eye.

---

## 3. Images: extraction and why we summarise them

The loader saves the images as files in a `figures` folder. The pipeline lists them and filters to image files. In the example there were five image files.

A raw image cannot be searched with a text-embedding model, so the pipeline makes a text summary of each image and searches on that. A summary of a bar chart contains words such as "bar chart", "acres burned", and the years shown, and those are the words a user's question is likely to use.

**Correction or clarification (summary versus direct embedding).** The lesson said that embedding images directly is "not the right approach". That is a design choice, not a rule. Multimodal embedding models that place images and text in one vector space exist, and they cost more. The summary approach works with ordinary text embedding models. In an interview, present both options and say why you chose one.

⚠️ **GAP: multimodal embedding models.** The lesson did not show one of these models or compare its cost and quality with the summary approach.

---

## 4. Passing an image to a vision model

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

## 5. Summaries: the prompts and the chains

### 5.1 Text and table summaries

The summary prompt asks the model to write a summary that is useful for search, not for a reader. The chain is a prompt, then a chat model, then a string output parser. The lesson ran the chain over all items with `.batch(...)` and `max_concurrency=5`.

The lesson's counts were five text summaries and two table summaries.

**Correction or clarification (batch concurrency).** `max_concurrency=5` limits how many model calls run at the same time. It protects rate limits and speeds up the run. It does not change the quality of the summaries.

### 5.2 Image summaries

A helper function takes the Base64 string and the prompt, builds a LangChain `HumanMessage` with a text part and an image part, and calls the chat model. A loop runs the helper over every image file and keeps two lists:
- `image_base64_list`: the original images in Base64.
- `image_summaries`: the summary text for each image.

The lesson used a bar chart of acres burned and fires per year as an example. A question about one year could match the summary, and the original image could then be shown to the user.

**Correction or clarification (example values).** The numbers quoted in the example are not checked here. Do not reuse them. Check any figure against the source image.

⚠️ **GAP: summary quality checks.** The lesson did not score the summaries against the images. Check a sample by hand, especially numbers and axis labels, because a model can misread them.

---

## 6. Why two stores: Chroma for summaries, Redis for raw content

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

## 7. Building the multi-vector retriever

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

## 8. Testing the retriever

The test asked a question about wildfire trends and acres burned. The retriever returned four documents, two of them images. The number of results depends on the limit set in the test, and the lesson set it to five.

The lesson passed `k` in the invoke call for testing. It said the cleaner approach is to set the number of results on the retriever itself, through its search arguments, which was the approach from the earlier session.

To display an image, the helper decodes the Base64 string back to bytes in memory with `BytesIO` and opens the bytes with Pillow. Nothing is written to disk. `BytesIO` is an in-memory byte buffer. It is not a cache.

**Correction or clarification (what the user sees).** The retriever returns raw items to the application. The application decides how to show them. A Base64 string is not something a user can read, so show the decoded image, and show text and tables in readable form.

---

## 9. Separating retrieved results: text, tables, images

After retrieval, each item is text, a table or an image. The lesson separates them in two steps:
1. Check whether a string is a valid image. The check uses a regular expression for Base64 characters, then decodes the string and checks the image type.
2. Put images in one list and everything else in another.

**Correction or clarification (how to detect an image).** A regular expression on Base64 characters is not enough, because ordinary text can look like Base64. Decoding the bytes and checking the file signature is more reliable. A JPEG starts with the bytes `FF D8 FF` and a PNG starts with `89 50 4E 47`. The most reliable option is to record the type when you index the item.

⚠️ **GAP: storing the type.** Store `type: image | table | text` in the metadata at indexing time. Then the separation step reads a field, and no guessing is needed at retrieval time.

---

## 10. Concept summary

1. Multimodal RAG turns each element into a text summary, and it embeds the summaries.
2. Tables come out of the loader as HTML in metadata. Convert them to Markdown before summarising.
3. Images are read as bytes, encoded as Base64, and sent with a prompt to a vision-capable chat model.
4. Summaries go to the vector store. Raw items go to the document store. A shared ID links them.
5. The multi-vector retriever searches the summaries and returns the raw items.
6. Before generation, separate the results into text, tables and images.
7. The LLM in this pipeline is a summariser. The final answer comes later.

---

## 11. Self-test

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

## 12. Hands-on exercises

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

## 13. Source gaps and open questions

- The lesson date is inferred. Confirm it in the LMS.
- The lesson said the code would be uploaded later with comments. Check Drive for the final version.
- The Redis setup steps were shared as a Drive file. Check that copy.
- The Chroma collection is named `mmr` in the transcript. Check the name in the notebook, because the spelling is hard to trust in the transcript.
- The augmentation and generation steps are left for the next lesson.

---

## 14. Coverage checklist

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
