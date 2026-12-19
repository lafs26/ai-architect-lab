# 15 Nov 2026: Tokenization, Chunking vs Embedding, More Document Loaders, and Specialised Splitters

**Lesson date:** Sun 15 Nov 2026 (the transcript refers to "today's folder, 15th November"). The LMS index had 14 Nov; update it.
**LMS recording:** 34 (transcript 133,717 characters, read to the end).
**Follows:** notes/2026-11-14-retrievers-similarity-search-and-rag-architecture.md (recording 33)
**Covers:** the difference between tokenization, chunking and vectorisation; what a token is; how the embedding model handles tokens; the RAG flow with metadata and IDs; more loaders (text, glob directory, CSV, web/GitHub file, Markdown, unstructured, JSON with jq, PDF with PyMuPDF, PyPDF and unstructured); splitters (recursive by language, Markdown header, token-based with tiktoken); and the Dify low-code/no-code platform.

> **Legend.** ⚠️ **GAP** marks an important topic the class did not cover. **Correction or clarification** marks a statement that is wrong or too loose.
> **Transcript note:** the auto-generated transcript mishears some names. "Diffie" in the transcript is most likely **Dify** (the low-code RAG platform), and "Foro Mini" is GPT-4o mini. The class also says "Agent KA", which is most likely "agentic" or "agents". Check the audio or Drive materials before you quote these.

---

## 1. Four words that get confused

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

## 2. Where the tokenizer sits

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

## 3. What a RAG store keeps

The instructor's answer to "do we convert chunks back to text?" was no. The store keeps three things for each chunk:
1. The vector (used for similarity search).
2. The original text (passed to the LLM as context).
3. Metadata and an ID that links the three together (for example, the source file, page or sheet).

Metadata matters when you have several sources. The class example: a PDF and an Excel file. Metadata tells you which chunk came from where.

Retrieved text, not vectors, goes to the LLM. The vectors are only used to find the text.

**Correction or clarification (what the class called memory).** The instructor said "memory is nothing but your vector DB". That is a loose analogy. In LangChain terms, the vector store is the knowledge base for retrieval. Conversation memory is separate and stores past turns in a chat. The class later said both are parts of memory, so keep the two apart when you explain them.

**Correction or clarification (cost).** The instructor said "everything comes with a cost". Embedding each chunk costs money at indexing time, and each query embeds the question and sends context tokens to the LLM. Say this precisely in interviews.

---

## 4. Tokenizers across models

The class compared tokenizers using the OpenAI tokenizer web tool and the `tiktoken` library. It showed that the same text gives different token counts on a newer and an older OpenAI model.

Use `tiktoken` like this:
- `tiktoken.encoding_for_model("gpt-4o-mini")` returns the tokenizer used by that model.
- `len(enc.encode(text))` gives the token count.

**Correction or clarification (tiktoken covers OpenAI only).** `tiktoken` is OpenAI's tokenizer. Gemini, Anthropic and Hugging Face models use their own tokenizers, so counts from `tiktoken` only estimate their token use. The class said "Gemini or Anthropic will have different tokenization", which is correct, but the code it showed works only for OpenAI models.

⚠️ **GAP: model context limits and budgets.** The class did not show how to check an embedding model's maximum input tokens, or how to set a budget on chunk size against that limit. Look up the limit for the model you use before choosing a chunk size.

---

## 5. Chunk size and overlap, practical view

The class used an online chunking visualiser:
- With chunk size 25 and overlap 0, a 2,568-character text produced 107 chunks. The average size was 24.8.
- With a short sentence (89 characters), chunk size 25 and overlap 5 gave 4 chunks with a character splitter and 5 with a character splitter at a different setting. The recursive splitter produced about 4 chunks with better breaks.

The point the instructor made: the character splitter can cut in the middle of a word, while the recursive splitter prefers paragraph, sentence and word breaks. The earlier note (14 Nov, and the 1 Nov note) has the full rules.

**Correction or clarification (average chunk size).** The instructor said an average of 24.8 is "because I have given a chunk size of twenty-five". This is roughly right, but the number is an average of the chunk lengths after splitting on separators. The chunk size is a maximum, not a fixed length.

---

## 6. Loader roundup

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

### 6.1 JSON loader and `jq_schema`

The class built a chat JSON file and showed three `jq_schema` expressions.

| Expression | `text_content` | What it loads |
|---|---|---|
| `.` | `False` | The whole JSON file as one document |
| `.messages[]` | `False` | Each message in the `messages` array as its own document, with metadata |
| `.messages[].content` | `False` | Only the `content` string of each message |

**Correction or clarification (array syntax).** The class wrote `.messages` and described it as "every element of the array". In `jq`, you must write `.messages[]` to iterate over an array. Without `[]`, you get the whole array as one value.

**Correction or clarification (`text_content`).** The class said `text_content=True` makes LangChain treat the file as plain text. That is right: `text_content=False` tells the loader that the content is JSON and the schema applies.

Install `jq` before you use this loader (`pip install jq`).

### 6.2 PDF loaders

The class used `PyMuPDFLoader`, `PyPDFLoader` and `UnstructuredPDFLoader` on the same PDF. Each returns one document per page, with source and page metadata.

Choose by the PDF:
- Plain text PDFs: PyPDF or PyMuPDF.
- Mixed content (images, tables, scans): unstructured, with OCR tools installed.

**Correction or clarification (unstructured needs extra tools).** The class said unstructured reads "everything". It reads more formats, but OCR needs system tools (Tesseract for OCR and Poppler for PDF rendering), and some strategies need NLTK or other models. Expect a long install.

⚠️ **GAP: table and image extraction quality.** The class said unstructured reads tables and images, but did not compare the output for a real table. Test it on your own PDF before you rely on it. This matters for the multimodal project in recording 36.

---

## 7. Unstructured loader and modes

- `mode="single"`: the whole file is one document.
- `mode="elements"`: the file is split into logical elements such as titles, paragraphs, lists and footers.

The class's point: use unstructured when a source mixes formats or contains scanned text. This is common in real RAG projects.

---

## 8. Splitters

Three more splitters were shown.

### 8.1 Language-aware recursive splitter

`RecursiveCharacterTextSplitter.from_language(language=Language.PYTHON, chunk_size=..., chunk_overlap=0)`

The splitter uses separators that suit the language (for example, `class` and `def` boundaries in Python). It is useful when the source is code. The class also named Java and C++ as options.

**Correction or clarification (not a topic splitter).** The class asked if there is a splitter for topics. There is none built in. Topic-based splitting needs a semantic splitter or a sectioning rule based on headings.

### 8.2 Markdown header splitter

`MarkdownHeaderTextSplitter` splits on headings (`#`, `##`, `###`). Each chunk keeps its heading as metadata. The class showed a document with team sections.

### 8.3 Token text splitter

`TokenTextSplitter` splits by token count instead of characters. It uses `tiktoken` for OpenAI models.

**Correction or clarification (token limit vs character limit).** The class said a token splitter is useful when you care about the model's token budget. That is right. The chunk size is in tokens, so the size is more reliable for OpenAI models than character limits.

⚠️ **GAP: other splitters.** The class mentioned that LangChain has many more splitters (for example, semantic splitting, HTML, and JSON). It did not show them. Check the LangChain text-splitter reference before you pick one.

---

## 9. Dify (low-code platform)

The class introduced Dify, a low-code/no-code platform for building RAG apps and agents by drag and drop. The instructor said the plan is to:
1. Build two end-to-end RAG projects in code (one with a single document type, one multimodal).
2. Then show Dify on the free version.

The instructor's reasons: learn the code first, because when a no-code tool fails you must debug the code. Companies sometimes use these tools and then tweak the generated code.

**Correction or clarification (Claude and code generation).** The instructor said Claude can "take over your system" and run code for you. In this app, Claude does not control the user's computer unless a connected tool allows it. Do not use this as a guide to what Claude can do in your setup.

---

## 10. Projects shown in class

- Nisharuddin showed a text summariser (file or text input, summary length, Gemini or OpenAI, chosen at run time).
- Nisha showed an email generator (tone, recipient, subject, optional sender name, OpenAI, history in the session).
- Shyam showed a text generator and summariser.
- Manoj showed an email assistant and a text summariser in a GitHub repo with a README and requirements file.
- The instructor recommended one GitHub repository per portfolio, linked from the CV.

The instructor planned two end-to-end RAG projects over the coming weekend (single-type data on Saturday, multimodal on Sunday).

---

## 11. Concept summary

1. Chunking splits; tokenization splits into token IDs; embedding turns text into vectors. The embedding API does the tokenization internally.
2. Tokens are roughly 3 to 4 characters, not 100 words.
3. Vectors are compared; token IDs are arbitrary numbers and carry no similarity.
4. The vector store keeps the vector, the original text, the metadata, and an ID that links them.
5. Only retrieved text goes to the LLM.
6. Loaders: text, directory with glob, CSV, URL download, Markdown, unstructured, JSON with `jq_schema`, PDF (PyPDF, PyMuPDF, unstructured).
7. Splitters: character, recursive, language-aware recursive, Markdown header, token-based.
8. `tiktoken` counts tokens for OpenAI models only.

---

## 12. Self-test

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

## 13. Hands-on exercises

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

## 14. Source gaps and open questions

- The date is 15 Nov from the transcript's folder name. Confirm against the LMS header.
- Several names are mis-transcribed (Dify, GPT-4o mini, agentic). Check the audio or Drive materials before you quote them.
- The shared Data folder (ragdata) and the temp file were not inspected in this session. Check them on Drive.
- The instructor said he would share a document on token vs vector vs embedding. Check whether it is in Drive.
- The instructor said he would share a list of loader commands for different editors. Check Drive.

---

## 15. Coverage checklist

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

## 16. References

- LangChain document loaders: https://python.langchain.com/docs/integrations/document_loaders/
- LangChain text splitters: https://python.langchain.com/docs/concepts/text_splitters/
- OpenAI tokenizer and tiktoken: https://github.com/openai/tiktoken
- Unstructured documentation: https://docs.unstructured.io/
- jq manual: https://jqlang.github.io/jq/manual/

Check these pages for current class names and parameters before you cite them.
