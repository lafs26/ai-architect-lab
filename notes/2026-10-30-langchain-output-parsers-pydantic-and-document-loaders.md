# 30 Oct 2026: LangChain Chains, Output Parsers, Pydantic, and Document Loaders

**Lesson date:** Friday 30 Oct 2026 (LMS listing; the transcript does not state the date)
**LMS recording:** 31, "LangChain_LCEL_Parsers_Pydantic_and_Document_Loaders" (transcript 128,248 characters, read to the end)
**Follows:** notes/2026-10-25-langchain-models-prompts-templates-and-lcel-intro.md (recording 30)
**Covers:** the first end-to-end chain (prompt, model, parser), output parsers (CSV, datetime, JSON, Pydantic), the "what breaks in a real system" discussion, and document loaders (text, PDF, CSV, web, directory).

---

## 1. Scope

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

## 2. The first complete chain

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

## 3. Format instructions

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

## 4. Why parsers exist

A model returns text. Your application needs data it can use: a list, a JSON object, a date, or an object with fixed fields. An output parser closes that gap.

The instructor's framing: parsers are "output logic". They turn the model's reply into a shape that the next part of the code (a database write, a screen, or a downstream model) can use directly.

**Correction or clarification (version risk).** The instructor said parsers "may become redundant" because newer models support structured output natively. This is a fair warning. Check the current LangChain docs and the provider docs before you rely on a parser in an interview answer. Structured output from the model API can replace some parsers, but the choice depends on the model and the library version.

---

## 5. CSV output parser

`CommaSeparatedListOutputParser` splits a reply into a list. The separator is a comma, but the comma is only a rule for splitting. The raw input must already contain separators.

Example from class: a string of course names separated by commas becomes a Python list. A plain sentence with no separators stays as one string.

**Interview point:** a CSV parser does not understand the content. It only splits on the separator you give it.

---

## 6. Datetime output parser

`DatetimeOutputParser` asks the model for a date in a set pattern and converts the answer into a `datetime` object. Its format instructions show the required pattern (for example, a year-month-day pattern with a time). The class example asked for the date of Indian Independence Day and a meeting date.

**Correction or clarification.** The instructor said the datetime parser lives in a different place from the CSV parser (it was imported from a different package). Import paths change with the LangChain version. Always copy the import from the current docs, not from class notes.

---

## 7. JSON output parser

`JsonOutputParser` asks the model for JSON and converts the reply into a Python dictionary. It works the same way as the CSV parser: call `get_format_instructions()`, put the instructions in the prompt, then parse the reply.

Without a schema, the model decides the keys. The instructor's class used one dish name, so the result was a single item. To handle many items, you need a list field in the schema.

---

## 8. Pydantic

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

## 9. What can break in a real system

The instructor asked the class what could fail with an ideal chain. Points raised:
- **Input types.** So far every input was a string. Real systems receive PDFs, spreadsheets, folders, and web pages. A prompt template only holds text, so the content must be loaded and converted first.
- **Irrelevant answers.** The instructor said prompt design can reduce these.
- **Hallucinations.** The instructor said prompt design can reduce these too, but not remove them. A model can still make up facts. This is why RAG (answering from your own documents) matters later in the course.
- **Memory.** Memory is a list of past messages passed back in with each call. The instructor said it is not a difficult topic and that it would be covered again inside an end-to-end app.

**Correction or clarification.** The instructor said prompts can "solve" hallucinations. Prompts can reduce them, and grounding (for example, RAG) reduces them more reliably. Do not state that a prompt eliminates hallucination.

---

## 10. Document loaders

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

## 11. Loader by loader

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

## 12. Unstructured loaders (a preview)

The instructor said a generic loader, such as an Unstructured-based loader, can read a mixed file with text, tables, and images. This is more complex and was left for later. For RAG, mixed-content documents are common, so this will matter.

---

## 13. Concept summary

1. A chain is a left-to-right pipeline: prompt, model, output parser.
2. `get_format_instructions()` tells the model the reply shape. It is optional.
3. Parsers: CSV (list), datetime (date), JSON (dictionary), Pydantic (validated object).
4. Pydantic defines the structure. `Field` adds a description. Validation follows the type.
5. Model replies are text. Parsers convert the text into the structure your code needs.
6. Document loaders read a source and return `Document` objects with `page_content` and `metadata`.
7. The number of documents depends on the loader: one per file (text), one per page (PDF), one per row (CSV).
8. RAG needs loaders first, then splitters, embeddings, a vector store, and a retriever.

---

## 14. Self-test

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

## 15. Hands-on practice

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

## 16. Source gaps and open questions

- The date (30 Oct) comes from the LMS listing. The transcript does not state it.
- The instructor said the Drive folder would contain the code and "one Langchain" file that was missed. Check Drive for the loader code and compare it with section 11.
- The Drive upload of a Python PDF and `docs` folder was mentioned. Confirm the files are there.
- The instructor promised prompt engineering project ideas. Not yet seen.
- The next class covers text splitters and the first step of RAG (recording 32, 31 Oct per the index). The date needs confirming.

---

## 17. Coverage checklist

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

## 18. References

- LangChain document loaders: https://python.langchain.com/docs/integrations/document_loaders/
- LangChain output parsers: https://python.langchain.com/docs/concepts/output_parsers/
- Pydantic models and fields: https://docs.pydantic.dev/latest/concepts/models/

Check these pages for current class names, import paths and version notes before you cite them.
