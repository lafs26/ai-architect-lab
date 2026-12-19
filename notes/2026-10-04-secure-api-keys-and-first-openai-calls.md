# 4 Oct 2026: Secure API Keys, First OpenAI Calls, and Model Parameters

**Lesson date:** Sunday 4 Oct 2026 (the instructor says "today is already Sunday" near the end, and the Drive folder is named "04th Oct-Prompt eng hands on").
**LMS recording:** 24, "Secure_Prompt_Engineering_with_OpenAI_and_Gemini_APIs" (about 3 h 26 min, 731 timestamped lines)
**Drive folder:** "04th Oct-Prompt eng hands on" (found through the Drive connector, not yet opened)
**Status:** Full transcript read. Concept notes with code explained in words. Corrections are labelled. Code is not reproduced verbatim; the Drive notebook is the source for exact code.

---

## 1. Scope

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

## 2. Three ways to give the key to code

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

## 3. Creating the client and listing models

The client object is created once and reused. It holds the key and knows where the OpenAI service is. Every later call goes through it.

The instructor then called `models.list` to print the models the key can see. The list was long (about 132 entries). The instructor advised against the newest, most expensive models during practice, because each call costs money and bigger models use more tokens.

**Practical rule from the class.** Pick a cheap model for learning and test with a few calls to see how the cost changes.

**Correction or clarification.** The model names in the transcript are partly garbled by the auto-transcript (for example, names spoken as "GPT-6 Astra" or "Luna"). Do not copy model names from the transcript. Copy the current name from the platform's model list when you run the code.

---

## 4. The chat call and the three roles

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

## 5. The response object: data and metadata

The response object holds the reply and extra information: an ID, the model used, the token usage and other fields. The instructor called the extra fields "metadata" and said they are usually not shown to users.

The text the user needs is at `choices[0].message.content`. The index `0` picks the first choice. The API can return more than one choice when asked, so the code names the index explicitly.

Printing the whole object gives a messy result. Printing `content` gives the answer alone. The instructor showed this side by side.

**Practical rule.** Log the metadata if you need usage numbers. Show only the content to the user.

---

## 6. Controlling output: max_tokens, stop and temperature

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

## 7. Embeddings: text to vectors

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

## 8. Image generation and saving the output

The image call returns the picture as base64 text, not as a file. The instructor showed the steps:

1. Call the images generate method with the model, a prompt, size, quality and `n=1`.
2. Read the base64 string from the response data.
3. Decode it into bytes.
4. Write the bytes to a `.png` file.

The instructor used the smallest size and low quality to save cost. The result was rough: the bus and the astronaut were blurred. The instructor compared it with a later, higher-quality output from the chat app and said the difference came from model choice and quality setting, not from the prompt.

**Correction or clarification.** The instructor said DALL-E models are "no longer available". Check the current platform list before you assume this. The instructor also said higher quality costs more. This is generally true. The exact prices change.

**Practical note from class.** A file with the same name is overwritten. Change the filename for each image.

---

## 9. Cost, tokens and usage

The instructor was clear on three points.
1. A chat-app subscription and API usage are separate. Using the chat app does not reduce API credit.
2. Both input and output tokens count. The output is usually the bigger share.
3. Costs vary by model. Newer models usually cost more per token.

A student asked whether the cost is for input, output or both. The instructor's answer: both count, and output usually costs more per token. Image, audio and video outputs cost more than text.

The instructor showed the usage page. A new key showed almost no usage. The class's approximate spend was very small.

**Correction or clarification.** The instructor said "$10 is enough for the whole course". This was a class-level estimate and is not a promise. Check your usage after each lab.

---

## 10. Key takeaways

1. Never paste a key into code. Use Method 3 (prompt, then environment variable), and keep a `.env` file out of Git.
2. Create the client once. Every call goes through it.
3. The chat call takes a model and a messages list with system, user and assistant roles.
4. Read `choices[0].message.content`. Metadata is for logs.
5. `max_tokens` caps length in tokens. `stop` ends at a sequence. Temperature controls variety.
6. Embeddings turn text into vectors. Similar meaning means nearby vectors.
7. Image calls return base64. Decode and save to a file.
8. Cheap models for practice. Check usage after each lab.

---

## 11. Self-test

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

## 12. Hands-on practice (newly proposed)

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

## 13. Source gaps and open questions

- The Drive folder "04th Oct-Prompt eng hands on" was not opened. It is probably the code notebook. Open it and check the exact code, the file path and the model name used.
- The instructor's model names and prices are not reliable from the transcript. Check the platform before any lab.
- The instructor said DALL-E models are no longer available. Check.
- The instructor's Gemini section was deferred to a later class (recording 26, 26 Sep or 9 Oct; see the course index).
- The instructor's remark about `max_tokens` being deprecated: check the current chat API docs for the right field name.

---

## 14. Coverage checklist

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

## 15. References

- OpenAI API documentation, chat completions and embeddings: https://platform.openai.com/docs/api-reference
- Python `getpass` module: https://docs.python.org/3/library/getpass.html
- Python `os.environ`: https://docs.python.org/3/library/os.html#os.environ
- python-dotenv: https://pypi.org/project/python-dotenv/

These references are from my knowledge of the sites. Check the current pages before you cite a specific parameter name.
