# 25 Oct 2026: LangChain Models, invoke, Prompt Templates, Chat Prompt Templates, and LCEL Intro

**Lesson date:** Sunday 25 Oct 2026 (inferred: the instructor says "yesterday we have seen the LangChain architecture", which was the 24 Oct class in recording 29. Confirm against the LMS header.)
**LMS recording:** 30, "LangChain" (about 3 h 2 min, 122,876 characters of transcript; the transcript title on the LMS is only "LangChain")
**Status:** Transcript read to the end. Concept notes in prose with diagrams. Corrections are labelled. Several learners had API connection and key errors at the start of the class; the instructor advised hard-coding the key for classroom testing, which the correction in section 9 covers.

---

## 1. Scope

1. Models: the legacy completion classes and the chat classes, and why the chat classes are the ones to use.
2. `invoke` as the one call method across providers.
3. Static prompt, prompt template, and chat prompt template.
4. The four output methods on templates: `.format`, `.format_prompt`, `.format_messages` (also `.to_messages`), and `.invoke`.
5. Building a chat prompt from role messages (system, human, AI), both together and separately.
6. LCEL (LangChain Expression Language) as the pipe-based way to connect components.
7. A short wrap-up of the four building blocks: models, prompts, output parser, chain.

```mermaid
flowchart TD
    A[Models: chat classes] --> B[invoke sends prompt to model]
    C[Prompt: static string] --> B
    D[Prompt template: placeholders] --> E[format / format_prompt / format_messages]
    F[Chat prompt template: role messages] --> E
    E --> B
    B --> G[Response object: content or text]
    G --> H[Output parser and chain in the next class]
```

---

## 2. Models: legacy and chat classes

LangChain has two families for each provider.
- **Legacy completion classes** (for example, `OpenAI` in `langchain_openai.llms`, and `Google Generative AI` for the older text models). These return plain text.
- **Chat classes** (for example, `ChatOpenAI` in `langchain_openai`, and `ChatGoogleGenerativeAI`). These take and return chat messages, and they return a message object with metadata.

The instructor's point: nearly all current models are chat models, so 90% of the time the chat classes are used. The legacy classes are shown only for comparison. In class the same modern model was used for both, so the outputs looked similar, with the metadata as the visible difference.

**Correction or clarification.** The instructor said the legacy class is "no longer beneficial" and that "LangChain doesn't support response.content". The second part is wrong. LangChain chat messages do have a `.content` attribute, and the code in class used it. Use `.content` for chat responses, and check the response shape for the model you are calling.

---

## 3. invoke

`invoke` is the one call method LangChain exposes for a model object. You create the model, then call `model.invoke(prompt)`. The same call works for any provider, which is the reason for the unified interface.

Only the import, the key and the model name change between providers. The call and the way you read the reply stay the same.

```mermaid
sequenceDiagram
    participant C as Your code
    participant L as LangChain model object
    participant P as Provider
    C->>L: invoke(prompt)
    L->>P: Provider-specific request
    P-->>L: Provider-specific response
    L-->>C: Message object (content, metadata)
```

**Metadata.** The chat response also carries metadata, including token usage (prompt tokens, completion tokens and total tokens). The instructor called this "junk" and said to ignore it. Token usage is useful for cost tracking, so keep it when you need to estimate spend.

**Correction or clarification.** The instructor's 80% or 90% reuse figures are rough. The model object and the key change between providers, and some response shapes differ, so the parsing step may change too.

---

## 4. Static prompt, prompt template and chat prompt template

| Type | What it is | When to use |
|---|---|---|
| Static prompt | A fixed string | A one-off request with no variables |
| Prompt template | A string with named placeholders, filled at runtime | Reusable tasks, such as "Explain {topic} in simple terms" |
| Chat prompt template | A list of role messages (system, human, AI), some with placeholders | Multi-turn chat and chatbots |

The instructor's analogy: a template is an application form, and the placeholders are the blank fields. Each person fills the same form at runtime.

**Developer point of view.** The instructor repeated this several times. In this course the template is written by the developer. The end user never sees the placeholder names. The user's text is then placed into the template by the code.

---

## 5. Prompt template and its output methods

Example in class: a template with two placeholders, `adjective` and `content`, built with `PromptTemplate.from_template(...)`. The `input_variables` attribute lists the placeholder names.

Four methods turn the template into something usable. Each replaces the placeholders the same way, but returns a different type.

| Method | Returns | Use it when |
|---|---|---|
| `.format(...)` | Python string | You only need plain text |
| `.format_prompt(...)` | Prompt value object | You will pass it on to a model later |
| `.format_messages(...)` / `.to_messages()` | List of message objects | You are building a chat conversation |
| `.invoke(...)` | Prompt value object (in the class example) | Same role as `format_prompt`, in the newer style |

The instructor's interview note: all four fill in the placeholders. The difference is the return type. `.format` returns a string, `.format_prompt` returns a prompt value object, and the message methods return a list.

**Correction or clarification.** The instructor said `format_messages` and `to_messages` "are exactly the same". They are close. Check the current LangChain documentation for the exact behaviour before you state it in an interview.

---

## 6. Chat prompt template

A chat prompt template holds a list of messages with roles. In class the template had:
- A system message: "You are a helpful AI bot. Your name is {name}."
- A human message: "Hello, how are you doing?"
- An AI message: "I'm doing well, thanks."
- A human message with a placeholder: "{user_input}".

Two ways to build it:
1. One call: `ChatPromptTemplate.from_messages([...])`.
2. Separate parts: create a `SystemMessagePromptTemplate`, a `HumanMessagePromptTemplate` and an `AIMessagePromptTemplate` separately, then combine them into one `ChatPromptTemplate`.

The second way lets you reuse one role message in another template.

```mermaid
flowchart LR
    S[System message template] --> CT[ChatPromptTemplate.from_messages]
    H[Human message template] --> CT
    A[AI message template] --> CT
    CT -->|format_messages| L[List of role messages]
    L -->|invoke| M[Model]
```

**Note on the AI message.** The instructor said the AI message in a template is "hard-coded for now". In a live app, the AI message comes from the model's reply, not from the template. The template shows the shape of the conversation only.

---

## 7. Placeholders and dynamic values

The instructor showed a constant and a variable side by side. A constant (`n1 = 5`) never changes. A variable (`n1 = user input`) is filled at runtime. A placeholder in a template is a variable. The same template can be filled many times with different values.

Templates are also a way to avoid rewriting the same long prompt. In a real project, the template is written once and filled by the code.

---

## 8. LCEL: LangChain Expression Language

LCEL is the pipe syntax (`|`) that connects components into a chain. The instructor said LCEL "is the pipeline creator". A chain reads left to right: a prompt, then a model, then an output parser.

This class stopped before a full chain. The next class adds the output parser and the chain.

---

## 9. Key and environment handling

Several learners had key errors, a "protocol" error, or a blocked connection. The instructor's advice included hard-coding the key for classroom testing and skipping key-path questions.

**Correction or clarification (important).** Do not hard-code API keys in a file you keep, share or commit. Use one of the safe methods from the 4 Oct notes: a hidden input prompt (`getpass`) that sets an environment variable, or a key file outside the repository. The course rule is to grep for the key prefix before each commit, and to never paste a key into code. The instructor's classroom shortcut is not a safe default.

**Correction or clarification.** The instructor said that a connection or protocol error is often an API key problem. It can also be a network or security block. Read the full error text and check the key, the environment, and the network in that order.

---

## 10. Concept summary

1. Use the chat model classes. Legacy classes are for comparison.
2. `invoke` is the common call method. Read `.content` from the response (or `.text` in some model shapes).
3. A static prompt is a fixed string. A prompt template has placeholders. A chat prompt template is a list of role messages.
4. `.format` gives a string. `.format_prompt` gives a prompt value. `.format_messages` gives a list of messages.
5. Chat templates use system, human and AI roles.
6. LCEL connects parts with the pipe operator.

---

## 11. Self-test

1. What is the difference between a legacy completion class and a chat class?
2. Why does the same `invoke` call work across providers?
3. What is the difference between a static prompt and a prompt template?
4. What does `.format` return?
5. What does `.format_messages` return?
6. Name the three roles used in a chat prompt template.
7. What does the pipe operator do in LCEL?
8. Why should a key not be hard-coded in a file you share?

**Answer key**

1. Legacy classes return plain text. Chat classes take and return chat messages.
2. The LangChain model object wraps each provider's call, and `invoke` is the same method on each wrapper.
3. A static prompt has no variables. A prompt template has named placeholders filled at runtime.
4. A Python string.
5. A list of message objects.
6. System, human and AI.
7. It connects components into a chain, where the output of one feeds the next.
8. A shared file leaks the key to anyone who reads it, and a committed key is copied into the history.

---

## 12. Hands-on practice

**Exercise 1: Static and template (15 minutes).** Write one static prompt and one prompt template with a `topic` placeholder. Fill the template with three topics.
- Pass: three different prompts print, and the static prompt is unchanged.

**Exercise 2: Four methods (20 minutes).** Call `.format`, `.format_prompt` and `.format_messages` on the same template. Print the type of each result.
- Pass: you can name the type of each result without looking it up.

**Exercise 3: Chat template (25 minutes).** Build a chat prompt with a system message containing a name placeholder, a human message and an AI message. Fill the name and a user question.
- Pass: the printed list has four messages in the right roles.

**Exercise 4: Separate templates (20 minutes).** Rebuild Exercise 3 with separate system, human and AI message templates, then combine them.
- Pass: the output matches Exercise 3.

**Exercise 5: Model call (25 minutes).** Send the Exercise 3 messages to a chat model with `invoke`. Print `.content`.
- Pass: a reply prints, and you did not hard-code the key in the file.

---

## 13. Source gaps and open questions

- The LMS date (25 Oct, inferred) needs confirming against the header.
- The instructor promised a Drive file for the LangChain code and an updated architecture picture. Check Drive, and confirm the code matches section 5 and section 6.
- The instructor promised a mini documentation file. Not yet seen.
- The instructor said Gemini 2.5 was not available to new users. Check the current model list in your own account.
- The next class (recording 31, 30 Oct per the LMS) covers output parsers and the chain.

---

## 14. Coverage checklist

- [x] Recording 30 transcript read to the end.
- [x] Legacy and chat models, with the `.content` correction.
- [x] `invoke` and metadata, with the usage-metadata note.
- [x] Static prompt, prompt template, chat prompt template.
- [x] `.format`, `.format_prompt`, `.format_messages`, `.invoke`.
- [x] Chat prompt template, combined and separate.
- [x] Placeholders and dynamic values.
- [x] LCEL intro.
- [x] Key handling correction.
- [ ] LMS date to confirm.
- [ ] Drive file and architecture picture to check.

## 15. References

- LangChain documentation, prompts: https://python.langchain.com/docs/concepts/prompt_templates/
- LangChain documentation, chat models: https://python.langchain.com/docs/concepts/chat_models/
- LangChain Expression Language: https://python.langchain.com/docs/concepts/lcel/

Check these pages for current class names and method behaviour before you cite them.
