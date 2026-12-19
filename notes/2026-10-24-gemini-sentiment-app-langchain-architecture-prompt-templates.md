# 24 Oct 2026: Gemini Sentiment App, LangChain Architecture, Models, Prompts and Prompt Templates

**Lesson date:** Saturday 24 Oct 2026 (the instructor said "On 24th October, today's date I have created" in the transcript, and the Drive folder is "24th Oct langchain day1")
**LMS recording:** 29, "Sentiment_Analysis_with_Gemini_and_LangChain_Integration" (about 3 h 10 min, 106,111 characters of transcript)
**Status:** Transcript read to the end. Concept notes are in prose, with diagrams. Corrections are labelled.

---

## 1. Scope

1. A Gemini sentiment-analysis Streamlit app, with a text area, an Analyze button and a coloured result.
2. Fixing the code for a deprecated Google package and an old model name.
3. The OpenAI and Gemini request paths compared side by side.
4. The LangChain architecture: models, input logic, output logic (parser), chain, and memory.
5. Model agnosticism as the reason LangChain exists.
6. Basic (completion) models compared with chat models.
7. Prompts, prompt templates and chat prompt templates.
8. The distinction between a user request and the final prompt.

```mermaid
flowchart LR
    U[User request] --> IN[Input logic: prompt or template]
    IN --> M[Model: chat LLM]
    M --> OUT[Output parser]
    OUT --> R[Response to app]
    MEM[Memory] -. optional .-> IN
```

---

## 2. The sentiment app

The app takes a review in a text area. When the Analyze button is pressed, the code:
1. Checks that the review is not empty. An empty review shows a "please enter the review" message.
2. Builds a prompt that says to analyse the sentiment and return exactly one word: positive, negative or neutral, with no explanation.
3. Calls the model with the Gemini client.
4. Normalises the reply with `.strip().lower()` to remove spaces and make it lower case.
5. Shows the label in a coloured box: green for positive, red for negative, blue for neutral.

Examples tried in class: "the movie was excellent" gave positive, "the movie is worst" gave negative, "I went to the movie" gave neutral, and "very nice but boring" gave negative.

**Design note.** The app depends on the model returning exactly one word. A model may add a full stop, a capital letter, or an explanation. The normalisation helps with case and spaces only. A stronger version checks that the reply is in the allowed set and retries or shows an error otherwise.

**Correction or clarification.** The instructor described the colour boxes as "success", "error" and "info" messages, and said success means green and error means red. The colours are chosen by the labels in the code, not by the model's judgement. A wrong label still gets a green box if the code maps it that way.

---

## 3. Deprecated package and model fixes

Two things broke during the class:
1. The old package `google.generativeai` was deprecated. The fix was to import `from google import genai`, create a client with `genai.Client(api_key=...)`, and call `client.models.generate_content(model=..., contents=...)`. The reply text is `response.text`. The old `genai.configure` line was removed.
2. The model name used in the file was no longer available to the learner's key. The fix was to change the name to one in the model list.

**Correction or clarification.** The instructor said that 2.5 was "available only for old users". The honest statement: availability depends on the account and the date. Check the model list in your own account, and do not assume a name works for everyone.

**Correction or clarification.** Several learners had an indentation error. Python uses indentation to show blocks. An extra space or a tab in a copied line causes an error. Copy the file as a whole, and check that the response lines are inside the `if button` block.

**Lesson for change management.** The instructor's point: SDK names and model names change every few months. Learn the pattern (client, call, response text), and when a call breaks, check the current docs or ask an assistant for the equivalent call.

---

## 4. OpenAI and Gemini side by side

Both paths follow the same shape:

```mermaid
sequenceDiagram
    participant U as User
    participant S as Streamlit app
    participant P as Provider SDK
    participant M as Model
    U->>S: Request (text)
    S->>P: Client call with model name, prompt, key
    P->>M: Generate
    M-->>P: Output object
    P-->>S: Text extracted from the object
    S-->>U: Shown on the page
```

The differences are in the imports, the client, the call name (`chat.completions.create` for OpenAI, `models.generate_content` for Gemini), and the field that holds the text (`choices[0].message.content` for OpenAI, `text` for Gemini).

---

## 5. LangChain architecture

LangChain is a framework that puts a common layer over provider SDKs. The instructor described five parts:

1. **Models.** The chat model object for a provider and model name (for example, a chat OpenAI object or a chat Google object).
2. **Input logic.** The prompt or prompt template that is built from the request.
3. **Output parser.** How the reply is formatted, such as plain text, JSON or another structure.
4. **Chain.** The connection between the parts, written with the pipe operator `|`.
5. **Memory.** Optional conversation storage that is added to the input when needed.

The class code showed the same flow with two lines changed for each provider: the chat model import and the model object. The call `.invoke(...)` and the reading of `.content` stayed the same.

```mermaid
flowchart TD
    A[Models: chat LLM object] --> C[Chain: prompt | model | parser]
    B[Input logic: prompt or template] --> C
    C --> D[Output parser]
    E[Memory] -. added when needed .-> B
    D --> F[Response]
```

**Correction or clarification.** The instructor said "logic one" is the input and "logic two" is the output, and that about 80% of the code stays the same when the provider changes. This depends on the code. The model object and the key do change, and the prompt must suit the model. Read the 80% figure as a rough illustration.

**Correction or clarification.** The instructor said that LangChain is "for the future" and that most organisations prefer it. This is an opinion from class. Learn the raw SDK first, as this course does, and decide on LangChain by the project's needs.

---

## 6. Model agnostic

The instructor's definition: LangChain is model agnostic because one structure works with many providers, so you fill in the model and keys rather than rewriting the logic. The interview answer: it works with different LLM providers with minimal change to the rest of the code.

**Analogy in class.** A credit card app unifies many bills, and LangChain unifies many LLM calls. The analogy is useful for the idea of one interface, but it is not exact. The bills still go to their own providers.

---

## 7. Basic models and chat models

The instructor distinguished two kinds of model:
- **Basic (completion) models.** These take one text input and return one text output. They have no notion of a conversation turn. The instructor said these are good for tasks like summarisation, and that they were largely retired by about 2024.
- **Chat models.** These take a list of messages with roles (system, user, assistant). All current models used in the course are chat models.

**Correction or clarification (important).** The instructor said chat models "have memory" and "can understand the connection between the questions". The model does not remember anything between calls. The application sends the earlier messages in the list each time. This is the same point as the 16 and 17 Oct notes. The chat format is what makes this possible, but the memory is the list, not the model.

**Correction or clarification.** The instructor said basic models "got deprecated around 2024". Check the provider's documentation for the exact retirement dates before you state them in an interview.

---

## 8. Prompt, prompt template and chat prompt template

Three kinds of input logic:

| Name | What it is | When to use |
|---|---|---|
| Prompt | A single fixed instruction string | A one-off request |
| Prompt template | A string with placeholders filled at runtime | Reusable tasks, such as "explain {topic}" |
| Chat prompt template | A template built from a list of role-based messages | Chat applications and conversations |

The instructor's analogy: a prompt template is an application form or an appointment letter where a few fields change for each person. The message stays the same, and only the name, the date or the topic is filled in.

Key points from class:
- A template increases reuse. You write the structure once, then fill it for each request.
- A basic prompt is fixed and cannot be reused without rewriting it.
- A chat prompt template holds a conversation as a list of messages, which suits a chatbot.

**Correction or clarification.** The instructor said that a prompt template goes with a basic model and a chat prompt template goes with a chat model. In practice, LangChain can send any prompt to any chat model. The point of a chat prompt template is the message structure, not a restriction on which model it can use.

---

## 9. Request versus prompt

In the class's vocabulary, the **request** is what the user types. The **prompt** is everything sent to the model: the system instructions that the developer writes, plus the user's request. Consumer chat products add their own system instructions behind the scenes, so the user's text is only part of the final prompt.

This vocabulary matters for interviews. When you say "prompt", say whether you mean the user's text or the full prompt that goes to the model.

---

## 10. Output parser

The output parser formats the reply. The instructor's examples: plain text, JSON, XML or HTML. A JSON parser returns a structured object instead of a plain string. The instructor said the parser is a plug-in, so you import it and use it.

The design point: if the app needs a structure (for example, a label and a score), ask the model for that structure in the prompt and parse it. Validate the parsed result. Do not trust the reply format without checking it.

---

## 11. Concept summary

1. A sentiment app is a prompt that returns one label, with a normalised check.
2. SDK and model names change. The call pattern stays.
3. LangChain adds models, input logic, output parsing, chains and memory in one structure.
4. The chain uses the pipe operator.
5. Models are chat models. The memory is the message list the application sends.
6. A prompt template is a reusable structure with placeholders. A chat prompt template is the same idea for messages.
7. The request is the user's text. The prompt is the full input to the model.

---

## 12. Self-test

1. What does the sentiment app do with an empty review?
2. Why is `.strip().lower()` used on the reply?
3. What replaced `genai.configure` in the current Gemini call pattern?
4. Name the five parts of the LangChain structure.
5. What does the pipe symbol do in a chain?
6. Why do chat models not remember earlier turns on their own?
7. What is the difference between a prompt and a prompt template?
8. What is the difference between a request and a prompt?

**Answer key**

1. It shows a "please enter the review" message and does not call the model.
2. It removes stray spaces and makes the label lower case, so the comparison is simple.
3. A client created with `genai.Client(api_key=...)` and a call to `client.models.generate_content`.
4. Models, input logic, output parser, chain, memory.
5. It connects the parts in order, so the output of one becomes the input of the next.
6. The application sends the earlier messages in each request. The model keeps nothing between calls.
7. A prompt is one fixed string. A template has placeholders filled at runtime.
8. The request is what the user types. The prompt is everything sent to the model, including the developer's instructions.

---

## 13. Hands-on practice

**Exercise 1: Sentiment app (20 minutes).** Build the app with a text area and an Analyze button. Test five reviews.
- Pass: every review returns one label, and the empty input shows a message.

**Exercise 2: Validation (25 minutes).** Add a check that the label is one of the three allowed values. If not, show an error.
- Pass: a deliberately odd reply (for example, "mixed.") shows the error.

**Exercise 3: Prompt template (20 minutes).** Turn the sentiment prompt into a template with a placeholder for the review.
- Pass: the same template works for five different reviews without editing the string.

**Exercise 4: Same task, two providers (30 minutes).** Run the sentiment task with the OpenAI client and with the Gemini client. Compare the labels for ten reviews.
- Pass: you can list the lines that changed between the two versions.

**Exercise 5: Chain (30 minutes).** Use a chat model and a template with the pipe operator, then parse the output as text.
- Pass: the chain returns the same label as the direct call.

---

## 14. Source gaps and open questions

- The instructor said the next session would show prompt templates and chain code in detail. Check the next recording (30) and its Drive folder.
- The instructor promised the Excel notes and the picture of the two architectures in Drive. The picture is referenced in the transcript, but its file is not part of these notes.
- The sentiment file used in class is in Drive. Check the final version against this note.
- The claim that Gemini is cheaper than OpenAI is the instructor's industry impression, not a verified figure. Check current pricing for both before you use it.

---

## 15. Coverage checklist

- [x] Recording 29 transcript read to the end.
- [x] Sentiment app, with the empty-input rule and the colour mapping.
- [x] Deprecated package and model-name fixes, with the change-management lesson.
- [x] Indentation errors.
- [x] OpenAI and Gemini request paths.
- [x] LangChain architecture: models, input logic, output parser, chain, memory.
- [x] Model agnostic.
- [x] Basic and chat models, with the memory correction.
- [x] Prompt, prompt template and chat prompt template.
- [x] Request versus prompt.
- [x] Output parser.
- [ ] Excel notes and architecture picture not yet reviewed.
- [ ] Drive folder not yet located.

## 16. References

- Google Gen AI SDK for Python: https://googleapis.github.io/python-genai/
- Gemini API documentation: https://ai.google.dev/gemini-api/docs
- LangChain documentation, prompt templates and chains: https://python.langchain.com/docs/introduction/
- Streamlit documentation: https://docs.streamlit.io/

Check these pages for current names and versions before you cite a specific method or model.
