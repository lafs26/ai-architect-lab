# 16 Oct 2026: Chatbot Loop, Memory, System and Assistant Roles, Flipped Interaction, LangChain Overview, and a First Streamlit App

**Lesson date:** Not confirmed. Tentatively 16 Oct 2026, from the earlier LMS listing. The Drive folder "18th oct - VSCODE" may belong to this session, so check the LMS date header and the Drive folder before relying on this date.
**LMS recording:** 27, "Prompt_Engineering_and_AI_Chatbot_Development_Workshop" (about 3 h 13 min, 123,201 characters of transcript)
**Status:** Full transcript read. The session was disrupted by the instructor's network and power problems, so the first hour and a break are partly repeated. Concepts below are written as prose, with diagrams. Corrections are labelled.

---

## 1. Scope

The class moved from single prompts to a conversation. It covered:

1. Writing an OpenAI chat call as a reusable function.
2. Why a plain prompt loop does not remember anything, and how to fix that with a history list.
3. The three roles (system, user, assistant) and what each one does in a request.
4. Prompt control as a first layer of restriction (the "data science only" assistant).
5. A brief overview of LangChain as a way to change model providers with fewer code edits.
6. Flipped interaction, where the model asks the questions and the learner answers.
7. A first Streamlit front-end app, with installation troubleshooting.

```mermaid
flowchart TD
    A[Reusable chat function] --> B[Infinite input loop with exit words]
    B --> C[Prompt restriction through a system message]
    C --> D[No memory: each call is independent]
    D --> E[History list of user and assistant messages]
    E --> F[Roles: system, user, assistant]
    F --> G[LangChain overview: one call shape across providers]
    G --> H[Flipped interaction: model asks, learner answers]
    H --> I[Streamlit front end: text input, text area, button]
```

---

## 2. A reusable chat function

The instructor wrapped the OpenAI chat call in a function, so each new prompt needs only a function call. The request has a list of messages. The first is a system message that sets the assistant's persona and rules. The second is the user's message.

The persona used in class was an educational counsellor for a data science institute. A second persona was a teaching assistant for a data science course, with an instruction to decline off-topic questions.

Two points from the instructor:
- A system message is a control written by the developer. It is part of the request every time.
- The user message is what the learner types.

**Correction or clarification.** The instructor described the model in this class as "GPT-4o mini" and at one point "GPT-4". These are different models. Use the model name from your own account and check it against the current OpenAI model list.

---

## 3. The input loop and exit words

The loop reads input, sends it to the chat function, prints the reply, and repeats. To stop, the loop checks the lower-cased input against a list of exit words (bye, close, exit, quit).

**How the exit check works.** The check compares whole strings. Typing `exit` stops the loop. Typing `please exit` does not, because the string is not an exact match. The instructor showed this and said that the loop is hard-coded. A chatbot that needs natural exit detection should detect the intent, for example with a model call or a small classifier, not a list of words.

**How the restriction works.** The system message told the model to answer only data science questions and to decline other topics. The instructor showed that "What is the latest political news in India?" was declined, while "Explain deep learning" was answered. He also showed that "How can I close my kernel?" was answered, because the model read the question in a technical sense.

**Correction or clarification.** The instructor called the system-message restriction "a first layer of security", and said that a model would not answer a request to harm someone. A system message is a soft instruction, not a security boundary. A user can often change it with a clever prompt. Real controls use input checks, output checks, moderation endpoints, and limits on what tools the model may call. Treat prompt instructions as one part of a defence, not the defence itself.

---

## 4. The memory problem

When the learner gave their name in one turn and asked for it in the next, the bot said it did not know. The reason is that each request is independent. The model receives only the messages sent in that request. Nothing is stored on the server between calls by default.

The fix is to keep a list of messages and send the whole list each time.

```mermaid
sequenceDiagram
    participant U as User
    participant App as Your code
    participant H as History list
    participant M as Model
    U->>App: Message
    App->>H: Append user message
    App->>M: Send full history (system + all turns)
    M-->>App: Reply
    App->>H: Append assistant reply
    App-->>U: Show reply
```

With the history in place, the bot answered "your name is Swapna" several turns later, and it recalled the first question asked.

---

## 5. Roles: system, user and assistant

Each message in the list has a role. The roles are fixed names that the API understands. A custom name such as "teacher" is not a valid role.

| Role | Who writes it | What it does |
|---|---|---|
| system | The developer | Sets persona, rules, what to answer and what to refuse |
| user | The learner | The question or message |
| assistant | The model's earlier replies, saved by your code | Gives the model the earlier answers so it can stay consistent |

The instructor's analogy: the system role is the classroom rules, the user is the student, and the assistant is the teacher who answers under those rules. A hotel receptionist is another example: the receptionist answers you, but works within rules set by management.

**Correction or clarification.** The instructor said the system and assistant roles are "similar" and that the assistant is "a duplicate of the system". This is not accurate. The system message is a set of instructions, and the assistant role holds what the model said. They are different things, and mixing them up leads to the wrong history. Keep the system message once at the start. Append each user message and each assistant reply in order.

**Correction or clarification.** The instructor said "every call you make is a token" and "every question is a cost". Be precise: the model is billed for input tokens (the whole history plus the new message) and output tokens (the reply). The history grows each turn, so cost grows too.

**History limit.** The Python list has no fixed size limit. The practical limit is the model's context window and the cost. Trim or summarise old turns when the history gets long.

---

## 6. Printing the history

Printing the history list shows each stored message with its role and content. This is the fastest way to debug a chatbot that seems to forget. It also shows the exact text the model received.

---

## 7. LangChain overview (brief)

The instructor said LangChain is a framework that gives one set of building blocks across providers. The main benefit he gave: if you move from OpenAI to Gemini, the prompt logic stays the same, and you change the import, the model object, and the key. He said that if the model name appears in one function rather than in many calls, the change is in one place.

In this class the code used the OpenAI wrapper `ChatOpenAI` with the model name and temperature. The call is `.invoke(prompt)`, and the result is shown as Markdown. The instructor said that `.invoke` stays the same across providers, unlike the provider-specific chat call.

**Correction or clarification.** The instructor said the newer call is "much better". The point that matters for learning is that LangChain adds a layer over provider calls. It does not change how prompts work. Learn the raw API first, as this course does, and then judge whether the layer is worth the extra dependency.

**Version pinning.** The instructor pinned library versions because they change often. Pin versions in your own requirements file as well, and check the release notes before you upgrade.

**Chain.** In LangChain, the `|` operator connects a prompt template to a model to form a chain. The name comes from this chaining. Full chain code is the subject of the next LangChain session.

**Final flow in class.** The flow shown was: the user sends input, LangChain loads the chat history, the prompt is built from history plus input, the model receives it, the reply comes back, and the reply is saved to history.

```mermaid
flowchart LR
    A[User input] --> B[Load chat history]
    B --> C[Build prompt: history plus input]
    C --> D[LLM]
    D --> E[Response]
    E --> F[Save response to history]
    F --> B
```

---

## 8. Flipped interaction

Flipped interaction reverses the usual roles. The model asks questions, and the learner answers. The instructor's example was a data science project planner: the system message told the model to ask one question at a time until it had enough information to build a project plan. The learner starts with a challenge statement (detect fraudulent transactions in a bank) and then answers each question.

The concept matters for interviews, because it is a common pattern for intake forms, interviews and tutoring.

The instructor said that the same code can build a chatbot that remembers answers, and that the chat version needs more LangChain code, which was postponed.

**Practical point.** Each session ID keeps its own history, so two learners do not share one conversation. The instructor mentioned this, and it is a key design point for any multi-user bot.

---

## 9. First Streamlit app

Streamlit is a Python library that builds a web page from Python code. The instructor's first app had:
- A title.
- A text input for name.
- A text area for a longer description.
- A button. When pressed, the code shows a message and prints the values.

The app runs with `streamlit run app.py` in the terminal. It opens a local web address in the browser.

**Installation problems in class.** Many learners had Python not on the system path, or Streamlit not installed, or a blank browser page. The instructor's steps:
1. Install Python 3, and tick "Add Python to PATH" in the installer.
2. Install Streamlit with `python -m pip install streamlit`.
3. Run `streamlit run app.py` from the folder that holds the file.
4. If the page is blank, refresh it. If the page does not open, check browser or firewall restrictions.

**Correction or clarification.** The instructor said the code runs on the base environment in VS Code and that Colab is not needed. This is right for the Streamlit file. A notebook like Colab cannot host a Streamlit server in the same way, so the file is run from a terminal.

**API key errors.** One learner got an "incorrect API key" error. The instructor said the key may contain extra spaces or come from the wrong provider. Use the `getpass` method (typed key, not pasted into code), and check that the key matches the provider.

---

## 10. Concept summary

1. A chat call is stateless. Memory is the list you send each time.
2. System sets the rules. User is the learner's input. Assistant is the model's saved replies.
3. Prompt instructions guide behaviour, but they are not a security control.
4. Exit detection by exact words is brittle.
5. LangChain wraps provider calls in one interface. Learn the raw API first.
6. Flipped interaction is a role reversal where the model asks questions.
7. Streamlit gives a web front end for Python code.

---

## 11. Self-test

1. Why does a plain chat call forget the user's name in the next turn?
2. What goes into the messages list each time you call the model?
3. Name the three roles and say who writes each one.
4. Why is `please exit` not treated as exit in the loop?
5. Give one reason a system message is not a security control.
6. What does the `|` operator do in LangChain?
7. What is flipped interaction?
8. What does `streamlit run app.py` do?

**Answer key**

1. The model only sees the messages in the current request, and the code did not store earlier turns.
2. The system message, then every user message and assistant reply in order, plus the new user message.
3. System (developer), user (learner), assistant (model replies saved by your code).
4. The loop compares the whole lower-cased input with a list of words, so extra words break the match.
5. A user can often override a prompt instruction, so it is only a soft guard.
6. It connects a prompt template, a model and other steps into one chain.
7. The model asks the questions and the learner answers.
8. It starts the Streamlit web server for app.py and opens it in a local address.

---

## 12. Hands-on practice

**Exercise 1: Memory test (20 minutes).** Build the history loop. Say your name in turn one, and ask for it in turn three.
- Pass: the bot gives your name in turn three.

**Exercise 2: Print the history (10 minutes).** Print the list after three turns.
- Pass: you can label each entry as system, user or assistant.

**Exercise 3: Exit words (15 minutes).** Change the exit check so that "please exit" also stops the loop. Test five variants.
- Pass: all five variants stop the loop, and one test shows why word lists are brittle.

**Exercise 4: Flipped interaction (30 minutes).** Write a system message that makes the model interview you for a short project brief, one question at a time.
- Pass: the model asks at least five questions and you answer each one.

**Exercise 5: Streamlit app (30 minutes).** Add a slider and a second button to the first app. Show the slider value when the button is pressed.
- Pass: the page shows the slider value after the button press.

---

## 13. Source gaps and open questions

- The LMS session date should be confirmed (this note uses 16 Oct).
- The Drive folder for this class holds the code. Locate it with the Drive connector and check that the code in these notes matches it.
- The class said Gemini image generation is harder than OpenAI image generation. This is the instructor's view from class, not a verified fact. Check the current Google documentation before you rely on it.
- The LangChain chat version was postponed. Recording 28 covers the next steps.

---

## 14. Coverage checklist

- [x] Recording 27 transcript read in full.
- [x] Reusable chat function.
- [x] Input loop and exit words, with the brittleness point.
- [x] Prompt restriction, with the correction on security.
- [x] Memory problem and history list.
- [x] Roles, with the correction on system versus assistant.
- [x] Token cost, with the correction on billing.
- [x] LangChain overview, with the correction on its value.
- [x] Flipped interaction.
- [x] First Streamlit app and installation issues.
- [ ] LMS date to confirm.
- [ ] Drive folder to locate and check against the code.

## 15. References

- OpenAI chat completions guide: https://platform.openai.com/docs/guides/text-generation
- Streamlit documentation: https://docs.streamlit.io/
- LangChain documentation: https://python.langchain.com/docs/introduction/

Check these pages for current method names and versions. The class used pinned versions that may now be outdated.
