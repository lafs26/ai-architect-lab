# Build StudyBuddy: a Gemini chatbot that answers from your own notes

**Created:** 2026-12-19
**Subject:** Calling an LLM API from Python, managing conversation state, and building a chat UI (the Learnbay GenAI track from the prompt-engineering and Gemini lessons, Oct 2–23)
**Time needed:** about 6 hours over 4 to 5 sessions of 60 to 90 minutes

---

## 1. What you will learn and build

You will build **StudyBuddy**, a small web chat app. You type a question about your study notes, it answers, and it remembers what you asked earlier in the same conversation. The app runs on your laptop in a browser.

By the end you will be able to:

- Send a prompt to the Gemini API from Python and read the reply.
- Explain why a chatbot must resend the history on every call. A model holds no memory between calls.
- Use a **system instruction** to set the bot's role and rules.
- Control output with **temperature**.
- Put the conversation into a **Streamlit** chat UI and keep it in `st.session_state`.
- Ground answers in your own text files by putting them into the prompt. This is the simplest form of **RAG** (retrieval-augmented generation), which the course covers properly later.

**Final result:** a browser chat page where you ask questions about your own `.md` notes, get answers that name the note they came from, and can clear the chat.

---

## 2. Assumptions and what you need first

I made these assumptions so the steps are concrete. If yours differ, adjust the relevant step.

| Item | Assumed | Why it matters |
|---|---|---|
| Starting skill | You can run commands in a terminal and read basic Python. You know frontend work well, so HTML and JavaScript are not needed. | The steps use Python only. |
| Python | Python 3.10 or newer | `google-genai` and Streamlit both need a modern Python. |
| Editor | VS Code (the course had a VS Code session on 18 Oct) | Any editor works. |
| API access | A free Gemini API key from Google AI Studio | You need a key to call the model. |
| OS | macOS or Windows (commands below show both where they differ) | Activation and path commands differ. |
| Time | 60 to 90 minutes per session | The milestones are sized to fit. |

**Before you start, you need:**

1. Python 3.10+. Check with `python3 --version` (macOS) or `python --version` (Windows).
2. A Gemini API key. Sign in to Google AI Studio, create an API key, and copy it. Keep it secret. Do not paste it into code you share or commit to Git.
3. A project folder, for example `studybuddy/`.

**Terms used in this guide**

- **LLM (large language model):** the model that generates text one token at a time.
- **Token:** a chunk of text (roughly a word or part of a word). Models are priced and limited in tokens.
- **System instruction:** standing rules sent with every request, such as "You are a tutor."
- **Temperature:** a setting from 0 (more predictable) to higher values (more varied). Lower values suit factual answers.
- **Session state:** Streamlit's memory that survives reruns of the page, which happen on every interaction.
- **RAG (retrieval-augmented generation):** supplying the model with relevant text from your own documents before it answers.

---

## 3. How the pieces fit together

The whole app is a loop. Learn this picture first, because every milestone is one part of it.

```mermaid
flowchart LR
    U[You type a question] --> UI[Streamlit chat box]
    UI --> H[(Chat history list)]
    H --> REQ[Request = system instruction + notes + full history]
    REQ --> API[Gemini API]
    API --> R[Reply text]
    R --> H
    R --> UI
```

The sequence below shows one question in detail.

```mermaid
sequenceDiagram
    participant You
    participant App as StudyBuddy (Python)
    participant Gemini as Gemini API
    You->>App: "What is temperature?"
    App->>App: Append user message to history
    App->>Gemini: system instruction + notes + entire history
    Gemini-->>App: Reply text (generated from that input only)
    App->>App: Append model reply to history
    App-->>You: Show reply in chat
    Note over App,Gemini: The next question resends the whole history. The model does not remember the previous call.
```

**Key idea:** the model is stateless. Your code gives it the memory by resending everything each time. This is why long chats get more expensive and eventually overflow the model's context window.

---

## 4. Milestones and steps

Each milestone ends with a working artifact and a check. Do not start the next milestone until the check passes.

### Milestone 1: First API call (about 20 minutes)

**Goal:** send one prompt to Gemini and print the reply.

**Step 1.1: Create a virtual environment.** This keeps this project's packages separate from the rest of your system.

macOS or Linux:
```bash
cd studybuddy
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):
```powershell
cd studybuddy
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Your prompt should now start with `(.venv)`.

**Step 1.2: Install the Google Gen AI SDK.**
```bash
pip install --upgrade google-genai
```

**Step 1.3: Store your key in an environment variable.** The SDK reads it automatically when you create a client.

macOS or Linux:
```bash
export GEMINI_API_KEY="paste-your-key-here"
```

Windows (PowerShell):
```powershell
$env:GEMINI_API_KEY="paste-your-key-here"
```

This setting lasts only for the current terminal window. Run it again in each new window.

**Step 1.4: Create `hello.py`.**
```python
from google import genai

client = genai.Client()  # reads GEMINI_API_KEY from the environment

MODEL = "gemini-2.5-flash"  # check the Models page for the current name and change it if needed

response = client.models.generate_content(
    model=MODEL,
    contents="In two sentences, what is a token in an LLM?",
)
print(response.text)
```

**Step 1.5: Run it.**
```bash
python hello.py
```

**Expected result:** two sentences explaining tokens.

**Check:**
- Output appears: pass.
- `ModuleNotFoundError: google`: the virtual environment is not active. Activate it (step 1.1) and rerun.
- `404 ... model not found`: the model name is out of date. Copy the current name from the Gemini API models documentation and replace `MODEL`.
- An authentication or API key error: check that `GEMINI_API_KEY` is set in this same terminal (`echo $GEMINI_API_KEY` on macOS or Linux, `echo $env:GEMINI_API_KEY` in PowerShell).

**Why it matters:** this single call is the core of every GenAI application. The rest of the project only adds memory, rules, and a UI around it.

---

### Milestone 2: A chat that remembers (about 30 minutes)

**Goal:** make the bot answer follow-up questions in context. Test it in the terminal first, where bugs are easy to see.

**Step 2.1: Add a history list and a system instruction.** Create `chat_cli.py`:

```python
from google import genai
from google.genai import types

client = genai.Client()
MODEL = "gemini-2.5-flash"  # use the current name from the models page

SYSTEM = (
    "You are a patient GenAI tutor. Explain concepts simply, give one example, "
    "and say clearly when you are not sure."
)

history = []  # every turn is appended here and resent with each request

print("StudyBuddy CLI. Type 'quit' to exit.")
while True:
    user_text = input("You: ").strip()
    if user_text.lower() == "quit":
        break

    history.append(types.Content(role="user", parts=[types.Part(text=user_text)]))

    response = client.models.generate_content(
        model=MODEL,
        contents=history,  # the whole conversation, every time
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM,
            temperature=0.4,
        ),
    )

    reply = response.text
    history.append(types.Content(role="model", parts=[types.Part(text=reply)]))
    print(f"Bot: {reply}\n")
```

**Step 2.2: Run it and test memory.** Ask: "What is an embedding?" Then ask: "Give me a one-line example of that." The word "that" only makes sense if the bot remembers the previous answer.

**Expected result:** the second answer refers to embeddings without you repeating the word.

**Check:**
- Follow-up makes sense: pass.
- Follow-up is confused: the history is not being appended. Print `len(history)` after each turn. It should go up by 2 per exchange.

**Exercise 2A (try first, then compare with the hint):**
Make the bot forget. Add a command so that typing `reset` clears `history`. Test that the question "what did I just ask?" gets a confused answer afterward.

*Hint:* add `if user_text.lower() == "reset": history.clear(); continue` before the append.

**Why it matters:** this is how every chatbot works. Sending the full history is also the cause of rising cost and of context-length errors in long chats.

---

### Milestone 3: Temperature and system instructions in practice (about 20 minutes)

**Goal:** see how the two settings change the answers, so you choose them on purpose.

**Step 3.1: Run the same prompt at two temperatures.** Create `compare_temp.py`:

```python
from google import genai
from google.genai import types

client = genai.Client()
MODEL = "gemini-2.5-flash"
prompt = "Give me a name for a study app."

for temp in (0.0, 1.2):
    r = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=temp),
    )
    print(f"temperature={temp}: {r.text.strip()}")
```

Run it two or three times.

**Expected result:** temperature 0.0 gives nearly the same name each run. Temperature 1.2 varies more.

**Check:** the outputs differ as described. If the lower temperature still varies, that is normal. Lower temperature reduces variation but does not guarantee identical output.

**Step 3.2: Change the system instruction.** Replace the `SYSTEM` text in `chat_cli.py` with: "You answer in exactly three bullet points." Ask one question.

**Expected result:** three bullets.

**Check:** if it ignores the rule, make the instruction more specific and state the format explicitly. Vague rules are followed less reliably.

**Exercise 3A:** write a system instruction for a **strict** tutor that answers only about GenAI and refuses other topics. Test it with an off-topic question (for example, "best pizza in Boston"). Record whether it refused.

*Why it matters:* the system instruction is where you set product behavior. In a real product, that is the first place to look when output is wrong.

---

### Milestone 4: Put the chat into a web page with Streamlit (about 45 minutes)

**Goal:** the same chat in a browser, with a message box and a clear button.

**Step 4.1: Install Streamlit.**
```bash
pip install --upgrade streamlit
```

**Step 4.2: Create `app.py`.**

```python
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="StudyBuddy")
st.title("StudyBuddy")

client = genai.Client()
MODEL = "gemini-2.5-flash"
SYSTEM = "You are a patient GenAI tutor. Be concise and say when you are unsure."

# Session state survives reruns. Streamlit reruns the whole script on each click or message.
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    if st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()

# Redraw the earlier messages on every rerun
for msg in st.session_state.history:
    role = "user" if msg.role == "user" else "assistant"
    with st.chat_message(role):
        st.markdown(msg.parts[0].text)

prompt = st.chat_input("Ask about GenAI")
if prompt:
    st.session_state.history.append(
        types.Content(role="user", parts=[types.Part(text=prompt)])
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = client.models.generate_content(
                model=MODEL,
                contents=st.session_state.history,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM,
                    temperature=0.4,
                ),
            )
        st.markdown(response.text)

    st.session_state.history.append(
        types.Content(role="model", parts=[types.Part(text=response.text)])
    )
```

**Step 4.3: Run it.**
```bash
streamlit run app.py
```

Streamlit opens `http://localhost:8501` in your browser.

**Expected result:** a chat box at the bottom. Your messages and the bot's replies appear as bubbles. Clear chat empties the conversation.

**Check:**
- Chat works and follow-ups are in context: pass.
- Clicking anything wipes the chat: you forgot the `if "history" not in st.session_state` guard, or you stored the history in a normal variable instead of `st.session_state`.
- `Clear chat` does nothing: make sure the button is inside `with st.sidebar:` and that `st.rerun()` is called after the reset.

**Why it matters:** Streamlit reruns your whole script on each interaction. Understanding session state is the difference between a demo and a usable app. This is the same pattern as state management in frontend frameworks, which you already know well.

---

### Milestone 5: Final project, answer from your own notes (about 60 to 90 minutes)

**Goal:** StudyBuddy answers from a folder of your `.md` notes, names the note it used, and says so when the notes do not cover a question.

**Step 5.1: Create a notes folder with at least two files.**

```
studybuddy/
  app.py
  my_notes/
    transformers.md
    prompting.md
```

Write three to five short sentences in each file. Use real content from your course notes if you have it. Keep each note under about 1,000 words for this project.

**Step 5.2: Load the notes.** Add this function near the top of `app.py`:

```python
from pathlib import Path

MAX_NOTE_CHARS = 60_000  # a simple cap so the prompt stays a manageable size

def load_notes(folder: str = "my_notes") -> str:
    parts = []
    for path in sorted(Path(folder).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        parts.append(f"### FILE: {path.name}\n{text}")
    combined = "\n\n".join(parts)
    return combined[:MAX_NOTE_CHARS]

NOTES = load_notes()
```

**Step 5.3: Make the system instruction grounded.** Replace `SYSTEM` with a version that includes the notes:

```python
GROUNDED_RULES = (
    "You are StudyBuddy. Answer ONLY using the NOTES provided below. "
    "Name the file you used in brackets, for example [prompting.md]. "
    "If the notes do not contain the answer, say: 'My notes do not cover this.' "
    "Do not invent facts.\n\nNOTES:\n"
)
SYSTEM = GROUNDED_RULES + NOTES
```

**Step 5.4: Test it.**

1. Ask a question answered in one of your notes. Expected: a correct answer with the file name in brackets.
2. Ask something the notes do not cover, such as "What is the capital of France?" Expected: "My notes do not cover this."
3. Ask a question that spans two notes. Expected: an answer that cites both files.

**Check:**
- Right answer with the right citation: pass.
- It answers from general knowledge instead of the notes: tighten the rule, for example: "If a sentence is not supported by a note, do not write it."
- It cites a file that does not contain the claim: this is a real failure mode. Note it. You will measure it properly in the RAG evaluation lessons later in the course.

**Step 5.5: Add a small "sources used" display (stretch).** Ask the model to end each reply with a line `Sources: <file names>`. Show that line in the UI. Confirm the list matches the files it actually used.

**Final completion criteria (all must pass):**

- [ ] `streamlit run app.py` starts without errors.
- [ ] A follow-up question uses context from the previous answer.
- [ ] Clear chat resets the conversation.
- [ ] At least three questions answered from the notes, each citing the correct file.
- [ ] At least one question the notes do not cover gets the refusal sentence.
- [ ] The API key is not written in any file (`grep -r "Google-key prefix" .` returns nothing; the key starts with `Google-key prefix`).
- [ ] You can explain, in two sentences each: why the history is resent, and why the system instruction is the first thing to check when output is wrong.

---

## 5. Beginner mistakes and troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: google` or `streamlit` | Virtual environment not active, or installed into the wrong Python | Activate `.venv` and rerun `pip install ...` |
| `GEMINI_API_KEY` error or `401`/`403` | Key not set in this terminal, or copied with a space | Re-export it in the same terminal; regenerate the key if needed |
| `404 model not found` | Model name changed | Copy the current name from the models page |
| The bot ignores earlier messages | History not appended, or a new list created each turn | Append user and model messages; keep one `history` list |
| Chat wipes on every click (Streamlit) | Missing session-state guard | Wrap the init in `if "history" not in st.session_state` |
| Answers are long and drift off topic | Temperature too high or no output rule | Lower temperature to 0.2 to 0.4; state the format in the system instruction |
| Answers from general knowledge, not notes | Grounding rule too weak | Add "do not write any sentence not supported by a note" |
| Replies get slow or fail after many turns | The full history is growing | Keep the history short (for example, last 10 turns) or summarize older turns |
| You accidentally committed the key | Key in code | Revoke it in AI Studio, create a new key, and remove the old one from Git history |

**Useful habit:** print the request before you blame the model. Add `print(SYSTEM[:300])` and `print(len(history))` while debugging. Most "the AI is wrong" bugs are input bugs.

---

## 6. What to try next (after the project)

Do these in order. Each one builds on the project without changing what you have.

1. **Real retrieval instead of pasting all notes.** Split the notes into chunks, convert each to an embedding, and fetch only the top matches per question. The course covers text splitters, embeddings, and vector stores (FAISS or Chroma) in the lessons from 30 Oct onward. Compare answer quality with and without retrieval.
2. **Structured output.** Ask for JSON with `answer`, `source_files`, and `confident` fields. Validate it with Pydantic. Covered in the LCEL and parsers lesson.
3. **Measure before you improve.** Write 10 question and expected-answer pairs for your notes. Count how many answers cite the right file. This is the start of RAG evaluation, which the course covers in the November lessons.
4. **A second provider.** Repeat Milestone 2 with the OpenAI SDK. Compare which part of your code changes (only the client and the call, if you kept the loop separate).
5. **Deploy a demo.** Streamlit Community Cloud can host `app.py`. Keep the API key in the platform's secrets settings, not in the code.

---

## 7. Project files, checklist and repo log

Files you will have at the end:

```
studybuddy/
  .venv/             (not committed)
  hello.py           (milestone 1)
  chat_cli.py        (milestone 2)
  compare_temp.py    (milestone 3)
  app.py             (milestone 4 and 5)
  my_notes/*.md      (your notes)
```

Add `.venv/` to `.gitignore` before you commit the project.

**Final checklist**

- [ ] Milestone 1 `hello.py` prints a reply.
- [ ] Milestone 2 follow-up question works in the terminal.
- [ ] Milestone 3 temperature comparison observed.
- [ ] Milestone 4 Streamlit chat runs and clear works.
- [ ] Milestone 5 grounded answers with citations and the refusal case.
- [ ] No API key in any file.

**Sources and notes for accuracy**

- The Gemini SDK install and call pattern (`pip install --upgrade google-genai`, `genai.Client()`, `client.models.generate_content`) was checked against the Google Gemini API "Getting started" documentation at ai.google.dev. Model names in the docs change often, so copy the current one before you run the code.
- The lesson sequence referenced in section 6 is from the course index in `notes/COURSE-INDEX.md`.
- Streamlit's session-state and rerun behavior is described in Streamlit's documentation for `st.session_state`, `st.chat_input`, and `st.chat_message`. Check those pages if an API name has changed since this guide was written.
