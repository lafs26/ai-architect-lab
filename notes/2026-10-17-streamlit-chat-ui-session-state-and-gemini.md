# 17 Oct 2026: Streamlit Chat Front End, Session State, Message History, and a Gemini Version

**Lesson date:** Not confirmed. Tentatively 17 Oct 2026, from the earlier LMS listing. Check the LMS date header and the Drive folder list before relying on this date, because the session dates in the Drive folder names do not match this file's name.
**LMS recording:** 28, "AI_Chatbot_Development_with_Streamlit_and_Gemini" (about 3 h 22 min, 121,078 characters of transcript)
**Status:** Transcript read to the end. The last few hundred lines of the transcript are garbled by the recording, so the final VS Code virtual environment steps are written from the instructor's words only, not from full text. Corrections are labelled.

---

## 1. Scope

This class built a chat front end, first with OpenAI and then with Gemini. It covered:

1. Running a Streamlit file from the terminal, and why the file must have a `.py` extension and a plain name.
2. How Streamlit reruns the whole script on every interaction, and why state must be initialised.
3. `st.session_state` as a per-browser-session store for the chat history.
4. The display loop, the input box, and appending user and assistant messages.
5. The API call, which sends the whole history every time.
6. A sidebar for typing the API key at runtime, with a password field.
7. A "Clear chat" button and a spinner while the model answers.
8. Troubleshooting: Python on PATH, a blank page, and local browser restrictions.

```mermaid
flowchart TD
    A[Streamlit runs file top to bottom] --> B[Initialise session_state messages if missing]
    B --> C[Display every stored message]
    C --> D[User types in chat input]
    D --> E[Append user message to history]
    E --> F[Call model with full history]
    F --> G[Display reply and append it to history]
    G --> A
```

---

## 2. Running a Streamlit file

The file is run from the terminal with `streamlit run <file>.py`. Streamlit starts a local web server and opens the page in a browser. The file name should contain no spaces and should end in `.py`. The instructor recommended names such as `openai_bot.py`. If `streamlit` is not recognised as a command, the fallback in class was `python -m streamlit run <file>.py`, which calls the Streamlit module through the Python that is installed.

**Correction or clarification.** The instructor said the file name "doesn't matter" in one answer, then recommended removing spaces. Spaces can work, but a path with spaces or a different Python environment caused most errors in this class. Keep the name simple.

---

## 3. Rerun model

Streamlit runs the whole script from top to bottom on every interaction, including each button press and each message typed. The instructor's point: any variable that should survive a rerun must be stored in `st.session_state`. Everything else is recreated each time.

This is the single most important idea for the chat app. Without it, the history is recreated as an empty list on every message, and the bot forgets everything.

---

## 4. Session state as the chat memory

`st.session_state` is a dictionary-like store that Streamlit keeps for each browser session. The chat code uses one key, `messages`, which holds a list of dictionaries. Each dictionary has a `role` and a `content`.

The initialisation pattern:
- If `messages` is not in session state, create an empty list.
- Then, on the first run, add a greeting from the assistant.

The display pattern:
- For each message in the list, show it with `st.chat_message(role)` and write the content.

The input pattern:
- `st.chat_input` returns the user's text when Enter is pressed, or nothing.
- If there is text, show it, append it as a user message, call the model, show the reply, and append the reply as an assistant message.

**Correction or clarification.** The instructor said session state is "like one big book" that "will be stored across the reruns" and described it as lasting for the whole user session. In class the history disappeared when the page was refreshed, and that is the expected behaviour for session state. It is not a database. If the server stops, the history is gone. A saved history needs a file or a database.

**Correction or clarification.** The instructor said `st.chat_message` is just "a display" and that the loop is "not a loop". The display loop is a loop over the stored list. The input is handled once per run, when text arrives.

---

## 5. The model call and the history

The key point the instructor made, and it is the one that matters for cost and interviews: the API does not remember anything on its own. The code sends the whole list every time. Each call includes the system message, every earlier user message and every earlier assistant reply, plus the new message.

This is why a follow-up question worked. After "Explain what is SIP", the question "how much investment should I do to get a return of one lakh?" was answered in the context of SIP, because the history was sent with the new message.

```mermaid
sequenceDiagram
    participant B as Browser
    participant S as Streamlit script
    participant SS as session_state.messages
    participant M as Model API
    B->>S: User presses Enter
    S->>SS: Append user message
    S->>M: Send system prompt + full messages list
    M-->>S: Reply text
    S->>SS: Append assistant reply
    S-->>B: Rerun and show all messages
```

**Cost.** The whole history is billed as input tokens on every call, so the cost grows with each turn. The instructor said that Python lists have no fixed size limit, but the model has a context window, and very long histories fail or cost too much. Trim or summarise old turns in real systems.

**Correction or clarification.** The instructor said the model "keeps asking the same questions" and "connects the dots" because it has memory. The memory is the list the code sends, not the model. Each answer is produced from what was sent in that one request.

**Correction or clarification.** Model and date questions: in class the bot gave different dates for the same question, including 2023 and 2025 values. A model does not know today's date unless the code supplies it. Pass the current date in the system prompt if the app needs it.

---

## 6. The system prompt for a persona

The class used a banking assistant named "Eva" with a system prompt that set the role, the name, and the topic limits. When asked its name, the bot answered with the name in the prompt. When asked an off-topic question (for example, a film star), it declined.

The lesson: the system prompt controls persona, tone and scope. As in the 16 Oct notes, it is a soft instruction, not a security boundary.

---

## 7. Sidebar and runtime API key

The class added a sidebar with a text input for the Gemini API key, using a password field so the key is hidden on screen. The key is stored in session state for the session and passed to the client. The page then shows whether the key is set.

The instructor's note: the sidebar validation in class only checked that something was typed. A typed wrong key passed the check and failed later, with an error when the model was called. A real check would call a cheap endpoint before saving the key.

**Correction or clarification.** The instructor said Gemini keys have no typical prefix, while OpenAI keys start with `sk`. Gemini AI Studio keys commonly start with `Google-key prefix`. Check the key format in your own account, and never commit a key to a repository. The repository rule for this course is to grep for `Google-key prefix` before each commit.

---

## 8. Clear chat, spinner and rerun

- A "Clear chat" button resets `messages` to a fresh greeting and shows a success message. The rerun happens because a button press is an interaction.
- A spinner (`st.spinner`) shows a waiting indicator while the model call runs.
- A "Send balloons" button is a built-in Streamlit effect for a visual check.

**Correction or clarification.** The instructor described the spinner as showing the model's "thinking", like ChatGPT. The spinner only shows that the Python code is waiting for the call to return. It does not show the model's reasoning. Do not describe it as reasoning in an interview.

---

## 9. Model names and the Gemini switch

The Gemini call in class was made with the current `google-genai` client (`genai.Client(api_key=...)`, then `client.models.generate_content(model=..., contents=...)`). The instructor said an older call form still worked for some learners, but it was deprecated, and that model names change, so learners should try the names from the model list until one works.

The free Gemini tier limits how many calls are allowed in a period. The instructor said a "resource exhausted" error means the model's usage is used up for now, not that the code is wrong. Switch to another model in the list, or wait.

**Correction or clarification.** The instructor said that the old package has been deprecated and replaced. Check the current package names in the Google documentation before you install.

---

## 10. Troubleshooting from class

Most of the class time went to getting Streamlit to open. The causes seen in class, in the order that solved them:

1. **Python not on PATH.** The Python installer has a checkbox "Add Python to PATH". Tick it and reinstall if needed. Without it, `python` or `streamlit` is not found.
2. **Wrong environment.** Packages were installed into one Python (for example, Anaconda) and the file ran with another. Install packages and run the file with the same interpreter. In VS Code, select that interpreter and restart the editor.
3. **File path errors.** A path with backslashes, wrong quotes, or a wrong file name stopped the key from loading. Use a simple path, a `.txt` file name with no spaces, and read the file with `open` and `.strip()` to remove trailing spaces. A raw string prefix (`r"..."`) avoids backslash escapes.
4. **Blank browser page.** Causes seen: a browser policy, a security or privacy setting, a local network permission, or an interrupted run. Steps that were tried: refresh, restart VS Code, close the terminal process with Ctrl+C before rerunning, open in another browser or an incognito window, and check that the local network address opens.
5. **Connection error.** Streamlit uses a WebSocket between the browser and Python. If the browser blocks it, the page loads blank or shows a connection error.

**Correction or clarification.** The instructor said the issue was "always a firewall" or "a blockage". Most of the cases above were path, environment or PATH issues. Check the simple causes first, then browser settings.

---

## 11. Concept summary

1. Streamlit reruns the whole script on each interaction.
2. `st.session_state` keeps the chat history for one browser session.
3. The whole history is sent with each model call. The API does not store it for you.
4. Each call costs more as history grows.
5. A system prompt sets persona and scope.
6. A sidebar password field takes a key at runtime, but needs real validation.
7. Spinners show waiting, not model reasoning.
8. Most setup failures come from PATH, the wrong interpreter, or file paths.

---

## 12. Self-test

1. What does Streamlit do each time the user presses Enter?
2. Why must the message list live in `st.session_state`?
3. What does the code send to the model on each call?
4. Why does a follow-up question work?
5. What does `type="password"` do in the sidebar input?
6. What does a "resource exhausted" error mean?
7. What does the spinner show?
8. Name two causes of a blank Streamlit page.

**Answer key**

1. It reruns the whole script from the top.
2. A plain variable is recreated on every rerun, so the history would be lost.
3. The system prompt, every earlier user message and reply, and the new user message.
4. The earlier turns are sent again, so the model can use them.
5. It hides the typed characters on screen.
6. The free usage limit for that model has been reached. Try another model or wait.
7. That the code is waiting for the call to return, not the model's reasoning.
8. Python not on PATH, a wrong interpreter, a browser policy or security setting, or a blocked WebSocket.

---

## 13. Hands-on practice

**Exercise 1: First Streamlit page (15 minutes).** Create a file with a title and a text input. Run it with `streamlit run`.
- Pass: the page shows your title and the input value after Enter.

**Exercise 2: Session state counter (20 minutes).** Store a counter in `st.session_state` and increase it with a button.
- Pass: the count goes up on each press, and resets on a page refresh.

**Exercise 3: Chat with history (30 minutes).** Build the chat loop with session state, a system prompt and a display loop.
- Pass: a follow-up question is answered in context.

**Exercise 4: Token growth (20 minutes).** Print the number of messages in the history after each turn, then estimate the input size growth.
- Pass: you can state how the input grows with each turn.

**Exercise 5: Sidebar key check (25 minutes).** Add a check that calls a cheap model endpoint before the key is accepted.
- Pass: a wrong key shows an error before the chat starts.

---

## 14. Source gaps and open questions

- The LMS date should be confirmed (this note uses 17 Oct).
- The last part of the transcript, the virtual environment steps, is garbled in the recording. Check the Drive file and the instructor's chat posts for the exact commands.
- The Drive file holding the full code should be checked against this note.
- The LangChain chat version was postponed again. Recording 29 covers the next steps.

---

## 15. Coverage checklist

- [x] Recording 28 transcript read to the end (the final lines are garbled).
- [x] Streamlit run command and file naming.
- [x] Rerun model and session state.
- [x] Display, input and append loop.
- [x] Full history sent on each call, with cost.
- [x] System prompt persona.
- [x] Sidebar password input, with the validation gap.
- [x] Clear chat, spinner and balloons.
- [x] Gemini client and model switching.
- [x] Troubleshooting causes.
- [ ] Virtual environment steps (garbled, check Drive).
- [ ] LMS date to confirm.

## 16. References

- Streamlit documentation: https://docs.streamlit.io/ (session state, chat elements, sidebar)
- Google AI for Developers, Gemini API: https://ai.google.dev/gemini-api/docs
- OpenAI API reference: https://platform.openai.com/docs/api-reference

Check these pages for current method names and model lists before you cite a specific call.
