# 10 Oct 2026: Prompt Task Patterns, Roles, and Chain of Thought

**Lesson date:** Saturday 10 Oct 2026 (the instructor says "today, 10th October" on screen, and the class ran as a Saturday morning session).
**LMS recording:** 25, "Learnvista_Prompt_Engineering_Training_Essentials" (about 3 h 22 min, 684 timestamped lines)
**Drive folder:** Not yet located. The instructor created a file in the drive for the class; the exact folder is still to be confirmed.
**Status:** Full transcript read. Concept notes with code explained in words. Corrections are labelled. The Gemini demonstration was postponed in class.

---

## 1. Scope

This class moved from the basic API call to the common task patterns an engineer will meet, and it set out a clear view of roles.

1. A reusable function for the chat call, so the same code can run many prompts.
2. Roles and character: the system message, the user message, the assistant reply, persona and tone.
3. Zero-shot classification (sentiment of product reviews, with no examples).
4. Few-shot classification (the same task with labelled examples).
5. Structured output with paired input and output.
6. Code generation (a machine learning pipeline for the Titanic data set) and SQL generation.
7. Information extraction from a clinical note into a table.
8. Translation into several languages.
9. Chain of thought, with a worked pen-counting example.
10. A boundary: the difference between using a chat application and building on a model through an API.

```mermaid
flowchart TD
    A[Reusable get_completion function] --> B[Roles: system, user, assistant]
    B --> C[Zero-shot: no examples]
    C --> D[Few-shot: examples in the prompt]
    D --> E[Structured output: review and response pairs]
    E --> F[Task patterns: code, SQL, extraction, translation]
    F --> G[Chain of thought: step-by-step reasoning]
```

---

## 2. A reusable function for the chat call

**Concept.** Every prompt in this class went through one function. The function takes a prompt and an optional model name and temperature, builds a messages list with a single user message, calls the chat endpoint, and returns the response. The instructor said the same function was called "a hundred times" in the class.

**Why it matters.** Each prompt is a different *input*. The function is the *back end*. Separating them is standard practice: one place to change the model, the temperature or the error handling.

**Front end and back end, as the instructor used it.** The instructor treated the notebook cell that *defines* the prompt as the back end, and the cell that *calls* it with a user question as the front end. The instructor said this was a simplification because there was no real user interface in the notebook.

**Correction or clarification.** The instructor used the call `openai.ChatCompletion.create` in the code and said it was current. That is the form from the older OpenAI Python SDK (before version 1.0). In the current SDK the call is `client.chat.completions.create`, where `client` is an `OpenAI(...)` object. The instructor also said that if you use the client-object method, the call should be on `client`, and if you use the package-level key, the call should be on `openai`. That is right for the older SDK. For the current SDK, use the client object. The 4 Oct notes cover this.

---

## 3. Roles, personas and tone

This was the most confusing part of the class, because students mixed up user, system, assistant, persona and tone. The instructor's corrected picture:

- **User:** the person asking. In a message list, the content of the user role is the question.
- **Assistant:** the model's reply, which returns to the user through the app.
- **System:** the instructions the developer gives the model. These sit behind the chat and shape how the model answers. The instructor said that a model cannot know how to answer without instructions, so the system message is where those instructions go.
- **Persona (or character):** the character the model is asked to adopt, for example "act as a product review analyst" or "act as a nutritionist".
- **Tone:** how the model talks, for example polite or rude. The instructor's example was capital letters and blunt wording reading as rude.

```mermaid
sequenceDiagram
    participant U as User message
    participant S as System instructions
    participant M as Model (for example GPT-4o mini)
    participant A as Assistant reply
    U->>M: Question (role user)
    S->>M: Rules, persona, tone (role system)
    M-->>A: Generated text (role assistant)
    A-->>U: Shown to the person
```

**Correction or clarification.** Three corrections.
1. The instructor said the system message is "mandatory". In the chat API, the system message is optional. If you do not send one, the model uses its default behaviour. The instructor later said the same thing ("it is not compulsory"), so the two statements conflict. Use the optional reading.
2. The instructor's "persona vs role" split (role is the job, persona is the character) is a useful thinking aid. In practice both usually go in one system message. The API does not enforce a difference.
3. The instructor distinguished the chat application (for example ChatGPT) from the model behind it (for example GPT-4o mini). This is correct. The application can change which model it uses, so the model name in your code is what you control.

**The instructor's point about training.** The instructor said a prompt engineer does not train the model in the sense of changing its weights. The prompt engineer shapes the input and the instructions. Training a new model or a new behaviour is a different job, and the instructor said it is expensive. This is consistent with the 3 Oct notes.

---

## 4. Zero-shot classification: sentiment of product reviews

**Task.** Two product reviews, one positive (a Bluetooth speaker) and one negative (a kitchen blender that fails on tough food). The prompt asks the model to act as a product review analyst and to answer with one word: positive, negative or neutral.

**What zero-shot means here.** No example of the answer is given. The model relies on what it learned in pre-training. The instructor's definition: "there is no specific example that you have given".

**The code pattern taught.**
1. Put the reviews in a list.
2. Loop through the list. For each review, build a prompt that holds the persona, the instruction (one of the three labels) and the review text.
3. Call the reusable function and store the answer.
4. Pair each review with its answer and print the pair, so the reader sees review then response.

**Why pairs.** The instructor showed that printing all reviews and then all answers confuses the reader. Pairing with `zip` gives the reader a clear review-response sequence. The instructor's conclusion: the user needs to see which answer goes with which review.

**Check the answers.** Both reviews were labelled correctly in class.

---

## 5. Few-shot classification: the same task with examples

**Task.** The same two reviews, but this time the prompt gives labelled examples first. The examples were a positive phone review and a negative laptop review. The instructor also asked for a smiley face instead of the words, to show that the output format can change.

**What few-shot means here.** The prompt holds one or more examples of input and the expected output. The instructor's wording: "how a positive review looks and how a negative review looks".

**Why this matters.** The examples teach the format and the reasoning pattern. Changing the output style (words, symbols or letters) requires only changing the instruction and the examples.

**Correction or clarification.** Few-shot is a count of examples, and the instructor said "anything between three and four" and "anything above one". The usual definition is "two or more", and the term describes what you provide, not a fixed number. The 3 Oct notes cover this in detail.

**Points the instructor made.**
- The examples do not have to match the reviews in topic. The sentiment examples used a phone and a laptop; the test reviews were a speaker and a blender. The model still classified correctly.
- The examples can use any wording or symbols your team uses. The model follows the pattern you give.
- The model understands sentiment through the meaning of its words, and the instructor said this is where the older NLP steps (bag of words, TF-IDF, word vectors) are now handled inside the model.

---

## 6. Code generation: a Titanic model pipeline

**Task.** A prompt asks the model to act as a machine learning expert and to generate Python code for the Titanic data set. The requested steps: loading, pre-processing, exploratory analysis, visualisation, a train-test split, three models (logistic regression, decision tree and random forest), evaluation, and a recommendation.

**What the instructor showed.** The model returned a complete notebook-style script that covered each step. The instructor said that a student could paste the code into Jupyter, run it, and debug any version issues.

**The instructor's three points.**
1. Writing the prompt is faster than writing the pipeline by hand.
2. The student still needs to understand the code, because the model can skip steps or make mistakes. The usual disclaimer ("ChatGPT can make mistakes") applies.
3. Debugging is still required. A prompt can ask the model to debug its own errors, but the student must read the output.

**Practical rule.** Use generated code as a first draft. Check each step against what you know about the data (missing values, leakage, class balance) before you trust the final model choice.

---

## 7. SQL generation

**Task.** A prompt asks the model to act as an SQL expert and write a query for the top five salaries in the data science department, given a short table schema.

**The instructor's point.** The student did not need to know SQL to ask for the query, but a person who does know SQL can check it. The instructor's warning: a model can produce a query that looks correct and returns wrong results, so run it on test data.

**Correction or clarification.** The instructor said a query "can be validated". In practice, validate by running it against a test database and comparing a few results against a hand check.

---

## 8. Information extraction from a clinical note

**Task.** A clinical note written by a doctor, full of abbreviations (CAD, DM2, CHF). The prompt asks the model to extract symptoms, mark each one as present or denied, give a probability (high, medium or low) with a reason, present the result in a markdown table, expand every acronym, and add an appendix table for the acronyms.

**What it shows.** Information extraction turns free text into structured output. The instructor said this is common in medical and legal work, where a long document has to yield specific fields.

**Important limit.** The instructor's example used a clinical note as a teaching case. Any medical use needs clinical validation and professional oversight. The model's probability labels are not clinical measures.

---

## 9. Translation

**Task.** A short English greeting translated into several Indian languages and others. The prompt set the role (an expert translator), the source and target languages, and the text.

**What the class found.**
- Most languages came out well. The instructor asked the students to check their own languages.
- Some outputs were wrong or unclear. Kannada and Tulu looked similar in the output. One reply said that Dravidian is a language family, not a single language, and asked for clarification.
- The instructor said that a model may not be trained well on every language, and that newer models usually do better.

**Practical rule.** Check translations with a native speaker before you publish them. Do not rely on the model alone.

**Token note.** The instructor said that translating many languages uses many tokens. Test with one or two languages first.

---

## 10. Chain of thought

**Concept.** Chain of thought asks the model to work through a problem step by step before it gives the answer. The instructor's example:

- Question: a shop bought 20 pens on Monday, 30 on Tuesday and 50 on Wednesday, and sold 15 on Friday. How many are left?
- With "think step by step", the model listed the total bought (100), the total sold (15), and then subtracted to give 85.
- Without that instruction, the model still gave a step-by-step answer in this case, because it had been trained to do so. The instructor said that newer models often explain their working even when asked for the answer alone.

**The instructor's points.**
1. Chain of thought is a prompting technique, not a model. The model's training decides how much it explains.
2. The technique helps with multi-step problems: arithmetic, logic and research-style reasoning.
3. For simple questions the difference is small. It shows up in harder problems.

**Correction or clarification.** The instructor said the model is "trained on chain of thought". Some models are trained to reason step by step, which is a training property. The prompt asks for steps and the model decides how to show them. Treat "trained on CoT" as a model property and "step by step" as a prompt request.

**Reference.** Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (2022), arXiv:2201.11903. Cited from my knowledge of the paper, not re-fetched.

---

## 11. Application versus model

The instructor ended the theory with a boundary that matters for interviews.

- **Application:** what the user sees (for example, a chat app). The user does not choose the model directly and does not see the system instructions.
- **Model:** the LLM that generates the output (for example, GPT-4o mini). The developer chooses the model by name.
- **Your role as a developer:** choose the model, write the system instructions and prompt, control parameters such as temperature, and check the output.
- **Limit:** building a new foundation model is very costly, so most work uses pre-trained models and builds applications around them. The instructor said a team building a chatbot uses a pre-trained model and designs the prompt, retrieval and interface around it.

```mermaid
flowchart LR
    U[User] --> APP[Application: chat app or your product]
    APP --> SYS[System instructions you write]
    SYS --> MOD[Model: pre-trained LLM]
    MOD --> APP
```

---

## 12. Practical tips the class gave

- Set a low-cost model for practice, and keep max tokens in check.
- Pair inputs and outputs when you print results, so the reader can follow.
- Use the same reusable function across many tasks, and change only the prompt.
- Check model output on your own data before you trust it.
- Keep the key and the environment clean (see the 4 Oct notes).

---

## 13. Key takeaways

1. One reusable chat function makes a prompt library easier to test.
2. The system message holds the rules, the user message holds the request, and the assistant message holds the reply.
3. Zero-shot relies on pre-trained knowledge. Few-shot adds labelled examples.
4. Pairing inputs and outputs is how you make results readable.
5. Code and SQL generation speeds up drafts, but you must check the output.
6. Extraction and translation are standard task patterns. Both need checks.
7. Chain of thought asks for step-by-step reasoning. It helps most on multi-step problems.
8. Developers build on pre-trained models. Training a new model is a separate, expensive job.

---

## 14. Self-test

1. What does the reusable function do, and why keep it separate from the prompt?
2. Which role holds the developer's rules?
3. What is the difference between zero-shot and few-shot prompting?
4. Why pair each review with its response when printing?
5. Name two checks you should run on generated code.
6. Why does an extraction prompt ask for both presence and probability?
7. What does chain of thought ask the model to do?
8. Is chain of thought a model or a prompting technique?
9. What is the difference between an application and a model?
10. Why do most developers not train a model from scratch?

**Answer key**

1. It calls the chat endpoint with a prompt and returns the reply. Keeping it separate means you change the prompt without rewriting the call.
2. The system role.
3. Zero-shot gives no examples. Few-shot gives labelled examples in the prompt.
4. So the reader can see which answer belongs to which input.
5. Run the code on test data, and read each step against your knowledge of the data. Also check the output for skipped steps.
6. Presence tells you what the note says. Probability tells you how sure the model is, which matters when the source text is uncertain.
7. Work through the problem in steps before giving the answer.
8. A prompting technique. The model's training decides how it responds.
9. An application is what the user sees. A model is the LLM that generates the output.
10. Training a model is very expensive. Most work uses pre-trained models and designs the prompt and the application around them.

---

## 15. Hands-on practice (newly proposed)

**Exercise 1: Reusable function (15 minutes).** Write `get_completion(prompt, model, temperature)` that returns only the text. Call it with three prompts.
- Pass: changing the prompt does not require editing the function.

**Exercise 2: Zero-shot vs few-shot (25 minutes).** Use six reviews you write yourself, two each of positive, neutral and negative. Run them zero-shot, then few-shot with two examples.
- Pass: you can name the reviews that changed label and say why.

**Exercise 3: Extraction table (20 minutes).** Write a short paragraph of your own with three abbreviations. Ask for a table of symptoms (or facts), with present or absent and an expanded acronym.
- Pass: every abbreviation is expanded in the table.

**Exercise 4: Chain of thought (15 minutes).** Use a three-step word problem. Ask once with "think step by step" and once without.
- Pass: you can point to a step the step-by-step answer shows that the short answer hides.

**Exercise 5: Translation check (15 minutes).** Translate one sentence into two languages you know. Ask a fluent speaker to check.
- Pass: the speaker finds no error, or you record each error and fix the prompt.

**Solutions and checks.** The checks are stated with each exercise. Record token use before and after.

---

## 16. Source gaps and open questions

- The Drive folder for the 10 Oct class is not yet located. Check the Drive connector for "10th Oct" or "Oct 10" and the Learnvista folder naming.
- The Gemini demonstration was postponed. It should be covered in a later class (the course index has the dates).
- The instructor said "system is mandatory" and then "not compulsory". Confirm with the current API docs.
- The instructor's model names are partly garbled in the auto-transcript. Check current model names before a lab.
- The OpenAI SDK form (package-level or client object) differs between old and new versions. Check the version you install.

---

## 17. Coverage checklist

- [x] Recording 25 transcript read in full (684 lines).
- [x] Reusable function, roles, persona and tone.
- [x] Zero-shot and few-shot sentiment classification.
- [x] Structured output with paired review and response.
- [x] Code generation, SQL generation, information extraction, translation, chain of thought.
- [x] Application versus model.
- [x] Corrections labelled (system message optional; SDK form; training vs prompting; CoT as a technique).
- [ ] Drive folder for 10 Oct not yet located.
- [ ] Gemini demonstration postponed.

## 18. References

- Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (2022). arXiv:2201.11903. https://arxiv.org/abs/2201.11903
- OpenAI API documentation, chat completions: https://platform.openai.com/docs/api-reference

These references are from my knowledge of the sources, not re-fetched in this session. Check them before you cite them.
