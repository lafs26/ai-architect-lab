# 3 Oct 2026: OpenAI API Setup and Prompt Engineering Basics

**Lesson date:** 3 Oct 2026 (inferred from the LMS session title and the Drive folder "03rd oct-prompt engineering"; the 26 Sep class said the next session would be "next week" with the OpenAI key). Confirm against the LMS session date.
**LMS recording:** 23, "OpenAI_API_Setup_and_Prompt_Engineering_Guide" (about 3 h 30 min, 762 timestamped lines)
**Drive folder:** "03rd oct-prompt engineering" (found through the Drive connector, not yet opened)
**Status:** Concept notes. Transcript read in full. Account and billing steps are kept because they are needed to run the course code. Corrections are labelled.

---

## 1. Scope

This class did three things:

1. Set up an OpenAI API account, add a small credit balance and create an API key.
2. Explain the difference between using a chat app and calling a model through an API (front end vs back end).
3. Introduce prompt engineering: the message and instruction in a prompt, generic vs specific prompts, role and persona, iterative refinement and feedback, output structuring, zero-shot, one-shot and few-shot prompting, and a first look at chain-of-thought. It ended with the shape of an API call (model, messages, response object).

The instructor said the code would be shown the next day, so this class is the concept layer.

```mermaid
flowchart LR
    A[Create account and add credit] --> B[Create API key]
    B --> C[Front end: chat app]
    C --> D[Back end: developer writes prompt and API call]
    D --> E[Prompt = message + instruction + back-end instructions]
    E --> F[Techniques: persona, iteration, feedback, output format, shots, chain of thought]
    F --> G[API call returns response object]
```

---

## 2. Setting up the OpenAI API account (kept for the labs)

The course uses OpenAI for code, with Gemini for some examples. The steps below are the ones the instructor walked through. Prices and UI labels change, so check the current platform before you pay.

**What you are buying.** A ChatGPT subscription and an API key are different products. The chat app is a front-end product. The API is billed by usage. The instructor was clear that you do not need a ChatGPT paid plan to do the course code. Using the chat app does not draw from API credit. Only API calls do.

**Steps as taught.**

1. Open the OpenAI platform (the API site, not the chat site) and sign in.
2. Go to billing and add a small prepaid credit balance. The instructor used about $10. The payment is taken in dollars and converted, so the rupee amount varies with the exchange rate and bank fees.
3. **Turn off auto-reload.** If it is on, the account tops itself up when the balance falls, and you lose control of spend. The instructor repeated this several times.
4. If you use a card issued in India, check international payments are enabled in your bank app. Some students paid with a debit card and it worked when international payments were on. Some cards failed. The instructor said bank rules vary.
5. After paying, disable international payments again if you do not need them. The instructor's advice.
6. Create a secret API key. Name it, choose the default project, set expiry to "never" for the class, and grant all permissions.
7. **Copy the key immediately** and save it in a private file. The platform does not show the full key again. If you lose it, create a new one.
8. Do not put the key in code you share or commit to Git. Use an environment variable in the lab code.

**Observed issues in class (useful for troubleshooting).**

- The key did not show in the list straight away. It appeared after refresh, after logging out and back in, or after several minutes. Under settings, the organisation's API keys page is where it appears.
- Creating a second key did not charge anything. A key only costs money when it makes calls.
- A $1 card check was mentioned for some cards and expected to be refunded. Verify on your statement.

**Safety notes from the session.**

- Keep the key private. Anyone who has it can spend the balance.
- Use the cheapest model that meets your need during learning. The instructor asked students not to use the newest, most expensive models for practice.
- The instructor said a $10 balance would last about five to six months with light use. This is what the instructor said. Your usage will vary.

---

## 3. Front end and back end

**Concept.** A chat app has a front end (what the user sees) and a back end (the model call and the logic that shapes its reply). The user types a question. The app sends the question with extra instructions to a model. The model returns text. The user does not see the back-end instructions.

**Why it matters.** As a prompt engineer you work at the back end. You decide which instructions travel with the user's message, which model to call, and how to read the reply.

```mermaid
sequenceDiagram
    participant User as User (front end)
    participant App as Your app (back end)
    participant API as Model API
    User->>App: "What is ML?"
    App->>App: Add system or back-end instructions (persona, tone, format)
    App->>API: Model name + messages list
    API-->>App: Response object (data + metadata)
    App->>App: Extract the text
    App-->>User: Final answer
```

**Terms the instructor used and what they mean.**

- **Model name:** the specific model you call, for example a small GPT-family model. The chat app name ("ChatGPT") is not the model.
- **Message:** the content you want answered, for example "What is machine learning?"
- **Instruction:** how you want the answer, for example "as a numbered list".
- **Back-end instruction:** rules set by the developer, for example tone or length. The user does not write them.

---

## 4. What a prompt is

**Concept.** A prompt is the full input to the model: the message plus the instruction, plus any back-end instructions. The instructor said that in developer work, "prompt" means this whole package, not only what a user types.

**Prompt engineering.** The practice of writing and refining that input so the model produces the output you need, consistently. The instructor described it as a science of designing and optimising prompts. In practice it is a set of techniques, tested against outputs.

**Worked example from class.**

- Message: "Explain what is machine learning."
- Instruction: "Give the answer as a bullet list."
- Back-end instruction (not visible to the user): a neutral tone and a length limit.

The output follows the instruction, not only the message.

**Correction or clarification.** The instructor said prompt engineers are "training your model". Writing prompts does not change the model's weights. It changes the input. Fine-tuning changes weights, and the instructor said it was covered later. This matters in interviews.

---

## 5. Generic vs specific prompts

**Concept.** A generic prompt leaves out a detail the model must guess. A specific prompt names the detail.

**Example from class.**
- Generic: "Who is the president of India?" The model has to guess which term or which date you mean.
- Specific: "Who was the tenth president of India?" The question is narrow and the answer is unambiguous.

**Second example from class.** "How expensive can an apple be?" The word "apple" could mean the fruit or the Apple company's product. The model answered for the fruit, in dollars, despite the user being in India, then gave product prices too.

**Rule the instructor gave.** Specify the scope, the time period, the units, the language and the audience. Fewer unclear details means fewer rounds of correction.

**Cost link.** Each round of correction is another API call, which costs tokens. Better first prompts reduce cost.

**Correction or clarification.** The instructor said current large models answer "who is the president" correctly without specifics, because they are trained on recent data. The lesson's point still holds: a clear prompt is more reliable across models and dates. Do not rely on the model to guess.

---

## 6. Role and persona

**Concept.** You tell the model what role to play (for example, "act as a nutritionist" or "act as a teacher") and what persona or tone to use (for example, "explain to a seventh-grade student" or "a polite, assertive counsellor").

**Demonstrations in class.**
- "Explain the structure of the human brain as a teacher" to a seventh-grade student, then to a fifth-grade student. The second answer used simpler words and an analogy.
- "Act as a very rude and grumpy teacher." The tone changed sharply.
- Persona test: the same counselling question asked with a rude persona and with a polite, assertive persona. The rude answer was off-putting.
- A demonstration of announcing a policy in the voice of a named public figure. The instructor separated the role (prime minister) from the persona (a named politician's style).

**The instructor's distinction.**
- **Role:** what the model is acting as (a teacher, a nutritionist, an interviewer).
- **Persona or tone:** how it speaks (patient, rude, formal, child-friendly).
- **Example (shot):** a sample of the answer you want (covered below). Persona is not an example.

**Correction or clarification.** The instructor treated role and persona as separate levers. In practice they are often combined in one system instruction. The distinction is useful for thinking, not a rule.

**Limits the instructor mentioned.** Back-end rules have more control than a user's message. The model still refuses some requests, for example a request to explain how to harm someone, even when told to role-play.

---

## 7. Iterative refinement and feedback

**Iterative refinement.** You start with a broad prompt, read the output, and narrow the prompt. Each round is one iteration. Example from class: "Tell me about machine learning" becomes "In machine learning, explain supervised learning."

**Feedback loop.** The model's output is judged (by a user or by a rule) and the judgement shapes later prompts. Chat apps sometimes show two answers and ask which the user prefers. The instructor said the chat app may then reuse that preference for later answers in the same account.

**Difference (instructor's words, condensed).**
- Iterative: you change the prompt yourself, round by round.
- Feedback: the output or a user's choice is used to change later prompts or behaviour.

**Correction or clarification.** The instructor said a chat model "learns your personality" and "trains" on your prompts. In a chat app, saved preferences or memory can change later replies. The model's weights do not change from your chat. A developer building an app controls which preferences are stored and sent. Treat "the model learns from me" as an app feature, not a training step.

**Goal the instructor set.** As a prompt engineer, reduce the number of iterations. Fewer rounds mean fewer tokens and lower cost.

---

## 8. Output structuring

**Concept.** You tell the model the format of the answer: a numbered list, a table, JSON, or a step-by-step explanation.

**Examples from class.**
- Grammar correction with "if there are multiple correct options, give them as a numbered list".
- The same request with "give them in JSON".
- A maths question with "explain step by step", which produced visible working.

**Why it matters for applications.** A web app or a database needs predictable output. A structured format (for example JSON) can be parsed by code. Free text cannot.

---

## 9. Zero-shot, one-shot and few-shot prompting

**Concept.** A "shot" is an example in the prompt.

| Type | What you provide | Example from class |
|---|---|---|
| Zero-shot | No examples, only the instruction | Ask for the price of an apple with no sample answer |
| One-shot | One example of the answer | One labelled review shows the format |
| Few-shot | Several examples | Three labelled reviews (positive, neutral, negative), then a new review to classify |

**Sentiment example from class.** Three movie reviews were labelled positive, neutral and negative. A new review, "I liked the movie, but there were few flaws", was classified positive. The same review with "too many flaws, and lengthy" was classified negative. The wording of the review changed the label.

**Correction or clarification.** Three corrections to what was said in class.
1. The instructor said zero-shot means "self-learning". It means no examples are given. The model relies on what it learned in pre-training.
2. The instructor said few-shot is "anything between three to four" and "anything above one". There is no fixed number. Two or more examples usually counts as few-shot. The name describes what you provide, not a count.
3. The instructor said a wrong example makes the model follow the wrong pattern. That is true for simple patterns. A strong model can sometimes override a wrong example, as happened in class with the "amazing movie" label. Test your examples.

**Reference.** The term few-shot learning was popularised by Brown et al., "Language Models are Few-Shot Learners" (2020), arXiv:2005.14165.

---

## 10. Chain of thought (introduced)

**Concept.** Chain-of-thought prompting asks the model to show intermediate reasoning steps before the answer. This can improve accuracy on multi-step problems.

**In class.** The instructor used "explain step by step" on a multiplication problem. The model showed multiplications and an addition.

**Correction or clarification.** The instructor said the model was "trained on chain of thought". Chain of thought is mainly a prompting technique. Some models are also trained to reason step by step, but that is a separate matter. The instructor's simplified version was: the model learned step by step, so it can explain step by step. Treat that as a simplification.

**Reference.** Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (2022), arXiv:2201.11903. This reference is from my knowledge of the paper and was not re-fetched in this session.

---

## 11. The API call (shape of the code)

**Concept.** The code sends a request with three things:

1. The **model name** (which model answers).
2. A **messages list** (each message has a role such as system, user or assistant, and content).
3. Settings such as temperature or length (covered in later classes).

The API returns a **response object**. It contains the generated text (data) and extra fields (metadata, such as usage counts). Your code extracts the text and ignores the metadata for display.

```mermaid
flowchart LR
    REQ[Request: model + messages] --> API[API]
    API --> RES[Response object]
    RES --> DATA[Text content: shown to the user]
    RES --> META[Metadata: usage, IDs: logged or ignored]
```

**Tokens and cost.** Tokens are the units billed. Both the input (prompt) and the output (reply) count. Every extra turn in a chat resends the earlier messages, so cost grows with history. The instructor said chat-app use does not draw API credit. API calls do.

The code itself was shown in the next class (3 Oct recording 24 and the hands-on folder, 4 Oct).

---

## 12. Key takeaways

1. A prompt is message plus instruction plus back-end instruction.
2. Prompt engineering shapes the input. It does not change the model's weights.
3. Specific prompts reduce rounds and cost.
4. Role sets the job, persona sets the voice, examples (shots) set the pattern, and output structure sets the format.
5. Zero-shot means no examples. One-shot and few-shot provide examples. Chain of thought asks for steps.
6. The API key and billing are separate from the chat subscription.
7. Turn off auto-reload and protect the key.

---

## 13. Self-test

1. What is the difference between a ChatGPT subscription and an API key?
2. Name the three parts of a prompt that the instructor described.
3. Why is "Who is the president?" a weaker prompt than a specific one?
4. What is the difference between role and persona?
5. What is a zero-shot prompt?
6. What does the response object contain, and which part do you usually show the user?
7. Why should you disable auto-reload?

**Answer key**

1. The subscription is a chat product billed monthly. The API key is for code, billed by usage.
2. Message, instruction, and back-end instruction.
3. It does not say which president, term or date, so the answer depends on guesses.
4. Role is the job the model acts as. Persona is the voice or tone.
5. A prompt with no examples, relying on the model's pre-training.
6. Generated text plus metadata. Show the text.
7. It would top up the balance automatically and spend money without your control.

---

## 14. Hands-on practice (newly proposed)

**Exercise 1: Generic vs specific (20 minutes, no code).**
- Goal: practise narrowing a prompt.
- Steps: write three generic questions on a topic you know. Rewrite each with a specific scope, time period, format and audience. Compare the answers in a chat app (free tier is fine; do not log in if you want to avoid personalisation effects).
- Success: each specific prompt gives an answer that you could check without guessing the scope.

**Exercise 2: Few-shot sentiment (30 minutes, no code).**
- Goal: see how examples change a label.
- Steps: write three labelled reviews (positive, neutral, negative). Add a fourth unlabelled review. Ask for its label. Then swap one example's label and ask again.
- Success: you can explain which example changed the answer.

**Real-world task (optional):** a support-ticket classifier. Write a prompt that labels a customer message as billing, technical or other. Use zero-shot first, then add two examples, and record accuracy on ten tickets you write yourself.
- Hint: count correct labels for each version. Keep the examples short.

**Solutions and checks.** Exercise 1 passes if each specific prompt names the scope and the answer matches that scope. Exercise 2 passes if swapping the label changes the output. The ticket task passes if the few-shot version scores equal or higher than zero-shot on your ten tickets, and you can say why.

---

## 15. Source gaps and open questions

- The LMS date for recording 23 was not confirmed; it is inferred from the Drive folder name and the 26 Sep class.
- The exact OpenAI model names used in class are not reliable from the transcript (the auto-transcript garbled some names). Check the current model list on the platform before you run code.
- The price, the card rules and the free-tier comparisons mentioned in class can change. Check the platform's current pages.
- The instructor said the next class would show the code. That class is recording 24.

---

## 16. Coverage checklist

- [x] Recording 23 transcript read in full (762 lines).
- [x] Setup steps and observed issues recorded.
- [x] Front end vs back end, prompt structure, generic vs specific, role and persona, iteration and feedback, output structure, zero-shot, one-shot, few-shot, chain of thought (intro), API call shape.
- [x] Corrections labelled (training vs prompting; zero-shot meaning; few-shot count; feedback and memory; chain of thought).
- [ ] Drive folder "03rd oct-prompt engineering" not yet opened.
- [ ] LMS date to confirm.

## 17. References

- Brown et al., "Language Models are Few-Shot Learners" (2020). arXiv:2005.14165. https://arxiv.org/abs/2005.14165
- Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (2022). arXiv:2201.11903. https://arxiv.org/abs/2201.11903

These were cited from my knowledge of the papers, not re-fetched in this session. Check them before you cite them.
