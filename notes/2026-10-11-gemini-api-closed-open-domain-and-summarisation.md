# 11 Oct 2026: Gemini API, Closed and Open Domain Prompts, Summarisation, and Data Safety

**Lesson date:** Sunday 11 Oct 2026 (the 10 Oct class said Gemini would follow "tomorrow", and this class opened with "any questions from yesterday").
**LMS recording:** 26, "Gemini_API_Setup_and_Secure_Development_Guide" (about 3 h 11 min, 111,817 characters of transcript)
**Drive folder:** Not yet located. The instructor said a folder with the code was shared in Drive.
**Status:** Full transcript read. Concept notes with the code pattern explained in words. Corrections are labelled. Several students hit free-tier limits and the class switched models live.

---

## 1. Scope

This class repeated the 10 Oct prompt tasks with Google's Gemini API, then added two new task types and a data-safety discussion.

1. Create a Gemini API key in Google AI Studio and store it the same way as the OpenAI key (4 Oct notes).
2. Install the current Google GenAI SDK and list available models.
3. Make a basic call with `client.models.generate_content`, and compare it with the OpenAI chat call.
4. Use a configuration object for temperature and output limits.
5. Repeat zero-shot and few-shot sentiment, and the code-generation example.
6. Closed-domain and open-domain prompts (answering from a supplied document versus answering from general knowledge).
7. Document summarisation.
8. Data safety: why confidential company data should not go into a public chat tool.

The class ended with a poll (71% of students chose to start the chatbot next week), so the chatbot work is in the next class.

```mermaid
flowchart TD
    A[Gemini API key in AI Studio] --> B[Store key the same way as OpenAI]
    B --> C[Create client with google-genai]
    C --> D[client.models.generate_content]
    D --> E[Config: temperature and output limit]
    E --> F[Repeat zero-shot and few-shot tasks]
    F --> G[Closed domain: answer only from supplied text]
    G --> H[Open domain: general knowledge]
    H --> I[Summarise a long document]
    I --> J[Check data safety before sending company data]
```

---

## 2. The Gemini key and SDK

**Key.** The key is created in Google AI Studio using its "Create API key" option, which uses a default project. The instructor kept the key in a private notepad file and pasted it in when prompted. The Gemini key is separate from the OpenAI key, so a Gemini call with an OpenAI key fails with an "API key not valid" error (seen in the final student question of the class). The free tier has limits, covered in section 5.

**SDK.** The package is `google-genai`, installed with pip. The instructor warned that Google's Python SDKs change often. An older package named "Google Generative AI" was replaced by `google-genai`. When a command fails, check the current documentation or ask an assistant for the current equivalent.

**Reading the key.** The instructor said there are different ways to read the key: from a file, or by passing it directly. The class used an environment variable set through `os.environ` and an input box. The instructor's key takeaway was that these steps are the same across LLM providers, and students should be able to write this part without copying. The exact variable name and call are in the class code, which was pasted into the chat. The SDK's documented default environment variable for Gemini is `GEMINI_API_KEY`, but check the current SDK docs before relying on that.

**Correction or clarification.** Hard-coding a key in a notebook is poor practice, even for a short test. Store keys in a file outside version control or an environment variable.

---

## 3. The Gemini call and the mapping to OpenAI

The basic call is `client.models.generate_content(model=..., contents=...)`. The response has a `.text` attribute, which holds the reply. Compare this with OpenAI's chat call, which returns a response object with `choices[0].message.content`.

| Idea | OpenAI (4 Oct and 10 Oct) | Gemini (this class) |
|---|---|---|
| Client | `OpenAI()` | `genai.Client()` |
| Call | `client.chat.completions.create` | `client.models.generate_content` |
| Input | `messages` list with roles | `contents` (text or a list of parts) |
| Reply text | `choices[0].message.content` | `response.text` |
| Settings | `temperature`, `max_tokens`, `stop` | A config object with `temperature` and output limits |

The instructor's point: the concepts are the same. Only the method name and the settings object change. If you use another provider, look up the equivalent call and keep the prompt the same.

```mermaid
sequenceDiagram
    participant C as Your code
    participant G as genai.Client
    participant M as Gemini model
    C->>G: generate_content(model, contents, config)
    G->>M: Request with prompt and settings
    M-->>G: Generated content
    G-->>C: response.text
```

**Correction or clarification.** The configuration object is passed to the call as a `config` argument, and the function that wraps the call (the `get_completion` helper from 10 Oct) takes the prompt, model name and configuration as inputs. The model name affects cost, quality and availability, so it still matters for practice. The instructor's point was that the code pattern is the same across providers.

---

## 4. Configuration: temperature and output limits

The instructor set `temperature` and a maximum output limit in a configuration object, and then passed it to the call. The same ideas from the 4 Oct notes apply:
- Low temperature gives a more focused answer.
- Higher temperature gives more variation.
- An output limit cuts the answer short. The reply may end mid-sentence.

The class did not compare temperature 2 for Gemini, and it was not needed. Check the documented range for the model you use.

---

## 5. Model access, quotas and the free tier

This class was affected by free-tier limits. Several models returned a "high demand" or "resource exhausted" error. The instructor's guidance:

1. An error about demand or resource limits is not a code error. It means the model has reached a usage limit for the free tier.
2. Change the model name to another model in the list and try again.
3. If every model is blocked, wait and try later. Limits reset with time.
4. For practice, the free tier is enough. For production, use a paid tier.

**Correction or clarification.** The instructor said the free Gemini tier is "more frustrating" than the paid OpenAI option. This is a fair observation from class, not a general rule. Check the current Google pricing and quota pages before you plan a lab, because limits change.

**Practical note.** Model names change. The names in the transcript are partly garbled, and some were no longer available for new users. Copy the current model name from the model list in your own account.

---

## 6. Repeating the tasks: zero-shot, few-shot, code, and pairing

The class reran the same review task as on 10 Oct. The instructor kept the same reviews and the same prompt to make the comparison easier. The output was the same kind of answer: a sentiment label for each review, paired with the review.

**Zero-shot.** No example, only the instruction: act as a product review analyst, answer positive, negative or neutral.

**Few-shot.** Two labelled examples are added to the prompt (a positive phone review and a negative laptop review). The output format can be words or symbols.

**Code generation.** The same Titanic machine learning request as on 10 Oct. The Gemini answer was similar in structure to the OpenAI answer, with a few differences: it suppressed warnings, it created a smaller temporary data frame instead of loading the real file, and it included evaluation metrics (accuracy, precision, recall, F1 and a confusion matrix). The instructor's advice was the same: run the code cell by cell and check each step.

**Pairing.** The `zip` pattern pairs each review with its response so that the printed output reads review, then response.

**Key point the instructor made.** Only the function call changes between providers. The prompt, the loop and the pairing stay the same.

---

## 7. Closed-domain and open-domain prompts

These are two different ways to answer a question.

**Closed domain.** The answer must come from a supplied text. The prompt gives the context, for example a consumer survey report, and asks a question about it. The model answers from the report. If you ask about something not in the report, the model should say so.

Example from class: the prompt says "using the following context information, answer the question to the best of your ability", then gives the survey text and asks for the average mortgage payment increase. The model answered from the report and quoted the figure. Asked about a movie not in the report, the model said the context did not cover it.

**Open domain.** No context is supplied. The model answers from what it learned in training. Most earlier tasks in the course were open domain.

**Correction or clarification.** The instructor said the model "reads the context" in the same way as a student in an open-book exam. Closed-domain answers depend on the context you supply, and the prompt tells the model to stay within it. This is a prompting pattern, not a change in the model. The instructor also showed open-domain questions where the model refused. Some refusals were about recent events beyond the model's training date, and some were about private information. A refusal is not always a failure.

**Important limit.** Open-domain answers about the future (for example, which stocks will rise tomorrow) cannot be predicted by a language model. The model should say so. Check any answer you plan to use.

**Practical link to RAG.** In a real system the context is not one paragraph. It is a large knowledge base, and a retrieval step chooses the relevant passages before the prompt is built. The instructor said that is the RAG architecture covered later in the course. The prompt pattern stays the same.

---

## 8. Document summarisation

**Task.** A long document (a health information text about respiratory infections) is passed in a variable, and the prompt asks for a summary. The output was a short summary of the main points.

**Why it matters.** Summarisation is a common daily task. The prompt pattern is simple: give a role, the document and the instruction.

**Practical rule.** Name the variable for the document clearly, for example `document`, `context` or `report`. The name does not change how the model works, but it helps you read your own code later.

---

## 9. Data safety: why confidential data does not go into a public chat tool

The instructor spent time on this, and it matters for any job.

**The argument.**
- Public chat tools store chat history for the user, and their terms set how the data may be used.
- Most companies set rules for what staff may paste into public tools.
- A company's confidential material (contracts, salaries, product plans, customer data) must not be pasted into a public chat tool. Doing so can breach the company's agreements and the law.
- For practice, use dummy or public data. Companies usually give students dummy data for this reason.

**The instructor's point about API calls.** The instructor said that an API call sends the input to the model and returns the output, and that the input is not stored in a way that makes it public. He also said that more security can be added in later classes.

**Correction or clarification.** This is an important correction. The instructor said API inputs are "not stored anywhere". Do not assume this. Each provider has its own data-use and retention rules, and these may differ between free and paid tiers, and between chat apps and the API. Before you send real data to any model, read the current data-use policy for that product and tier, and check with your organisation's security team. For confidential data, use an approved, contracted service and follow your company's rules.

**The instructor's analogy.** Reading a long employment contract, or a cigarette warning label: the important line is in small print. Treat an AI data policy the same way and read it.

---

## 10. Practical tips from class

- Keep the key storage the same across providers (see the 4 Oct notes).
- Practise reading the key by writing the code again without copying. The instructor asked students to do this before next week.
- When an error mentions demand or a resource limit, change the model name first.
- If output stops mid-way in Colab, the environment may be the problem. Try a local Jupyter notebook.
- Check the API key provider. A key from one provider sent to another gives an "invalid key" error.
- Use dummy data for practice, and keep real data out of public tools.

---

## 11. Key takeaways

1. Gemini and OpenAI differ in method names and settings objects, not in the prompt concepts.
2. The same task pattern (zero-shot, few-shot, pairing) works with either provider.
3. Closed-domain prompts answer from supplied text. Open-domain prompts answer from training.
4. A model can refuse questions beyond its training data or about private matters.
5. Summarisation is a single prompt over a document. Real systems add retrieval (RAG) first.
6. Data safety depends on the provider, tier and contract. Read the policy before you send real data.
7. Free tiers have usage limits. Switch models or wait.

---

## 12. Self-test

1. What does `genai.Client()` read by default?
2. What is the reply text attribute in the Gemini response?
3. How does closed-domain differ from open-domain prompting?
4. Why does the instructor say model names matter less than the call pattern?
5. What should you do when a model returns a resource-limit error?
6. Why should confidential data not go into a public chat tool?
7. What is the instructor's claim about API data storage, and what is the correction?
8. What does a `zip` pairing do in the output?

**Answer key**

1. It reads `GEMINI_API_KEY` from the environment when no key is passed.
2. `response.text`.
3. Closed domain answers only from supplied context. Open domain answers from the model's training.
4. The call pattern is portable across providers. The model name changes cost, quality and availability, so it still matters for practice.
5. Change the model name, or wait and try later. It is a usage limit, not a code error.
6. Public tools may store and reuse data under their terms, and company rules and contracts usually forbid it.
7. The instructor said inputs are not stored. Correction: this depends on the provider, tier and terms. Read the current policy.
8. It pairs each input with its output, so the reader can see which answer belongs to which input.

---

## 13. Hands-on practice (newly proposed)

**Exercise 1: Read the key, then write the call from memory (20 minutes).** Open a new notebook and write the Gemini key reading code without copying from the old one. Run a one-line prompt.
- Pass: the call returns text, and the key never appears in the notebook.

**Exercise 2: Same prompt, two providers (30 minutes).** Use one zero-shot review prompt with OpenAI and with Gemini. Compare the labels.
- Pass: the labels match for at least four of six reviews, and you can name any differences.

**Exercise 3: Closed domain (20 minutes).** Paste a short article you write (one paragraph of invented facts). Ask three questions inside the article and one outside it.
- Pass: the first three answers use only the article, and the outside question is refused or flagged.

**Exercise 4: Summarise a document (15 minutes).** Summarise a public document of about two pages. Ask for three bullet points and one sentence.
- Pass: each bullet is traceable to a passage in the document.

**Exercise 5: Data policy check (15 minutes).** Find the current data-use policy for the free tier and the paid tier of one provider. Write three sentences on what it says about training and retention.
- Pass: your three sentences cite the page you read and the date you read it.

**Solutions and checks.** Each exercise states its pass condition. Record which model names worked on the day.

---

## 14. Source gaps and open questions

- The Drive folder for the 11 Oct class was not located in this session. Search the Drive connector for "11th Oct" or "Gemini" in folder names.
- The model names in the transcript are partly garbled and may no longer exist. Check the current list in your account.
- The data-storage point in section 9 needs the current provider policy. Do not rely on the class statement.
- The class ended with the chatbot work postponed to the next week. Recording 27 covers it.

---

## 15. Coverage checklist

- [x] Recording 26 transcript read in full.
- [x] Gemini key creation and reading, with the correction on the variable name.
- [x] `generate_content`, the mapping to OpenAI, and configuration.
- [x] Free-tier limits and model switching.
- [x] Zero-shot, few-shot, code generation and pairing repeated on Gemini.
- [x] Closed-domain and open-domain prompts, with limits.
- [x] Document summarisation.
- [x] Data safety, with the correction on API storage.
- [x] Poll outcome and next topic.
- [ ] Drive folder for 11 Oct not yet located.

## 16. References

- Google GenAI Python SDK documentation: https://ai.google.dev/gemini-api/docs
- Google AI Studio: https://aistudio.google.com/
- OpenAI API documentation (for the mapping table): https://platform.openai.com/docs/api-reference

These references are from my knowledge of the sites. Check the current pages before you cite a specific method or policy.
