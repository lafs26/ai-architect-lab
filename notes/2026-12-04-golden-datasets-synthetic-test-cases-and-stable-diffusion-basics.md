# 4 Dec 2026: Golden Datasets for Automated RAG Evaluation, Stable Diffusion Basics, and Hugging Face Models

**Lesson date:** 4 Dec 2026 (from the LMS index; confirm against the LMS header)
**LMS recording:** 39 (transcript read to the end; 138,481 characters)
**Follows:** notes/2026-11-28-generator-metrics-deepeval-and-rag-evaluation-code.md (recording 38)
**Covers:** student project demos (text summariser and email composer), the golden dataset as a way to generate test cases automatically with DeepEval's synthesizer, running the whole RAG and metric set over those cases, a concept walk through diffusion models (Stable Diffusion and Flux), and how models are found and loaded from Hugging Face.

> **Legend.** ⚠️ **GAP** marks an important topic this lesson did not cover or left open. **Correction or clarification** marks a statement in the lesson that is wrong or too loose.
> **Transcript note:** the auto-generated transcript mis-hears some product names. "Diffy.ai" is most likely Dify, an open-source LLM app builder. Check before you cite it.

---

## 1. Student demos

Students showed projects built on the course code. One showed a text summariser and an email tool backed by a database. Another showed an email generator with a downloadable EML file and a text summariser with a length setting, deployed with Streamlit.

The lesson's advice to students was to understand the code they use and to be able to debug it.

⚠️ **GAP: guardrails in student projects.** The lesson did not cover how to check model outputs in a demo app, such as a guardrail on the answer. Treat the demo as a starting point.

---

## 2. Why we need a golden dataset

Recording 38 used a test case written by hand for each question, with a human-written expected answer (the ground truth). That does not scale. A system that handles production traffic needs many test cases, and writing 10 or 20 by hand is not enough to show that it works.

The **golden dataset** is a set of test cases that is generated automatically from the source documents. Each golden holds:
- an input question,
- an expected output (the reference answer), and
- the context the answer came from.

The name is DeepEval's term. The lesson called each generated test case a golden.

```mermaid
flowchart LR
    DOC[Source documents, as contexts] --> SYN[DeepEval synthesizer: generate goldens from contexts]
    SYN --> G[Golden: input, expected output, context]
    G --> RAG[RAG pipeline: retrieve and generate]
    RAG --> TC[Test case: input, actual output, expected output, retrieval context]
    TC --> M[Metrics: precision, recall, relevancy, faithfulness, answer relevancy]
    M --> D{Pass rate meets the agreed bar?}
    D -->|yes| DEP[Deploy]
    D -->|no| FIX[Fix retrieval or generation, re-run]
```

**Correction or clarification (what the golden is for).** A golden is test data for evaluation. It is not training data and it is not a train-test split. The lesson made this point directly, and it matters in an interview because the term "test data" usually means something different in machine learning.

**Correction or clarification (the pass bar).** The lesson used "98 out of 100 tests must pass" as an example of a deployment bar. The number is set by the team and the client, not a standard. Another project may use a different bar, or a different metric.

---

## 3. Generating goldens with the synthesizer

The synthesizer is a DeepEval component that uses a language model (GPT-4o mini in the lesson) to write questions and answers from context. The lesson's call was `generate_goldens_from_contexts` with two settings:
- `max_goldens_per_context`: how many questions to create from each context. The lesson used 1.
- `include_expected_output`: asks for a reference answer with each question.

The number of goldens equals the number of contexts times the setting. The lesson's example: 10 contexts with 2 goldens each gives 20 goldens.

The lesson also set a timeout, because generation can run for a long time on a small free runtime.

**Correction or clarification (runtime limits).** The lesson said generation on Colab's free tier handles about three to ten goldens, and that more would crash the session. That depends on the runtime's memory and on the model's rate limits. Do not treat the number as a fixed limit. Keep batches small and save the results after each batch.

**Correction or clarification (cost).** Each golden costs at least one model call, and the RAG run and every metric add more calls. The lesson mentioned cost only briefly. Estimate the number of calls before you run a large batch.

⚠️ **GAP: golden quality review.** A model writes the questions and the expected answers, so the goldens can be wrong. The lesson did not show a review step. Sample 10 goldens, check each answer against its context by hand, and keep a log of the errors you find.

---

## 4. Running the whole evaluation in one pass

The lesson moved from one-by-one test cases to a loop:
1. For each golden, send its input to the RAG pipeline and record the answer and the retrieved context.
2. Build an `LLMTestCase` with the golden's input, the RAG answer as actual output, the golden's expected output, and the retrieved context.
3. Collect the test cases in a list.
4. Run `evaluate` on the list with the chosen metrics, each with a threshold and a judge model.

The lesson also showed how to print the results. Each test case has a pass or fail result per metric.

**Correction or clarification (what was automated).** The lesson said the golden dataset automates the typing of questions, and then the metric runs stay the same. The metrics are the same ones from recording 38. The new part is the loop and the generated inputs. The metrics do not change.

⚠️ **GAP: evaluation cost in a loop.** Six metrics on 100 test cases can mean several hundred judge calls. The lesson mentioned the time but not the cost. Count the calls before a large run.

⚠️ **GAP: production monitoring.** The lesson said evaluation happens before deployment, and that after release the team re-evaluates now and then (for example, once a quarter). Live monitoring of real queries is a separate practice, and the lesson did not cover it.

---

## 5. Stable Diffusion: how image generation works

Stable Diffusion and Flux are image generation models. Both take a text prompt and produce an image. The lesson said Flux is generally regarded as stronger and more expensive, and that Stable Diffusion is slightly easier to run.

The process the lesson described:
1. The prompt is encoded as numbers by a text encoder.
2. The model starts from a random noisy representation.
3. A denoising network removes the noise in steps, guided by the prompt.
4. The final image is decoded from that representation.

```mermaid
sequenceDiagram
    participant U as User prompt
    participant E as Text encoder
    participant N as Noise (random start)
    participant D as Denoising steps
    participant V as Image decoder
    U->>E: prompt text
    E-->>D: prompt as numbers
    N->>D: noisy starting representation
    loop each step
        D->>D: remove a little noise, guided by the prompt
    end
    D->>V: cleaned representation
    V-->>U: final image
```

The lesson called this "latent diffusion": the denoising runs on a compressed representation of the image, not on the pixels. That is why it is faster than working on full-size images.

**Correction or clarification (compressed representation).** The lesson described latent diffusion as "a compressed representation of images". That is right in outline. An autoencoder (usually a variational autoencoder, VAE) compresses the image into a latent space, the diffusion runs there, and the decoder turns the result back into pixels.

**Correction or clarification (the denoiser).** The lesson did not name the network that does the denoising. In Stable Diffusion this is usually a U-Net. Name it in an interview.

**Correction or clarification (text output of GPT).** The lesson said the output of a GPT model "is always text", then said that GPT models can generate images. Both can be true for different models. Text-only language models output text. Some multimodal models also output images, using a different mechanism. Do not generalise from one model to all.

**Correction or clarification (speed and quality).** The lesson said Flux is "the ultimate one" and that Stable Diffusion has "issues". That is a judgement from one session. Compare models on your own prompts, with your own quality checks, before you choose.

⚠️ **GAP: licence and gated models.** The lesson mentioned that some models need an access request, and that some are paid. It did not cover the model's licence terms or the rules for commercial use. Read the model card before you use a model in a product.

⚠️ **GAP: safety.** Image generation can produce harmful or copyrighted content. The lesson did not cover safety filters or policy.

---

## 6. Hugging Face: finding and loading models

Hugging Face is a hub for models, datasets and demos. A model page lists its tasks (text generation, text to image, embeddings and so on), its licence, whether access is gated, and its files.

The lesson's steps:
1. Find the model by task on the Models page.
2. Check the licence, whether access is gated, and the model size (which decides memory needs).
3. Load it with a library. The lesson used the `diffusers` pipeline to load the model and run a prompt.
4. Support libraries used: `accelerate` (speeds up loading and moves the model to the right device) and `hf_transfer` (faster downloads).

Where the model runs depends on how it is loaded:
- **Locally or in Colab:** the model runs on your machine or the notebook's GPU or CPU. You pay for compute (for Colab, through the runtime).
- **Through a Hugging Face inference API:** the model runs on Hugging Face's servers. You send the input and receive the output. A free token is available for limited use.

**Correction or clarification (where the cost sits).** The lesson said that using a free embedding model from Hugging Face costs zero. Free tiers have rate and usage limits, and the lesson's advice that the cost is zero holds only inside those limits.

**Correction or clarification (switching embedding models).** The lesson said that an open-source embedding model needs no OpenAI model to read it, and that the API is now Hugging Face. The important rule is different. Documents and queries must be embedded by the same model. Switching the embedding model means you re-embed every document, rebuild the index, and re-run evaluation. You cannot mix two embedding models in one index.

⚠️ **GAP: GPU and memory.** The lesson showed a large model that did not fit in the free Colab memory, and a CUDA check (`torch.cuda.is_available()`) that returned false on some runtimes. The fix was to restart the runtime with a GPU selected. Record the GPU type and the memory size next to each result.

⚠️ **GAP: keeping tokens out of notebooks.** Hugging Face tokens and API keys should never be pasted into a notebook or committed to a repo, since a shared or committed notebook leaks them. Use Colab's secrets manager or an environment variable. Before you commit, check that no key strings are in the files.

---

## 7. Concept summary

1. A golden dataset gives you test inputs and reference answers without manual writing.
2. Build test cases by running the RAG on the goldens, then run the metric set in one `evaluate` call.
3. Set the pass bar with the client before you start, and check the goldens by hand.
4. Diffusion models make images by removing noise step by step, guided by a text encoding.
5. Stable Diffusion and Flux both use latent diffusion. Name the denoising network and the decoder in an interview.
6. Hugging Face hosts models. Check the licence and the memory before you load one.
7. Embedding models must match between indexing and querying.

---

## 8. Self-test

1. What is a golden, and what three fields does it hold?
2. Why is a golden not training data?
3. In DeepEval's synthesizer, what does `max_goldens_per_context` control?
4. What does the test case hold, and how does it differ from a golden?
5. What is the role of the denoising steps in a diffusion model?
6. What does "latent" mean in latent diffusion?
7. What must match between indexing and querying in a RAG system?
8. What should you check on a Hugging Face model page before using it?
9. Why should the Hugging Face token stay out of the notebook?
10. What is the difference between running a model locally and calling its inference API?

**Answer key**

1. A test case generated from a context, holding an input question, an expected output, and the context it came from.
2. It is used only for evaluation. It is not used to train the model.
3. The number of goldens generated from each context.
4. The test case holds the input, the RAG's actual output, the expected output and the retrieval context. The golden holds the question, the expected answer and the source context. The test case is built by running the RAG on a golden.
5. They remove a little noise at each step, guided by the prompt, until the image forms.
6. The diffusion runs on a compressed representation of the image, not on the pixels.
7. The embedding model used for documents and queries.
8. The licence, whether access is gated, the model size and its memory needs, and the tasks it supports.
9. A token in a notebook can be shared or committed by accident. Use a secrets manager or an environment variable.
10. Local runs use your machine or Colab's hardware. The inference API runs the model on the provider's servers, and you send requests and receive outputs.

---

## 9. Hands-on exercises

**Exercise 1: Golden generation (30 minutes).** Generate 3 goldens from your own PDF's contexts with `max_goldens_per_context=1`. Save them to a CSV.
- Pass: each golden has an input, an expected output and a context.

**Exercise 2: Golden review (30 minutes).** Check each of the 3 goldens against its context by hand. Mark any error.
- Pass: you can name the error type for each mark (wrong fact, question not answered by the context, or vague wording).

**Exercise 3: Batch evaluation (40 minutes).** Run the RAG on the goldens, build test cases and run two metrics with a threshold.
- Pass: each test case shows a pass or fail result per metric, with a reason.

**Exercise 4: Diffusion trace (30 minutes).** Load a small text-to-image model. Generate one image at 10 steps and one at 30 steps from the same prompt and seed.
- Pass: you can describe the visible difference between the two images.

**Exercise 5: Model card reading (20 minutes).** Pick one Hugging Face model. Write down its licence, gate status, size and tasks.
- Pass: you can say whether the model fits your memory and your use.

---

## 10. Source gaps and open questions

- The lesson date is from the LMS index. Confirm it.
- The lesson said the code would be walked through again the next day, and the Stable Diffusion code was run in class. Check the code in Drive.
- The lesson said transformers code and Hugging Face token use would come next week. Those are in the next recordings.
- The lesson mentioned a no-code RAG tool (transcribed as "Diffy.ai", probably Dify; verify the name), MCP and guardrails as later topics.
- The lesson said fine-tuning comes after transformers coding and before agentic AI. It did not give details.

---

## 11. Coverage checklist

- [x] Recording 39 transcript read to the end.
- [x] Student demos, with the guardrail gap.
- [x] Golden dataset, synthesizer settings, batch evaluation loop, pass bar.
- [x] Stable Diffusion concept, latent diffusion, with the denoiser and VAE corrections.
- [x] Hugging Face models, tasks, licences, local versus API, embedding-model rule.
- [x] Gaps: golden review, evaluation cost, production monitoring, licence and safety, GPU and memory, token handling.
- [ ] Lesson date to confirm in the LMS.
- [ ] Drive code (Stable Diffusion and golden dataset) to check.
