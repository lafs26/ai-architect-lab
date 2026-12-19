# 5 Dec 2026: Stable Diffusion Code Review, Language Modelling Objectives, and the Path from RNN to Transformer

**Lesson date:** 5 Dec 2026 (from the LMS index; confirm against the LMS header)
**LMS recording:** 40 (In-depth Technical Review of Stable Diffusion and Transformers; transcript read to the end, 135,016 characters)
**Follows:** notes/2026-12-04-golden-datasets-synthetic-test-cases-and-stable-diffusion-basics.md (recording 39)
**Covers:** how the Stable Diffusion code is structured (diffusers, transformers, accelerate, hf_transfer, pipeline loading), Hugging Face access tokens and model cards, autoregressive versus autoencoding language modelling, the history from RNN and LSTM to attention and then the transformer, the encoder and decoder blocks, positional encoding, multi-head attention, cross-attention, transfer learning and fine-tuning.

> **Legend.** ⚠️ **GAP** marks an important topic this lesson did not cover or left open. **Correction or clarification** marks a statement in the lesson that is wrong, loose, or needs a qualifier.
> **Transcript note:** the auto-generated transcript mis-hears some names. Check spellings against the paper titles.

---

## 1. The Stable Diffusion code, read line by line

The lesson re-read the code from recording 39. It had three parts.

**Installs.** The notebook installs `diffusers` and `transformers` (Hugging Face libraries), `accelerate`, and `hf_transfer`.
- `diffusers` supplies the diffusion pipeline: the noise schedule, the denoising loop, and image generation.
- `transformers` supplies the text encoder that turns the prompt into numbers.
- `accelerate` helps with memory and device placement.
- `hf_transfer` speeds up downloads from the Hugging Face Hub.

**Load the pipeline.** The key line is `DiffusionPipeline.from_pretrained(model_id, use_safetensors=True)`. It finds the model on the Hub, downloads it, loads its components into memory, and returns a ready pipeline. `use_safetensors=True` asks the loader to read weights stored in the safetensors format.

**Run it.** The pipeline is moved to the GPU with `.to("cuda")`, then called with a text prompt. The lesson's reply to a question about `.to("cuda")`: it tells the model to run on the GPU instead of the CPU.

```mermaid
flowchart TD
    A[pip install diffusers transformers accelerate hf_transfer] --> B[DiffusionPipeline.from_pretrained model_id use_safetensors=True]
    B --> C[Hub: download model files]
    C --> D[Load components: text encoder, scheduler, denoiser, decoder]
    D --> E[pipeline.to cuda]
    E --> F[pipeline prompt: encode text, denoise, decode image]
    F --> G[Image returned]
```

**Correction or clarification (what accelerate does).** In recording 39 the lesson described `accelerate` as just for faster downloads. In this lesson it was described as memory optimisation and CPU or GPU offloading. The second description is the accurate one. `hf_transfer` is the library that speeds up downloads. Keep the two apart in an interview.

**Correction or clarification (diffusers and transformers are libraries, not models).** The lesson said so, and it is right. Each model is downloaded separately from the Hub. The libraries define how to load and run it.

⚠️ **GAP: the denoiser architecture.** The lesson did not say which network does the denoising in the model it loaded. In Stable Diffusion this is usually a U-Net, and in newer models it can be a transformer. Check the model card.

⚠️ **GAP: the scheduler.** The lesson mentioned noise scheduling but did not explain the scheduler, which sets how much noise is removed at each step. Changing the scheduler changes the output and the speed.

---

## 2. Hugging Face: model pages, access tokens, and inference

The lesson showed how to pick a model on the Hub:
1. Start at the Models page and filter by task (for example, text to image).
2. Check the licence, the reviews, and whether access is gated.
3. Read the model card. The card shows the base model, the architecture, the file sizes, and the version history.
4. Check the backend code if the model is open source.

A model can be fine-tuned from a base model. The lesson compared a community model with the base model it was built from, to show how a user can add functionality on top.

Two ways to use a model:
- **Download and run locally** (or in Colab). The model's weights are on your machine, and the cost is your compute.
- **Call it through an inference API.** The model runs on Hugging Face's servers, and you send requests and receive outputs. An access token is needed. The lesson said the free token covers small tasks, and a paid tier exists.

```mermaid
sequenceDiagram
    participant You
    participant Hub as Hugging Face Hub
    participant Local as Local or Colab runtime
    participant API as Inference API
    You->>Hub: find model by task, check licence and card
    alt Run locally
        Hub->>Local: download weights
        You->>Local: prompt
        Local-->>You: output (your compute)
    else Call the API
        You->>API: prompt with access token
        API-->>You: output (provider's compute)
    end
```

**Correction or clarification (the access token).** The lesson said the Hugging Face token is free. The free tier has rate and usage limits, so "free" holds only for small tasks. This is the same point as in recording 39.

⚠️ **GAP: token handling.** The lesson did not show where to keep the access token. Use an environment variable or a secrets manager, and never paste it into a notebook you may share or commit.

⚠️ **GAP: licence checks.** The lesson said to check whether a model is gated or paid. It did not explain commercial-use licences (for example, a model that is free for research but not for production). Read the licence before use.

---

## 3. Language modelling objectives: autoregressive versus autoencoding

A **model** captures a relationship between inputs and outputs, so that it can predict an outcome for a new input. A **language model** captures the sequential relationship between words and sentences. An **LLM** is a language model trained on a very large corpus.

The lesson named three architecture families for language models: RNN, LSTM, and transformer. RNN and LSTM still have uses where data is small.

Two training objectives:

| | Autoregressive | Autoencoding |
|---|---|---|
| Task | predict the next token from the previous tokens | reconstruct masked or corrupted tokens from both sides |
| Direction | unidirectional (left to right) | bidirectional |
| Masking | future tokens hidden | some tokens replaced by a mask token |
| Typical models | GPT family, most LLMs | BERT, RoBERTa, ALBERT |
| Typical uses | text generation, chat, code generation | classification, fill-in-the-blank, extraction |

```mermaid
sequenceDiagram
    participant AR as Autoregressive (GPT)
    participant AE as Autoencoding (BERT)
    Note over AR: "I am learning ..."
    AR->>AR: see "I" -> predict "am"
    AR->>AR: see "I am" -> predict "learning"
    AR->>AR: future tokens hidden at each step
    Note over AE: "I am [MASK] modeling"
    AE->>AE: read left context and right context
    AE->>AE: predict [MASK] = "learning"
```

The lesson used two analogies: an autoregressive model is a storyteller who makes things up word by word and cannot look ahead, and an autoencoding model is a detective who looks at the clues on both sides of a gap.

**Correction or clarification (autocomplete and email correction).** The lesson said that keyboard autocomplete, spelling correction, and email drafting are all autoregressive. Autocomplete and drafting are autoregressive. Spelling correction and the filling of gaps are closer to the masked (autoencoding) style, so the split is not clean. Treat the lesson's claim as an approximation.

**Correction or clarification (the mask in autoregressive models).** The lesson described the mask on the full sentence as a way to hide future tokens. In a decoder-only model, the mask is a causal (triangular) attention mask applied during training and generation. It is not a special token inserted into the input.

**Correction or clarification ("hardly use BERT").** The lesson said BERT-type models are hardly used now. They are still common for classification, search embeddings, and extraction, where a small encoder is cheaper than a large generator. The lesson's point that generative LLMs dominate is correct for chat and generation.

⚠️ **GAP: the BERT training objective.** The lesson described masked prediction but did not name the second BERT objective (next sentence prediction) or the masking percentage (15 percent in the original BERT). Name them if asked.

---

## 4. History: from RNN to attention to the transformer

The lesson followed one thread: each step fixed a limit of the step before it.

```mermaid
flowchart LR
    A[ANN and n-gram models] --> B[RNN: sequential, fading memory]
    B --> C[LSTM: gates, longer memory, still sequential]
    C --> D[Seq2seq encoder-decoder 2014: one fixed context vector]
    D --> E[Bahdanau attention 2014/2015: decoder looks at all encoder states]
    E --> F[Self-attention: each token attends to all tokens]
    F --> G[Transformer 2017: attention only, parallel, positional encoding]
    G --> H[Pre-training then fine-tuning 2018]
```

**Problems the lesson identified:**
- **RNN and LSTM:** one token at a time. Long inputs lose information (the "fading memory" problem). The lesson's analogy: a message passed through a chain of people (the game of Chinese whispers) changes as it goes.
- **Plain encoder-decoder (seq2seq):** the encoder compresses the whole input into one fixed-length context vector. Long inputs lose information. Stacking more RNN layers helped a little but did not remove the sequential bottleneck.
- **Bahdanau attention:** the decoder receives all encoder hidden states and computes a weight for each, so it can focus on the relevant input words at each step. This removed the single-vector bottleneck, but the encoder RNNs still ran one step at a time.
- **Transformer:** removes recurrence entirely. Every token is processed in parallel, and attention relates every token to every other token.

**Correction or clarification (paper date).** The lesson said the Bahdanau paper was from 2015. The paper "Neural Machine Translation by Jointly Learning to Align and Translate" first appeared on arXiv in 2014 and was published at ICLR 2015. Cite it as 2014/2015.

**Correction or clarification (the sequence-to-sequence paper).** The lesson's paper title was "Sequence to Sequence Learning with Neural Networks". That paper is from 2014 (Sutskever, Vinyals, Le). It is separate from the Bahdanau paper.

**Correction or clarification (what "attention" computes).** The lesson said the attention mechanism "decides how relevant each hidden state is to the decoder's current state". That is right in outline. The calculation is a dot product between a query and each key, scaled, passed through a softmax to give weights, and then used to form a weighted sum of the values. The lesson deferred the calculation, so see §5 below.

**Correction or clarification (the 0/1 dot product example).** The lesson used vectors of 0s and 1s to show that a dot product is high when two vectors point the same way. Real embeddings are dense, real-valued vectors. The example shows the idea only.

⚠️ **GAP: why the transformer scales.** The lesson said parallel processing lets transformers scale, but did not show the cost. Self-attention is quadratic in the sequence length, so long contexts are expensive. Know this for interview questions about context windows.

---

## 5. Transformer architecture: encoder, decoder, and the attention blocks

The original transformer (2017) has an encoder stack and a decoder stack. Each stack repeats a block several times.

**Encoder block.**
1. Input tokens are converted to embedding vectors.
2. Positional encoding is added, so the model knows word order.
3. Multi-head self-attention: the sequence attends to itself.
4. Feedforward network with activation functions (the lesson mentioned ReLU, GELU and softmax as examples).

**Decoder block.**
1. Input tokens are embedded, and positional encoding is added.
2. Masked multi-head self-attention: each position attends only to earlier positions. The mask stops the model from seeing future tokens, because generation is autoregressive.
3. Cross-attention: the decoder's queries attend to the encoder's output (keys and values).
4. Feedforward network.

```mermaid
flowchart TD
    subgraph Encoder
        E1[Input tokens] --> E2[Embedding]
        E2 --> E3[Add positional encoding]
        E3 --> E4[Multi-head self-attention]
        E4 --> E5[Feedforward with activation]
    end
    subgraph Decoder
        D1[Previous output tokens] --> D2[Embedding and positional encoding]
        D2 --> D3[Masked multi-head self-attention]
        D3 --> D4[Cross-attention: Q from decoder, K and V from encoder]
        D4 --> D5[Feedforward with activation]
        D5 --> D6[Next token probabilities]
    end
    E5 -->|encoder output| D4
```

**Positional encoding.** Self-attention looks at all tokens at once, so it has no built-in notion of order. Positional encoding adds a position signal to each embedding. The lesson's example: "dog bites man" and "man bites dog" use the same words, but order changes the meaning. Interview answer: positional encoding restores order information that recurrence used to supply implicitly.

**Multi-head attention.** Several attention heads run in parallel, each with its own learned projections. The lesson said each head can learn a different pattern (for example, one head for grammar relations and another for another relation). The original transformer used eight heads.

**Correction or clarification (the number of attention blocks).** The lesson said there were eight self-attentions in the encoder. The eight is the number of heads in each attention layer. The number of stacked layers (for example, six encoder layers and six decoder layers in the original) is a separate number. Keep these apart.

**Correction or clarification (the cross-attention inputs).** The lesson said the decoder sends a query and the encoder provides keys. In cross-attention, the keys and the values both come from the encoder's output. The query comes from the decoder. Make sure you can state all three sources.

**Correction or clarification (the feedforward layer).** The lesson said the feedforward network applies "different activation functions" as a choice. In the standard transformer, the feedforward layer is two linear transformations with a non-linearity in between, applied to each position on its own. Name the layer this way in an interview.

**Correction or clarification (which models use which blocks).** The lesson said GPT models are decoder-only, BERT is encoder-only, and T5, BART and MarianMT use both. That is accurate for the models named.

⚠️ **GAP: residual connections and layer normalisation.** The lesson did not mention these two parts of every transformer block. Each sub-layer is wrapped in a residual connection and followed by layer normalisation (in the original paper, after the sub-layer; many modern models put it before). Learn them before the transformer coding session.

⚠️ **GAP: the scaled dot-product formula.** The lesson deferred the QKV calculation to a later session. The standard form is `Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V`. The square-root scaling keeps the softmax from saturating when the vectors are long. Recording 41 or later should cover it.

---

## 6. Autoregressive generation step by step

The lesson described the decoder as producing one token at a time. A step is:
1. Take the tokens generated so far.
2. Run the decoder with the masked self-attention, then cross-attention to the encoder output (for an encoder-decoder model), then the feedforward layers.
3. Produce a probability for every token in the vocabulary.
4. Pick one token (greedy choice, or sampling).
5. Append it to the sequence and repeat until an end token.

```mermaid
sequenceDiagram
    participant Prompt
    participant Decoder
    participant Output
    Prompt->>Decoder: "Once upon a time"
    Decoder->>Output: probability over vocabulary, pick "there"
    Output->>Decoder: "Once upon a time there"
    Decoder->>Output: pick "was"
    Output->>Decoder: continue until end token
```

**Correction or clarification (choice of token).** The lesson said the model picks the token with the highest probability (the example: 70 percent). This is greedy decoding. Production systems often sample, with settings such as temperature and top-p, so the same prompt can produce different outputs. The lesson did not cover sampling, so it is a gap.

⚠️ **GAP: sampling settings.** Temperature, top-k, top-p, and max tokens are not covered in this lesson. They are the settings most often asked about in interviews on generation.

---

## 7. Transfer learning and fine-tuning

- **Transfer learning:** reuse knowledge learned on one task to improve a related task. The lesson's analogy: learning to ride a bicycle helps with riding a motorbike, but learning to ride a bicycle does not help with flying a plane.
- **Pre-training:** the model learns from a large corpus with a general objective (for example, next-token prediction).
- **Fine-tuning:** adjust the pre-trained model on a smaller, task-specific dataset. The lesson's gloss: tuning hyperparameters is part of building the model, and fine-tuning is what you do after that if the model still falls short.

The lesson placed 2017 (the transformer) and 2018 (the ULMFiT paper, which used language-model pre-training then fine-tuning for text classification) as the two base steps for modern LLMs.

**Correction or clarification (fine-tuning versus hyperparameter tuning).** The lesson used "fine-tuning" loosely, close to "tuning after building". In current usage, fine-tuning means updating the model's weights on new data. Hyperparameter tuning changes settings such as learning rate or depth, without changing weights on new data. Use the stricter meaning in interviews.

⚠️ **GAP: parameter-efficient fine-tuning.** The lesson did not cover LoRA, QLoRA, or other methods that update a small number of weights. These matter on small GPUs.

⚠️ **GAP: cost per token.** The lesson showed a pricing page with input and output prices per million tokens. It described the figure as "per token", which is wrong by a factor of a million. Read the unit on the page.

---

## 8. Concept summary

1. Stable Diffusion code: install, load the pipeline from the Hub, move to GPU, prompt.
2. `accelerate` handles memory and placement. `hf_transfer` speeds downloads.
3. Autoregressive models predict the next token from the left. Autoencoding models predict masked tokens from both sides.
4. RNN and LSTM read one token at a time and lose long-range information. Attention lets a model look at all positions. The transformer removes recurrence.
5. Positional encoding gives the model order, because attention alone has none.
6. The encoder builds a representation of the input. The decoder generates output with masked self-attention, then cross-attention to the encoder.
7. Cross-attention: query from the decoder, keys and values from the encoder.
8. Pre-training gives a general model. Fine-tuning adapts it to a task.

---

## 9. Self-test

1. What does `use_safetensors=True` ask the loader to do?
2. What does `accelerate` do, and what does `hf_transfer` do?
3. What is the difference between an autoregressive and an autoencoding model?
4. Name one model from each family.
5. Why did attention replace the single context vector in seq2seq models?
6. Why does a transformer need positional encoding?
7. Why is the decoder's self-attention masked?
8. In cross-attention, where do the query, key and value come from?
9. What does the number eight mean in the original transformer's attention?
10. What is the difference between transfer learning and fine-tuning?

**Answer key**

1. It asks the loader to read weights stored in the safetensors format.
2. `accelerate` helps with memory and device placement. `hf_transfer` speeds up downloads from the Hub.
3. Autoregressive models predict the next token from the previous tokens only. Autoencoding models reconstruct masked tokens using context from both sides.
4. Autoregressive: GPT (decoder-only). Autoencoding: BERT (encoder-only).
5. A single fixed-length vector loses information on long inputs. Attention lets the decoder look at every encoder state and weight them.
6. Attention processes all tokens at once and has no built-in order. Positional encoding gives each token a position signal.
7. So that a position cannot see future tokens, which keeps training and generation consistent with next-token prediction.
8. The query comes from the decoder. The keys and values come from the encoder output.
9. The number of attention heads in each attention layer. The number of stacked layers is separate.
10. Transfer learning reuses knowledge from one task for a related task. Fine-tuning updates a pre-trained model's weights on a task-specific dataset.

---

## 10. Hands-on exercises

**Exercise 1: Load and inspect (30 minutes).** Load a small text-to-image pipeline with `from_pretrained`. Print the names of its components.
- Pass: you can name the text encoder, the denoiser, and the decoder.

**Exercise 2: Autoregressive trace (30 minutes).** Use a small decoder-only model to generate 20 tokens. Print the top 5 probabilities at each step.
- Pass: you can point to the step where the choice changed the meaning.

**Exercise 3: Masked fill (30 minutes).** Use a BERT-type model to fill a masked word in three sentences.
- Pass: you can explain why BERT can see both sides of the gap and a decoder cannot.

**Exercise 4: Attention by hand (45 minutes).** Use three 2-dimensional vectors as Q, K and V. Compute scaled dot-product attention with a calculator or NumPy.
- Pass: you get the weighted sum and can explain each step.

**Exercise 5: Model card review (20 minutes).** For one encoder-decoder model (T5 or BART), write down its architecture, its pre-training objective, and its licence.
- Pass: you can say which block each part of the model uses.

---

## 11. Source gaps and open questions

- The lesson date is from the LMS index. Confirm it.
- The lesson said the next session would cover the QKV calculation, the transformer coding, BERT, and evaluation metrics. Recording 41 onwards.
- The lesson said a PDF of the slides would be uploaded. Check Drive.
- The lesson's student question about the connection between transformers and generative AI was answered in the lesson: generative models such as GPT are decoders.
- The Stable Diffusion code was not re-run in this lesson. Recording 39's run is the reference.

---

## 12. Coverage checklist

- [x] Recording 40 transcript read to the end.
- [x] Stable Diffusion code walk-through, with the accelerate correction.
- [x] Hugging Face model pages, tokens, local versus API.
- [x] Autoregressive versus autoencoding, with the autocomplete and mask corrections.
- [x] History from RNN to transformer, with the paper-date correction.
- [x] Encoder, decoder, positional encoding, multi-head, cross-attention, with the QKV source correction.
- [x] Transfer learning and fine-tuning, with the terminology correction.
- [x] Gaps: denoiser and scheduler, token handling, licences, BERT objectives, residual and layer norm, scaled dot product, sampling, PEFT, context-length cost, pricing units.
- [ ] Lesson date to confirm in the LMS.
- [ ] Slides PDF in Drive to check.
