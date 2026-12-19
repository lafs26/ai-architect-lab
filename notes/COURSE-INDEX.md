# Learnbay GenAI Course: Master Index

**Course:** LearnBay / Learnvista GenAI Engineering. LMS module LB_GenAI_4thjuly_WKND_MR_26 (course 222503). Built from the LMS Modules, Class Recordings and Sessions pages on 12 Dec 2026.

**Structure of the LMS:** 43 scheduled sessions (Jul 4 to Dec 12, 2026), 6 attended so far. Class Recordings holds 40 numbered recordings, each with a video and a PDF. Recording numbers 4 and 32 have no title on the LMS. Recording 3 appears under two titles. A Drive Link material points to the shared folder "GenAI by Swapna- 1st Aug 2026", which holds one folder per class day.

**Date sources:** Dates come from the Sessions tab (class date) and from the AI summary for each class. Where a recording's date is inferred from its topic and the matching Drive folder name, it is marked *inferred*. Recording-to-date links marked *inferred* should be checked once the LMS recording is opened.

**Status key:** *Read* = full transcript read and covered in notes. *Summary* = LMS AI summary only. *Pending* = not yet recorded or not yet read.

---

## Part A: Course at a glance

| Phase | Recordings | Dates (2026) | Core topics | Status |
|---|---|---|---|---|
| A. ML and data foundations | 1 to 15 | Jul 4 to Aug 22 (some classes under instructor Tushar, Learnbay 3) | Analytics types, ML workflow, bias and variance, data preprocessing, imputation, encoding, outliers, scaling, PyCaret, regression, recommender systems, decision trees, neural network basics | Summary |
| B. Deep learning and NLP | 14 to 20 | Sep 4 to Sep 19 | ANN, CNN, RNN, LSTM, NLP text representation (Bag of Words, TF-IDF), Naive Bayes spam classifier, Word2Vec | Summary; Sep 25 LSTM lab *Read* (21) |
| C. Bridge to GenAI | 21 to 22 | Sep 25 to Sep 26 | LSTM lab (tokenizer, padding, embedding, LSTM, Dense), attention, self-attention, transformer, LLMs | *Read* (see notes file) |
| D. Prompt engineering and APIs | 23 to 29 | Oct 2 to Oct 23 | OpenAI and Gemini API keys, roles and prompts, chatbot with memory, Streamlit front-end, Gemini sentiment analysis | Summary |
| E. LangChain and RAG | 30 to 40 | Oct 24 to Dec 5 | LangChain (prompts, parsers, loaders), text splitting and chunking, embeddings, vector stores, retrieval, RAG architecture, multimodal RAG, RAG evaluation, Stable Diffusion | Summary |
| F. Transformers in depth, BERT, evaluation | Pending | Dec 6 onward | Transformer architecture, QKV, BERT, evaluation metrics | Pending (Drive folders "06th dec -transformer architecture", "12th dec QKV & BERT", "13thdec BERT EVAL METRICS") |
| G. Agentic AI and production | Pending | Planned | Agents, LangGraph, Hugging Face, low-code platforms, deployment | Pending (planned in course roadmap) |

---

## Part B: Recording-by-recording index

### Phase A: ML and data foundations

| No. | LMS title | Date | Topics | Status |
|---|---|---|---|---|
| 1 | ML_and_AI_Foundations | Aug 1 | Class format, analytics types (descriptive, diagnostic, predictive, prescriptive), ML development flow, benchmarks, bias vs variance, train/test split, data preparation preview | Summary |
| 2 | Machine_Learning_Foundations_From_Data_Prep_to_Linear_Regression | Aug 1 (inferred) | Data preparation, EDA, Titanic nulls, linear regression start | Summary |
| 3 | Linear_Regression_and_Learner_Feedback_Session; Linear_Regression | Aug 1 to 7 (inferred) | Linear regression, learner feedback. Two titles on the LMS | Pending |
| 4 | *(no title on LMS)* | Unknown | Unknown | Pending (gap) |
| 5 | Machine_Learning_Evaluation_and_Neural_Networks_Intro | Aug 7 to 15 (inferred) | Model evaluation, neural network introduction | Pending |
| 6 | Neural_Networks_From_Theory_to_Practice | Aug 15 to 22 (inferred) | Neural networks, practice | Pending |
| 7 | GenAI_Course_Overview_From_ML_Basics_to_LLMs | Jul 31 to Aug 1 (inferred) | Course roadmap, ML to LLM path | Pending |
| 8 | Data_Analysis_and_ML_Fundamentals_Training | Aug 7 (inferred) | EDA, ML fundamentals | Summary (Aug 7) |
| 9 | Data_Preprocessing_Handling_Missing_Values_and_Outliers | Aug 7 (inferred) | Missing-value rules (mode, median, mean), 25% missing rule, Titanic imputation, arbitrary imputation, train/test split with random_state | Summary |
| 10 | KNN_Imputation_and_Categorical_Encoding_Explained | Aug 8 (inferred) | KNN imputation, KNNImputer, one-hot vs label encoding, IQR outliers | Summary |
| 11 | Outlier_Treatment_and_Feature_Scaling_in_Data_Preprocessing | Aug 15 (inferred) | Trimming vs capping, Gaussian method, feature scaling, MPG demo | Summary |
| 12 | PyCaret_Machine_Learning_Training_Classification_Clustering_Regression (listed twice) | Aug 21 | PyCaret low-code workflow, classification metrics (accuracy, AUC, recall, precision, F1, Kappa, MCC), K-means clustering, regression metrics (MAE, MSE, R2) | Summary |
| 13 | GenAI_Training_Recap_ML_Basics_and_Next_Steps | Aug 22 (inferred) | Regression recap, coefficients and intercept, residual plots, cosine similarity and recommender systems, decision trees (Gini, entropy, depth) | Summary |
| 14 | Deep_Learning_and_NLP_Fundamentals | Aug 29 to Sep 4 (inferred) | Deep-learning basics, NLP start | Pending |
| 15 | NLP_and_Deep_Learning_Training_From_GANs_to_Transformers | Aug 29 to Sep 4 (inferred) | NLP and DL, GANs mentioned, transformer preview | Pending |

### Phase B: Deep learning and NLP

| No. | LMS title | Date | Topics | Status |
|---|---|---|---|---|
| 16 | ANN_and_CNN_Architectures_and_Activation_Functions | Sep 4 to 5 | ANN layers, forward propagation, activation functions, CNN | Summary (Sep 4 and 5) |
| 17 | NLP_Basics_with_RNN_and_LSTM | Sep 5 to 6 | Sequential data, RNN memory, LSTM gates | Summary (Sep 5) |
| 18 | NLP_Foundations_Review_BoW_to_TF-IDF | Sep 11 to 12 | Bag of Words, TF-IDF, stop words, tokenization, context-aware representations | Summary (Sep 11) |
| 19 | Spam_Detection_with_Naive_Bayes_and_TF-IDF | Sep 18 to 19 | Naive Bayes via Bayes' theorem, spam classification with TF-IDF | Summary (Sep 18) |
| 20 | Word2Vec_Training_and_Deployment_Challenges | Sep 19 to 20 | Word2Vec, pre-trained models in practice | Summary (Sep 19) |
| 21 | From_LSTMs_to_Transformers_GenAI_Foundations | Sep 25 (8:30 class) | LSTM spam-classifier lab, tokenizer, setup problems | **Read**: notes/2026-09-25-two-recordings-lstm-lab-and-genai-intro.md |
| 22 | Generative_AI_and_Transformer_Fundamentals | Sep 25 (9:30 class) and Sep 26 | Padding, embedding, LSTM, Dense, training, attention, self-attention, transformers, LLMs | **Read**: same notes file |

### Phase D: Prompt engineering and APIs

| No. | LMS title | Date | Topics | Status |
|---|---|---|---|---|
| 23 | OpenAI_API_Setup_and_Prompt_Engineering_Guide | Oct 3 (Sat) | OpenAI key and billing, roles and persona, zero-shot and few-shot, output structuring | **Read**: notes/2026-10-03-openai-api-setup-and-prompt-engineering-basics.md |
| 24 | Secure_Prompt_Engineering_with_OpenAI_and_Gemini_APIs | Oct 4 (Sun) | Three key-handling methods, first OpenAI calls, embeddings, image generation, cost | **Read**: notes/2026-10-04-secure-api-keys-and-first-openai-calls.md |
| 25 | Learnvista_Prompt_Engineering_Training_Essentials | Oct 10 (Sat) | Reusable get_completion function, sentiment and pairing, Titanic code, SQL, chain of thought | **Read**: notes/2026-10-10-prompt-task-patterns-roles-and-chain-of-thought.md |
| 26 | Gemini_API_Setup_and_Secure_Development_Guide | Oct 11 (Sun) | Gemini key and SDK, generate_content, free-tier limits, closed and open domain, summarisation, data safety | **Read**: notes/2026-10-11-gemini-api-closed-open-domain-and-summarisation.md |
| 27 | Prompt_Engineering_and_AI_Chatbot_Development_Workshop | Oct 16 (unconfirmed) | Chat loop, exit words, memory via history list, system/user/assistant roles, flipped interaction, LangChain overview, first Streamlit app | **Read**: notes/2026-10-16-chatbot-memory-roles-flipped-interaction-langchain-streamlit.md |
| 28 | AI_Chatbot_Development_with_Streamlit_and_Gemini | Oct 17 (unconfirmed) | Streamlit rerun model, session state, history sent per call, sidebar key, Gemini client, troubleshooting | **Read**: notes/2026-10-17-streamlit-chat-ui-session-state-and-gemini.md (final lines garbled) |
| 29 | Sentiment_Analysis_with_Gemini_and_LangChain_Integration | Oct 24 (Sat; transcript confirms) | Gemini sentiment app, deprecated SDK fix, LangChain architecture, model agnostic, basic vs chat models, prompt vs template | **Read**: notes/2026-10-24-gemini-sentiment-app-langchain-architecture-prompt-templates.md |

### Phase E: LangChain and RAG

| No. | LMS title | Date | Topics | Status |
|---|---|---|---|---|
| 30 | LangChain_Prompt_Engineering_Essentials | Oct 24 per LMS (transcript suggests Oct 25; confirm) | Models, invoke, static vs template vs chat prompt templates, format methods, LCEL intro | **Read**: notes/2026-10-25-langchain-models-prompts-templates-and-lcel-intro.md |
| 31 | LangChain_LCEL_Parsers_Pydantic_and_Document_Loaders | Oct 30 | First chain (prompt, model, parser), CSV/datetime/JSON/Pydantic parsers, document loaders (text, PDF, CSV, web, directory) | **Read**: notes/2026-10-30-langchain-output-parsers-pydantic-and-document-loaders.md |
| 32 | Text_Splitters_Embeddings_and_Vector_Stores | Nov 1 per transcript (LMS listing says Oct 31; confirm) | Why split, chunk size and overlap, character and recursive splitters, embed_query vs embed_documents, OpenAI dimensions, FAISS similarity search | **Read**: notes/2026-11-01-text-splitters-embeddings-and-vector-stores.md |
| 33 | LangChain_Retriever_and_RAG_Concepts | Nov 14 (transcript; LMS says Nov 13 to 14; confirm) | Retrievers, similarity search (cosine, Euclidean, dot product), top-k, as_retriever, why RAG, indexing and RAG pipelines | **Read**: notes/2026-11-14-retrievers-similarity-search-and-rag-architecture.md |
| 34 | RAG_Architecture_and_Text_Processing_Deep_Dive | Nov 15 (transcript folder says 15th November; LMS listed Nov 14; confirm) | Tokenization vs chunking vs embedding, vector store metadata, tiktoken, more loaders (SRT, CSV, GitHub, Markdown, unstructured, JSON jq, PDF), language/Markdown/token splitters, Dify intro | **Read**: notes/2026-11-15-tokenization-loaders-and-code-markdown-token-splitters.md |
| 35 | RAG_Implementation_From_Student_Projects_to_Multimodal_Systems | Nov 20 (index; transcript undated; confirm) | Project demos, simple RAG in Colab (JSON and PDF loading, Chroma with cosine, retriever, augmentation, RunnablePassthrough), unstructured PDF loader preview | **Read**: notes/2026-11-20-simple-rag-end-to-end-chroma-and-runnable-passthrough.md |
| 36 | Multimodal_RAG_with_PDFs_Tables_Text_and_Images | Nov 21 (inferred; transcript undated; confirm) | Table HTML to Markdown, image Base64 and vision summaries, text and table summaries, Chroma plus Redis multi-vector retriever, image display, separating results by type | **Read**: notes/2026-11-21-multimodal-rag-tables-images-summaries-and-multi-vector-retriever.md |
| 37 | Multimodal_RAG_Pipeline_Training | Nov 27 | Multimodal RAG chain (item getter, runnable pass-through and lambda, augmentation prompt, retrieval and final chains), image-splitting gap, similarity thresholds, retrieval metrics (contextual precision, recall, relevancy) | **Read**: notes/2026-11-27-multimodal-rag-chain-and-retrieval-evaluation-metrics.md |
| 38 | RAG_Evaluation_Metrics_and_Pipeline_Training | Nov 28 | Generator metrics (answer relevancy, faithfulness, hallucination, G-Eval custom judge), DeepEval test cases, forced-failure testing, threshold retriever walkthrough | **Read**: notes/2026-11-28-generator-metrics-deepeval-and-rag-evaluation-code.md |
| 39 | AI_Tools_and_RAG_Evaluation_Demo | Dec 4 | Student demos, golden dataset with DeepEval synthesizer, batch evaluation, Stable Diffusion concept, Hugging Face models | **Read** [notes](notes/2026-12-04-golden-datasets-synthetic-test-cases-and-stable-diffusion-basics.md) |
| 40 | In-depth_Technical_Review_of_Stable_Diffusion_and_Transformers | Dec 5 | Stable Diffusion code, autoregressive vs autoencoding, RNN to transformer history, encoder-decoder, cross-attention | **Read** [notes](notes/2026-12-05-transformers-autoregressive-vs-autoencoding-and-attention-history.md) |
| 41 | QKV_and_BERT_Training | Dec 12 | Static vs contextual embeddings, query/key/value, attention scores and softmax, BERT base and large, WordPiece, MLM 80/10/10, NSP, data exposure question | **Read** [notes](notes/2026-12-12-qkv-attention-bert-architecture-and-pretraining.md) |
| 42 | Transformer_Evaluation_Metrics_and_HF_Tasks | Dec 13 | Perplexity, BLEU, METEOR, ROUGE and ROUGE-L, GLUE and SuperGLUE, Hugging Face pipelines (sentiment, QA, summarisation, NER, translation), sentence embeddings, FLUX gated access, student RAG project | **Read** [notes](notes/2026-12-13-transformer-evaluation-metrics-and-hugging-face-pipelines.md) |

### Phase F: Transformers in depth and evaluation (in progress)

| Session | Drive folder (name, date) | Topics expected | Status |
|---|---|---|---|
| Dec 6 | "06th dec -transformer architecture" | Transformer architecture in depth | Pending |
| Dec 11 | Class listed as absent | Missed session | Pending |
| Dec 12 | "12th dec QKV & BERT" (today, class ongoing) | QKV, BERT | Pending |
| Dec 13 | "13thdec BERT EVAL METRICS" | BERT evaluation metrics | Pending |

---

## Part C: Gaps and missing topics

**From the LMS itself**
1. Recording 4 has no title and no visible summary. Check its PDF and video.
2. Recording 32 has no title. Its summary matches text splitting and embeddings (Oct 31).
3. Recording 3 appears under two titles. Confirm they are the same class.
4. Sessions with no LMS recording, or with a "cancelled" status, are listed in the Sessions tab. The Drive folders for these dates are the fallback source.

**Topics in the course that the LMS titles do not name (added to the index)**

| Topic | Where it belongs | Why it matters for interviews |
|---|---|---|
| Positional encoding | Transformer architecture (Phase F) | Without it, self-attention ignores word order |
| Multi-head attention (MHA) | Phase F, after self-attention | Explains how transformers capture several relations at once |
| Feed-forward block, residual connections, layer normalisation | Phase F | Core parts of a transformer block |
| Encoder vs decoder, masked self-attention | Phase F | Distinguishes BERT (understanding) from GPT (generation) |
| BERT pretraining (masked language model) | Phase F | Foundation for classification and search |
| Evaluation metrics for classification (precision, recall, F1, confusion matrix) | Phase A (Aug 21) and Phase F | Needed beyond accuracy |
| Tokenization, subword methods (BPE, WordPiece) | Phase C and E | Modern LLM input pipeline |
| Context window, token limits | Phase E (splitting) | Limits how much text a model sees |
| Temperature and sampling | Phase D to E | Controls randomness in generation |
| Hallucination, knowledge cutoff, privacy | Phase C and D | Core LLM risks |
| Guardrails | Planned in roadmap | Safety layer for LLM apps |
| Fine-tuning, instruction tuning, RLHF | Planned (Phase G) | How base models become assistants |
| Agentic AI, LangGraph | Planned (Phase G) | Multi-step tool-using systems |
| Hugging Face (Hub, transformers, diffusers) | Phase E and G | Standard open-model toolkit |
| Low-code platforms | Phase A (PyCaret) and planned | Rapid model building |
| Vector databases (FAISS, Chroma) | Phase E | Storage and search for embeddings |
| Graph RAG | Planned in roadmap | Retrieval over linked knowledge |
| Deployment (Streamlit, FastAPI, containers) | Phase D and planned | Turning prototypes into services |
| Cost and token metering | Phase D | API budgeting |

---

## Part D: Notes files

- `notes/2026-09-25-two-recordings-lstm-lab-and-genai-intro.md`: LSTM lab, attention, self-attention, transformers, LLMs (recordings 21 and 22).
- `notes/session-21-lstm-to-transformers.md`: earlier session 21 notes (committed previously). Check it against the notes file above before using.
- `notes/2026-10-03-openai-api-setup-and-prompt-engineering-basics.md`: recording 23.
- `notes/2026-10-04-secure-api-keys-and-first-openai-calls.md`: recording 24.
- `notes/2026-10-10-prompt-task-patterns-roles-and-chain-of-thought.md`: recording 25.
- `notes/2026-10-11-gemini-api-closed-open-domain-and-summarisation.md`: recording 26.
- `notes/2026-10-16-chatbot-memory-roles-flipped-interaction-langchain-streamlit.md`: recording 27 (date unconfirmed).
- `notes/2026-10-17-streamlit-chat-ui-session-state-and-gemini.md`: recording 28 (date unconfirmed).
- `notes/2026-10-24-gemini-sentiment-app-langchain-architecture-prompt-templates.md`: recording 29.
- `notes/2026-09-26-genai-intro-attention-to-llms.md`: 26 Sep class (recording 22).
- `notes/hands-on-studybuddy-gemini-streamlit.md`: 19 Dec hands-on guide.
- `notes/COURSE-INDEX.md`: this file.

## Part E: Next actions

1. Confirm the 16 and 17 Oct dates from the LMS header or the Drive folders (the "18th oct - VSCODE" folder may be one of them). Locate the Drive folders for 10, 11, 16, 17 and 24 Oct.
1a. Recordings 30 to 42 are read. Next: recording 43 (fine-tuning, PEFT, LoRA and QLoRA) and onward. Phase F sessions after 42 are still unread.
2. Open recordings 3, 4, 5, 6, 7, 8, 14, 15, 23, 24 and 32 in the LMS and fill their titles and summaries here.
3. Write notes for Phase A to E in the concept-first, diagram format. Start with Phase A, since it is the base for the ML section.
4. Write notes for Phase F as each class is held.
