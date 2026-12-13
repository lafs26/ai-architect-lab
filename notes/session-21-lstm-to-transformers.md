# Session 21: From LSTMs to Transformers (GenAI Foundations), Detailed Study Notes

**Course:** LearnBay / Learnvista, GenAI program. Module "LB_GenAI_4thjuly_WKND_MR_26", Class Recordings item #21.
**Recording:** lesson 2524636 on the LMS. Video length 1:08:01. Transcript used: LMS auto-generated transcript, covering 00:00 to 67:55 (the full recording).
**Drive cross-reference:** Drive folder "26th sep -LSTM" (modified Sep 25) is the likely match by date and topic. Its files could not be opened, because the browser is not signed in to Google. Drive folder "06th dec -transformer architecture" may hold the transformer material. Neither was verified.
**Transcript caveat:** The transcript is auto-generated. Some words are misheard (e.g. "Learnway" for LearnBay, "LSDM" for LSTM, "Q-/U-TensorFlow" likely for a pip install command). Commands below are reconstructed from the spoken explanation. Check exact commands against the Drive files.
**Source line in this document:** Items under "What was taught" come from the recording. Items under "AI Solution Architect perspective" are added by me as explanation and are not from the class.

---

## 1. Where this session sits in the course

- The previous class (session 20) covered the name-based model and Word2Vec.
- Plan for this class: finish the LSTM with code, then bridge to LLMs. The instructor said LLMs would come only after the reasons for their development were understood.
- This recording covers only the LSTM spam-classifier lab. The transcript does not reach transformers, attention, or LLMs.

## 2. Session timeline

| Timestamp | Segment | What happened |
|---|---|---|
| 00:00 to 09:00 | Opening and logistics | Attendance and greetings. A late-joining student was told they had missed the earlier intro. Drive link shared. Students asked for the link. |
| 09:00 to 10:15 | Set the goal | Plan: LSTM code today, then LLMs later. |
| 10:15 to 11:39 | Concept recap | RNN memory limit, LSTM gates, text-to-number history (BoW, TF-IDF), need for an embedding layer. |
| 11:39 to 12:34 | Embedding layer | Introduced as the in-model text-to-vector conversion step. |
| 12:34 to 14:00 | Imports | Pandas, string, train_test_split, Tokenizer, pad_sequences, Sequential, Embedding, LSTM, Dense. |
| 14:00 to 15:17 | Dataset | Reuse of the spam/ham dataset from the Naive Bayes session. |
| 15:17 to 18:14 | Preprocessing | Label encoding to 0/1, null removal, X and y, 80/20 split. |
| 18:14 to 19:41 | Start of LSTM step | Teacher starts the LSTM section. TensorFlow "module not found" error appears. Fix: pip install tensorflow, restart the kernel. |
| 19:56 to 25:29 | Tokenizer explained | Vocabulary building, num_words, fit_on_texts, word index, frequency, worked example. |
| 25:29 to 29:20 | Kernel crashes | The kernel crashes for many students. Python version identified as a likely cause. |
| 29:20 to 37:00 | Python version workarounds | Versions reported as working: 3.13.x for some students; 3.11 mentioned later. Separate environment recommended. Colab used by one student. |
| 37:00 to 47:14 | Kernel switching and notebook setup | Create new notebook, select the new kernel, rerun installs. Students resolve issues one by one. |
| 47:14 to 56:18 | Windows-only command confusion | A command written for Windows (transcribed as "Wingit") fails in Jupyter. Student told to remove it and reinstall with the Python-only commands. |
| 56:18 to 61:49 | Pandas and warnings | Pandas version issue. Teacher says TensorFlow import warnings can be ignored if the import works. |
| 61:49 to 66:12 | Pandas install, Colab | Students asked to install a compatible pandas. Colab users asked to restart runtime, then import TensorFlow. Shared Drive file with commands for affected students. |
| 66:12 to 67:55 | Platform glitch and end | The session link glitched. Teacher ended the session and asked everyone to rejoin through a new link. The recording stops at 67:55. |

## 3. What was taught (from the recording)

### 3.1 Why LSTM exists

- Earlier RNNs had limited memory. Long sequences caused trouble, and LSTM was developed to fix that.
- LSTM adds a gate structure. The forget gate and the remember (input) gate decide what to keep in memory and what to drop.
- The class did not go into the output gate or the cell-state equations. Those are covered in Section 6.

### 3.2 Text-to-number history, as recapped

1. **Bag of Words (BoW):** counts word presence and frequency in each document. Order is lost.
2. **TF-IDF:** word frequency weighted by how rare the word is across documents, so important words get more weight. The instructor said TF-IDF was commonly used with deep learning models.
3. **Word2Vec:** dense word vectors (session 20).
4. **Embedding layer (inside the network):** a learned lookup that turns integer word IDs into dense vectors. This is the step the LSTM model uses.

Key point from the recording: neural networks take numbers only. Raw text cannot go straight into an LSTM. Some conversion must happen first.

### 3.3 The spam classifier lab, step by step

**Dataset.** The same spam/ham dataset used in the Naive Bayes session (the Drive folder "19thsep-NAIVE BAYES"). Students were asked to place it in the same working folder.

**Label encoding.** The text labels "spam" and "ham" are converted to 0 and 1.

**Missing values.** Rows with null values are removed.

**Inputs and target.** X is the message text (the input). y is the label (the target). This matches the Naive Bayes setup.

**Train/test split.** 80% train and 20% test.

**Tokenizer.**
- Keras `Tokenizer` with `num_words=5000`.
- `fit_on_texts` learns a vocabulary from the training text. It does not just convert text. It builds a dictionary of words and integer IDs.
- `num_words=5000` keeps only the top 5,000 most frequent words in the vocabulary.
- The tokenizer also counts how often each word appears.
- Worked example from the class: the sentence "free call now win cash prize" assigns IDs in order (free=1, call=2, now=3, win=4, cash=5, prize=6). A second sentence repeats "prize" and "cash," so their counts rise to 2.
- The instructor passed the training split (after the 80/20 split) into `fit_on_texts`. The class did not spell out why the test split is kept out of this step. Section 7.3 explains it.

**pad_sequences.** Makes every sequence the same length by padding. Without this, the LSTM cannot take a batch of unequal-length sequences.

**Model imports.** `Sequential`, `Embedding`, `LSTM`, `Dense`. Sequential is the same stacking pattern used in earlier ANN and CNN sessions. The model was not built or trained in this recording.

### 3.4 Environment and installation (taught as practice)

- Install TensorFlow with pip. Restart the Jupyter kernel afterwards.
- Choose a Python version that TensorFlow supports. Versions 3.13.x worked for some students. The instructor said a version such as 3.13.14 was worth trying. Compatibility depends on the machine.
- Use a separate environment per course. The instructor said this is "a better option at any point of time."
- Pandas: install a version compatible with the Python and TensorFlow combination. One student's issue was fixed by using an older compatible pandas.
- Colab: restart the runtime, then import TensorFlow again.
- Switch the notebook kernel after installation. A new notebook under the new kernel is the cleanest path.
- TensorFlow warnings are acceptable if the import succeeds.

## 4. Problems that came up (what to remember)

| Problem | Cause (as explained) | Fix given in class |
|---|---|---|
| `ModuleNotFoundError: tensorflow` | TensorFlow not installed in the active kernel | `pip install tensorflow`, then restart the kernel |
| Kernel crashes when importing TensorFlow | Python version not compatible with the TensorFlow build | Use a supported Python (3.13.x was reported as working), or a separate conda environment |
| Pandas version error | Installed pandas incompatible with the environment | Install a compatible pandas version |
| Windows-only command fails in Jupyter | Command is for a Windows terminal, not a notebook cell | Remove it and use only the pip/conda commands from the shared file |
| Colab import failure | Runtime still holds old packages | Restart runtime, then reimport |
| Session link glitch | Platform issue at about 66 minutes | Re-login through a new link |

The lesson for a solution architect: most of this session's time went to dependency and environment issues. This is a real deployment risk. Section 7 covers how to reduce it.

## 5. Where the recording ends

- The recording stops at 67:55 when the session was ended for a platform issue. Learners were asked to rejoin through a new link.
- Not covered in this recording: model building (layer sizes, activation, compile), training with `fit`, evaluation metrics, the embedding dimension choice, and the LSTM-to-transformer transition.
- The class moved from the LSTM lab directly into setup troubleshooting. The model section should be in a later recording or in the Drive notebook.

## 6. Concepts the class introduced but did not finish (to study next)

- **Embedding layer:** what the vectors represent, how the vector size is chosen, and how it is trained.
- **LSTM internals:** the forget, input, and output gates; the cell state; how hidden state passes through time.
- **Sequence padding and truncation:** choosing a maximum length.
- **Dense output layer and sigmoid:** how the 0/1 spam output is produced.
- **Loss and metrics:** binary cross-entropy and how accuracy, precision, and recall are judged on spam data.

## 7. AI Solution Architect perspective (my addition, not taught in class)

This section is explanation added for the AI Solution Architect goal. It is not part of the recording.

### 7.1 Why LSTM led to transformers

- RNNs and LSTMs read tokens one at a time. That makes training hard to parallelize. Long-range dependencies still degrade over very long sequences.
- Transformers replace recurrence with **self-attention**. Every token can attend to every other token in one step. Training parallelizes across the sequence.
- Core transformer parts: token embeddings plus positional encodings; multi-head self-attention; feed-forward blocks; residual connections; layer normalization. Encoder-only (e.g. BERT-style) models suit classification and retrieval. Decoder-only (GPT-style) models suit generation. Encoder-decoder models suit translation and summarization.
- Modern LLMs are large decoder-only transformers pre-trained on text and then adapted by fine-tuning, instruction tuning, or prompting.

### 7.2 Architect decision framework (what to compare)

| Option | When to pick | Trade-offs |
|---|---|---|
| TF-IDF plus Naive Bayes or logistic regression | Strong baseline, small data, fast and cheap | Misses word order and context |
| LSTM or CNN with an embedding layer | Custom model, moderate data, no large pretrained model allowed | Needs more training data and tuning; slower than attention models in practice |
| Fine-tuned transformer (e.g. encoder model) | Classification with labeled data and accuracy needs | GPU cost, MLOps overhead |
| Hosted LLM API with prompting | Fast to start, general-purpose tasks | Per-call cost, latency, data-privacy review, vendor dependency |

Architect rule of thumb: start with a simple baseline, measure it, then move up only if the metric gap justifies the cost.

### 7.3 Production issues in the tokenizer and preprocessing

- **Vocabulary fitting:** fit only on training data. Fitting on all data leaks information into evaluation.
- **Out-of-vocabulary (OOV) words:** set an `oov_token` so unseen words at inference time map to a known token instead of disappearing.
- **Serialize the tokenizer** (save its word index) with the model. A model served with a different tokenizer produces wrong results. This is a common production bug.
- **Consistent preprocessing:** the same cleaning steps must run at training time and serving time.
- **Max sequence length:** affects memory, latency, and truncation of long messages.

### 7.4 Evaluation for a spam-style problem

- Accuracy can look high on imbalanced data even when the model misses spam. Use precision, recall, F1, and a confusion matrix.
- A false positive (a legitimate message marked as spam) and a false negative (spam reaching the inbox) have different costs. Choose the decision threshold based on that cost.
- Keep a holdout test set that is never used for tuning.

### 7.5 Reproducibility and deployment (the lesson from the setup problems)

- Pin the Python version, package versions, and TensorFlow version in a file (`requirements.txt` or `environment.yml`).
- Use one environment per project (venv or conda). Avoid installing into the base environment.
- For deployment, package the model, tokenizer, and environment in a container.
- Record the exact model version, training data version, and metrics for each release.
- Monitor drift: spam patterns change, so plan for retraining.

## 8. Key takeaways

1. RNN memory limits led to LSTM gates (forget and remember gates) that decide what to keep.
2. Neural networks need numeric input. Text goes through a tokenizer (vocabulary, integer IDs, top-N words) and pad_sequences (equal length) before an Embedding layer.
3. Fit the tokenizer on training data only, after the split.
4. The spam dataset and preprocessing match the Naive Bayes session, so the two models can be compared fairly.
5. Environment setup (Python version, TensorFlow, pandas, kernel) took most of this class. For a solution architect, reproducible environments are a core deliverable.

## 9. Open questions and next steps

- Get the model-building section (layers, compile, fit, evaluate) from the next recording or the Drive notebook.
- Read the Drive files "26th sep -LSTM" and "06th dec -transformer architecture" after signing in to Google in the built-in browser.
- Confirm the Python version that works with TensorFlow on the local machine, and record it here.
- Write a comparison of the Naive Bayes, LSTM, and transformer results on the same spam dataset.
