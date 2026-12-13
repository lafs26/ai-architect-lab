# Session 21: From LSTMs to Transformers (GenAI Foundations)

**Source:** LearnBay LMS, module "LB_GenAI_4thjuly_WKND_MR_26", Class Recordings #21. Video length 1:08:01. Transcript used: auto-generated, full length (00:00 to 67:55).
**Drive cross-reference:** Drive folder "26th sep -LSTM" (modified Sep 25) is the likely match by date and topic. Its contents could not be opened from the browser because it is not signed in. Drive "06th dec -transformer architecture" may hold the transformer material. Not verified.

## 1. Class context and scope (00:00 to 09:00)

- Previous class: name-based model and Word2Vec (session 20).
- Plan for this class: finish LSTM with code, then bridge to LLMs. The instructor said LLMs would be covered later.
- Recording covers the LSTM lab only. Transformers, attention, and LLMs are not in this recording.

## 2. Concept recap (10:15 to 11:39)

- **RNN limitation:** limited memory over long sequences. LSTM was built to fix this with gates (forget gate, remember/input gate) that decide what to keep.
- **Text-to-number history:** Bag of Words (word presence and counts), then TF-IDF (adds weight for important words), then Word2Vec (dense vectors).
- **Why conversion is needed:** neural networks take numbers, not raw text.
- **Embedding layer:** LSTM models include an Embedding layer that does the text-to-vector step inside the model.

## 3. Code walkthrough: spam classifier with LSTM (14:00 to 37:00)

- **Dataset:** the same spam/ham dataset used for Naive Bayes.
- **Preprocessing (same as Naive Bayes):**
  - Label encoding: spam/ham converted to 1/0.
  - Drop rows with null values.
  - X = message text, y = label.
  - Train/test split 80/20.
- **Keras pieces:**
  - `Tokenizer(num_words=5000)`: `fit_on_texts` builds a vocabulary of the top 5,000 most frequent words. Each word gets an integer index, and frequencies are counted.
  - Worked example from the lecture: "free call now win cash prize" maps each word to an index.
  - `pad_sequences`: makes all sequences the same length.
  - Layers: `Sequential`, `Embedding`, `LSTM`, `Dense`.

## 4. Setup problems in class (37:00 to 67:55)

Most of the class time went to installation problems, not model concepts.

- `ModuleNotFoundError` for TensorFlow: `pip install tensorflow`, then restart the Jupyter kernel.
- Kernel crashes: traced to the Python version. Some learners worked on 3.13.x. The instructor suggested a separate environment (conda) per course.
- Pandas version errors: fixed for some learners by installing a compatible version.
- Colab: runtime restart, then reimport.
- Some learners used VS Code and others Jupyter. Installs were run in a new notebook under a new kernel.

## 5. Where the recording stops (67:55)

- The session was ended partway through setup for a platform glitch, and learners had to re-login through a new link.
- The LSTM model build, training, and evaluation were not reached in this recording.
- The concepts "why the embedding layer" and "how LSTM leads to transformers" are not covered here.

## Key takeaways

- RNN memory limit led to LSTM gates.
- Text must become integer sequences (Tokenizer) and fixed-length arrays (pad_sequences) before an Embedding layer.
- Same spam dataset and preprocessing as Naive Bayes, so the two models can be compared.

## Open questions and next steps

- Get the model-building section (layers, compile, fit) from the next recording or the Drive notebook.
- Review "26th sep -LSTM" and "06th dec -transformer architecture" in Drive once signed in.
- Confirm the Python version for TensorFlow on the local machine.
