# Learnbay GenAI: Two Recordings dated 25 Sep 2026 (combined study document)

**Course:** LearnBay / Learnvista GenAI program, instructor Swapna. Module "LB_GenAI_4thjuly_WKND_MR_26", LMS course 222503, Class Recordings.

**The two recordings:**

| | Recording A | Recording B |
|---|---|---|
| LMS title | "GenAI DL by Swapna" | "GenAI by Swapna" |
| Scheduled slot | 8:30 AM to 9:30 AM | 9:30 AM to 12:00 PM |
| Video length | 1:08:01 | 2:33:05 |
| Transcript coverage | 00:00 to 67:55 (ends at a platform glitch) | 00:02 to 152:57 (complete) |
| Transcript size | 36,170 characters | 116,384 characters |
| Topic | Last DL class: LSTM spam-classifier lab, up to the tokenizer and setup problems | Finishes the LSTM lab (padding, embedding, LSTM, Dense, compile, train, test), then the bridge from LSTM to attention, self-attention, transformers and LLMs |

**Dates to confirm:** The LMS Sessions list places both recordings under "Sep 25, Friday". The player titles read "26-Sep-2026". This document uses the 25 Sep label from the list, as requested. Check the date against your calendar.

**Drive cross-reference:** The shared Drive folders could not be read. The browser is not signed in to Google. The instructor said each day has a Drive folder with a Word file called "temp code" that holds the code pasted line by line. The notes below are from the transcripts only.

**Transcript caveats:** These are auto-generated captions. Some names and terms are garbled. Examples: "LSDM" for LSTM, "Bandu" for the 2014 attention author, "Wingit" for a Windows command, and "13019" for a sequence of IDs. Numbers read aloud are given here as the instructor spoke them. Code was described, not shown in the captions, so code is not reproduced from the class.

**How to read this document:**
- Sections 1 to 6 are taught content, from the recordings. Section 6 lists setup and troubleshooting.
- Section 7 lists open questions and gaps.
- Section 8 is my addition, labelled as such. It is not from the class.
- Section 9 lists next steps.

---

## 1. Session map: where each topic starts and stops

### 1.1 Recording A (8:30 to 9:30 AM DL class, 1:08:01)

| Timestamp | Topic | Notes |
|---|---|---|
| 00:00 to 06:10 | Opening and attendance | Greetings. Late joiners asked to wait. |
| 06:10 to 06:35 | Class purpose | Last DL class today, then the transition to GenAI. |
| 06:35 to 07:02 | Greetings and attendance | Names read out. |
| 07:02 to 08:17 | Recap of the previous class | Name-based model, a note on word-to-vector, and "one small piece of LSTM work" before GenAI. |
| 08:17 to 09:24 | Lesson plan | Finish LSTM today, then show how LSTM led to LLMs. |
| 09:24 to 09:42 | Drive link | Shared for the class material. |
| 10:15 to 12:34 | LSTM recap and text-to-number history | RNN memory limit, LSTM gates, Bag of Words, TF-IDF, embedding layer. |
| 12:34 to 13:44 | Imports | Pandas, string, train-test split, Tokenizer, pad_sequences, Sequential, Embedding, LSTM, Dense. |
| 13:44 to 15:17 | Dataset | Same spam/ham dataset as the Naive Bayes class. |
| 15:17 to 17:08 | Label encoding and null removal | Spam and ham become 0 and 1. Null rows removed. |
| 17:08 to 17:47 | X and y | Message text is X. Label is y. |
| 17:47 to 18:01 | Train-test split | 80/20. |
| 18:32 to 19:41 | TensorFlow not found | Fix: pip install tensorflow, then restart the kernel. |
| 19:56 to 25:14 | Tokenizer | Vocabulary, word index, frequency, num_words=5000, fit_on_texts on training text. |
| 25:29 to 29:34 | Kernel crashes and Python version | Crashes traced to Python version. Versions 3.13.x reported working. |
| 29:34 to 37:41 | Separate environment and kernel switch | Create a separate environment. Change the notebook kernel. |
| 40:09 to 50:40 | Screen-share and IDE problems | Jupyter, VS Code and Colab troubleshooting one student at a time. |
| 50:40 to 52:50 | Windows command in Jupyter | A Windows command failed in a Python notebook. Remove it. |
| 52:50 to 56:32 | Re-create the environment | Python 3.11 used for one student. Pandas version issues. |
| 56:32 to 61:37 | TensorFlow warnings | Deprecation warnings are not errors. Ignore them if the import works. |
| 61:49 to 62:48 | Pandas install and yellow code | Install a compatible pandas. Yellow-highlighted code in the Drive file for the version fix. |
| 62:48 to 65:33 | Remaining individual issues | Students still stuck. |
| 65:33 to 67:55 | Platform glitch and rejoin | Session ended. Students asked to rejoin through a new link. |

### 1.2 Recording B (9:30 to 12:00 PM GenAI class, 2:33:05)

| Timestamp | Topic | Notes |
|---|---|---|
| 00:02 to 05:19 | Opening, late joiners, install issues | Some students still stuck on installs. |
| 05:19 to 06:00 | Recap and Drive link | LSTM was the blocker; now moving to GenAI. |
| 06:00 to 06:44 | Imports and data steps recap | Data loaded, labels encoded, nulls removed, split done. |
| 06:44 to 08:10 | Tokenization: building the vocabulary | IDs and frequencies. Top 5,000 words. |
| 08:26 to 09:12 | Hold for newer students | DL spill-over explained. |
| 09:12 to 15:48 | Text to sequences and word index | Printing word_index. ID sequences. Frequency. |
| 16:17 to 20:18 | Padding, part 1 | Equal input length, maxlen 50, truncation, zeros. |
| 20:18 to 23:09 | Padding, part 2 | Pre-padding. Train-test ratio. Summary. |
| 23:22 to 24:02 | Model building begins | Sequential model. |
| 24:02 to 27:32 | Embedding layer | input_dim=5000, output_dim=32. Learned vectors. |
| 27:32 to 30:00 | LSTM layer | 32 memory units. Sequential processing. |
| 30:00 to 30:41 | Choosing 32 | Trade-offs of more or fewer units. |
| 30:41 to 31:23 | Dense output layer | One unit, sigmoid, binary spam/ham. |
| 31:23 to 32:16 | Pause for doubts | Hold until the model is complete. |
| 32:16 to 33:44 | Compile | Loss, Adam, accuracy metric. |
| 33:44 to 35:26 | Train and test | Five epochs. Test accuracy 98%. Sample prediction. |
| 35:26 to 44:31 | Doubts: tokenizer vs embedding | IDs are not vectors. Embedding learns vectors. |
| 44:31 to 46:14 | Padding analogy | Why LSTM needs equal lengths. |
| 46:14 to 47:24 | Output dimension choice | 32 is a reasonable default. 64 is possible. |
| 47:24 to 49:15 | Sigmoid threshold and training numbers | 0.5 used as a convention. Accuracy rising over five epochs. |
| 49:15 to 50:16 | Output dimension and evaluation | Accuracy printed after evaluation. |
| 50:16 to 55:39 | More doubts: columns and vocabulary | Tokenizer only sees text. Embedding only sees IDs. |
| 55:59 to 57:04 | Break | About 15 minutes. |
| 57:17 to 60:25 | Padding and mask_zero | Zeros can be masked so the model ignores them. |
| 60:40 to 61:15 | Roadmap | Prompt engineering, LangChain, RAG, multi-modal RAG, agentic AI. |
| 61:27 to 62:14 | Dropout | Optional. A dropout of about 0.2 can be added. |
| 62:30 to 66:14 | Course expectations and why LSTM was shown | Code is not the main goal. Concepts are. |
| 66:14 to 68:11 | Reassurance for late joiners | Recordings to revisit. |
| 68:11 to 73:26 | Students rejoining; late-joiner remarks | Captions show a gap. The session resumes at 73:26. |
| 73:26 to 74:27 | Resume | Roll call. |
| 74:27 to 81:11 | Class operations | Chat for questions. Daily Drive folder. Temp code document. Hours. |
| 81:11 to 81:58 | Session plan | Today: history of GenAI. |
| 81:58 to 90:30 | Model lineage and LSTM limits | Name-based, ANN, RNN, CNN, LSTM. LSTM limits. |
| 90:45 to 95:41 | Attention Is All You Need | 2017 paper. 2014 attention work. Google research authors. |
| 96:21 to 98:10 | Concept flow | Attention, self-attention, MHA, transformer, LLM. |
| 98:10 to 101:49 | Model vs application | GPT-4o mini, Gemini Flash, Sonnet, ChatGPT, Claude, Codex. |
| 101:49 to 102:46 | Training data, release and cutoff dates | Why models have knowledge cutoffs. |
| 102:46 to 104:16 | Connecting the dots | AI → generative AI. The transition chain. |
| 104:16 to 106:30 | Why LSTM and RNN still exist | Small data and sequential processing. |
| 106:30 to 107:30 | LSTM drawbacks, summarised | Slow, context lost, compute, GPU. |
| 107:30 to 118:31 | Attention | Focus on important words. Scores. Interview analogy. QKV deferred. |
| 118:31 to 120:24 | Traditional models treat all words as equal | Memory burden. |
| 120:38 to 123:42 | Attention is largely sequential | Why that is slow. |
| 123:57 to 129:22 | Self-attention | Each word relates to the others in parallel. Analogies. |
| 130:03 to 132:28 | Worked example: "the animal didn't cross the road..." | Resolving "it". |
| 132:40 to 134:55 | Parallel processing and the sequence of concepts | Attention vs self-attention. |
| 134:55 to 136:24 | Data size vs computation | Win-win. |
| 136:37 to 138:21 | Tomorrow's plan | MHA, transformer architecture brief, QKV brief. |
| 138:35 to 141:41 | Course roadmap and prompt engineering | Next week prompt engineering. Stable diffusion, RAG, LangChain, evaluation, Hugging Face, low-code. |
| 141:41 to 144:52 | Tools and budget | No building an LLM from scratch. OpenAI API key. Budget guidance. |
| 144:52 to 145:31 | Drive link unchanged | Same link for this course. |
| 145:31 to 149:16 | Q&A on enterprise tools and free tiers | Free versions used in class. Mistral API question. |
| 149:16 to 150:22 | Tools in class | Jupyter, Colab, VS Code. |
| 150:22 to 152:29 | Python version and kernel issues | Deprecation vs error. Restart kernel. |
| 152:29 to 152:57 | Close | Upload of material to Drive. |

### 1.3 Joint timeline (how the lab was split across the two recordings)

- Recording A ends the setup and the tokenizer explanation.
- Recording B continues from text-to-sequences, then padding, then the model layers, compile, training, and test accuracy.
- In short, the complete LSTM spam classifier is split across the two recordings. Neither one alone covers the whole lab.

---

## 2. Recording A: detailed content by topic

### 2.1 Where this class sits in the course (06:10 to 09:24)
- This was described as the last DL class. The GenAI section starts after it.
- The instructor said the DL material was spilling over from the previous week. A personal commitment had delayed the last session.
- Students who missed the intro were told to watch earlier recordings.
- The plan for this class was to finish LSTM with code first, then show what led to LLMs. The instructor said it is important to see the reason before jumping to LLMs.

### 2.2 Recap of LSTM and text representation (10:15 to 12:34)
- **Why LSTM came:** RNNs had limited memory. LSTM added a gate structure: a forget gate, and a remember or input gate. The gates decide what to keep.
- **Text history, as taught:**
  1. Bag of Words: counts word presence and frequency.
  2. TF-IDF: adds weighting, so words that are more informative get more weight. The instructor said TF-IDF was often used with DL models.
  3. Neural networks take numbers, not raw text, so text must be converted first.
- **Embedding layer:** the instructor described it as part of the LSTM model that converts text into vectors. The same conversion job as Bag of Words, TF-IDF or Word2Vec.

### 2.3 Imports (12:34 to 13:44)
- Pandas and string for data handling.
- train_test_split for the split.
- Tokenizer and pad_sequences, which were described as new.
- Sequential for the model, and Embedding, LSTM and Dense as the model layers.
- The instructor said the imports would be explained at the point of use.

### 2.4 Dataset and preprocessing (13:44 to 18:01)
- Dataset: the spam/ham file from the Naive Bayes class. Students were told to save it in the same folder.
- Label encoding: spam and ham become 0 and 1.
- Null values are removed.
- X is the message text and y is the label.
- Train-test split: 80/20.
- The instructor said the earlier Naive Bayes preprocessing steps were basic Python that students should already know.

### 2.5 TensorFlow import problem (18:32 to 19:41)
- Error: module not found for TensorFlow.
- Fix given: `pip install tensorflow`, then restart the Jupyter kernel.
- Students were asked to report any TensorFlow issue.

### 2.6 Tokenizer (19:56 to 25:14)
- Tokenizer created with num_words=5000. It keeps the top 5,000 most frequent words.
- fit_on_texts learns the vocabulary from the training text. The instructor said it does not convert text at this step. It builds the dictionary.
- **Word index:** each word gets an integer ID.
- **Frequency:** a count of how often each word appears.
- Worked example from the class: "free call now win cash prize". Each new word is given the next ID. A repeated word such as "prize" or "cash" gets its count increased.
- The instructor said frequency details need not be memorised (repeated in Recording B, 15:22). Focus on what the tokenizer is for.
- The instructor said fit_on_texts is passed the training split, not the full dataset. The sequence conversion is in Recording B.

### 2.7 Kernel crashes and Python version (25:29 to 29:34)
- Kernel crashed when TensorFlow was imported in some students' environments.
- The instructor suggested the Python version was the cause.
- Version 3.13.x was reported as working for at least two students. Version 3.11 was tried later for one student.
- The instructor said a separate environment is a better practice than a shared base environment.

### 2.8 Separate environment and kernel switch (29:34 to 37:41)
- Install the packages in the new environment.
- After the install, switch the notebook kernel to the new environment. The kernel selector is at the top of the notebook.
- Open a new notebook in the new kernel. Do not keep running the old notebook.
- Remove stale files and restart Jupyter if needed.

### 2.9 Screen-share, IDE and Colab issues (40:09 to 50:40)
- Some students had screen-share problems. Attendee screen sharing was blocked by the host settings. The instructor gave access.
- VS Code terminal and Jupyter gave different results for different students.
- For one Colab user, the instructor sent a separate step list: restart the runtime, then import TensorFlow.
- The instructor said the same commands can behave differently depending on the machine.

### 2.10 Windows command in a notebook (50:40 to 52:50)
- One command failed with "command not found". It was a Windows command-line tool (captioned as "Wingit").
- The instructor said it is not Python and will not work in a notebook. Remove that line and use the Python or pip commands.

### 2.11 Environment rebuild, Python 3.11, pandas (52:50 to 56:32)
- One student's rebuild used Python 3.11.
- Pandas errors appeared for some students. The instructor said the newest pandas also worked for some.
- The instructor said downgrading is not mandatory. Each system is different.
- The instructor asked students to find out which Python version TensorFlow is using on their machine.

### 2.12 Warnings and pandas (56:32 to 62:48)
- Deprecation warnings are not errors. If the import works, ignore them.
- Errors are shown in red. Warnings are not (repeated in Recording B, 151:35).
- Pandas install was given as a fix for a version mismatch.
- The yellow-highlighted code in the Drive file was described as the fix for students with Python-version problems.

### 2.13 Remaining students and the platform glitch (62:48 to 67:55)
- A few students were still stuck on installation.
- At about 65 minutes the platform link failed. The instructor ended the session and asked students to rejoin through a new link on the dashboard.
- The recording ends at 67:55, before the LSTM model was built.

---

## 3. Recording B: detailed content by topic

### 3.1 Opening and install issues (00:02 to 06:00)
- Students who were still stuck with installs were told the instructor would check one-on-one later, or on Monday.
- The LSTM lab was described as the blocker before moving to GenAI.
- Students were reminded to save the Drive link.

### 3.2 Tokenization: building the vocabulary (06:44 to 08:10)
- The tokenizer reads the training text and builds a vocabulary.
- Each word gets an ID and a frequency.
- The instructor said the vocabulary is limited to the top 5,000 frequent words. Stop words and unwanted words are filtered out.
- Restated: the step learns the dictionary. It does not yet convert sentences.

### 3.3 Text to sequences and the word index (09:12 to 15:48)
- After the dictionary is built, the next step converts sentences into sequences of IDs.
- Example: "I want cash prize" becomes a sequence of numbers. The raw words are no longer used by the model.
- The instructor printed `word_index` to show the mapping. For example, "I" was shown as 1 and "to" as 2.
- The instructor's example: "I will call" was converted to a sequence of IDs. "Will" was shown as 30 and "call" as 19 in the example spoken aloud.
- The sequences are built for both the training and test text.
- The instructor said students need not worry about exactly how IDs are computed. The important point is that each word becomes an integer.

### 3.4 Padding (16:17 to 23:09)
- LSTM expects every input sequence to have the same length.
- The instructor used `maxlen` of 50. Sequences shorter than 50 are padded with zeros. Sequences longer than 50 are truncated.
- Padding was described as pre-padding: zeros are added at the start, so the real tokens stay at the end.
- The "50" refers to tokens, not characters. A token is usually a word.
- Example from the class: a sequence of 5 tokens in a 50-length input gets 45 zeros in front.
- The instructor said the maximum length depends on the dataset. There is no fixed rule.
- The train-test ratio is up to the practitioner. The instructor said training should usually be larger than testing.

### 3.5 Model building: sequential model and layers (20:32 to 31:23)

**Sequential.** The model is built as a stack of layers, one after the other.

**Embedding layer (24:02 to 27:32).**
- Input: the integer word IDs from the tokenizer.
- Output: a dense vector for each word.
- Settings described: `input_dim` equals the vocabulary size (5000 here). `output_dim` equals the vector length (32 here).
- The 32 numbers per word are learned during training. Words with similar use should end up with similar vectors.
- The instructor described this as a step beyond Word2Vec, because the vectors are learned inside the model.

**LSTM layer (27:59 to 30:00).**
- LSTM(32): 32 memory units.
- Reads the sequence step by step, word by word.
- The instructor said more units mean more learning capacity, but also more computation and a risk of overfitting. 32 was described as a balanced default for this demo.
- Students were told 64 or 128 are possible.

**Dense output layer (30:41 to 31:23).**
- Dense(1) with sigmoid activation.
- One output between 0 and 1, which fits binary classification (spam or ham).

**Dropout (61:27 to 62:14).** Optional. A dropout of about 0.2 can be added after the LSTM. It randomly drops some connections during training to reduce overfitting. The instructor said it is optional.

### 3.6 Compile, train and test (32:16 to 35:26)
- **Compile:** a binary cross-entropy style loss, the Adam optimiser, and accuracy as the metric. The instructor said the loss and optimiser were covered in the earlier ML/DL classes.
- **Train:** five epochs. The instructor read training accuracy rising from about 89.7% toward 99.5% across the epochs. The loss fell from about 0.31 to about 0.189 as he read it.
- **Test:** test accuracy of about 98%. The instructor called this very good.
- **Sample prediction:** the message "Congratulations. You won a cash prize." was classified as spam.
- The instructor said students should test with more messages.

### 3.7 Doubts: tokenizer vs embedding (35:26 to 44:31)
- **Tokenizer** gives each word an ID. The ID is a label, not a meaning. The number 130 does not mean anything about "I".
- **Embedding** takes the integer and returns a vector of 32 numbers. The vector is learned during training, so the model can build meaning.
- The instructor's analogy: three students have ID numbers. The IDs are only labels. The embedding adds 32 features to each student, such as skills and background.
- The embedding layer receives the IDs, not the words. It does not know the word "Ravi". It receives one ID and returns a 32-number vector.
- The instructor said tokenizer and embedding are two steps: first the words become IDs, then the IDs become vectors.

### 3.8 Doubts: padding analogy (44:31 to 46:14)
- Padding is needed because the LSTM cannot accept inputs of different lengths. It will throw an error.
- The instructor's analogy: a class photo where students of different heights stand on stools or kneel so they look the same height. Padding is the same idea for sequences.

### 3.9 Output dimension and threshold (46:14 to 49:15)
- Output dimension of 32 is a choice. 64 is allowed. More dimensions mean more problems and slower training.
- The sigmoid output is a probability. The instructor used 0.5 as the cut-off for spam. He said students may choose another threshold.
- The probability score is shown as a prediction value.

### 3.10 Columns, vocabulary and the embedding input (50:16 to 55:39)
- The tokenizer does not care about columns. It only builds the vocabulary from the text.
- If the dataset has more columns, the model still receives only the word IDs. It cannot tell which column a word came from unless the design handles that.
- The output dimension is the length of the vector for each word.

### 3.11 Break (55:59 to 57:04)
- About 15 minutes.

### 3.12 Padding and mask_zero (57:17 to 60:25)
- Worked example: "win and cash", with IDs 4 and 5, padded to length 5 as 0 0 0 4 5.
- The zeros would be turned into vectors, which wastes computation. The zeros can be masked with `mask_zero=True`, so the model ignores them.
- The instructor said this is one option. Another is to keep the zeros but accept the cost.

### 3.13 Roadmap for the GenAI section (60:40 to 61:15)
- Next topics, as listed: prompt engineering, LangChain, RAG (including multi-modal RAG), then agentic AI.
- Also listed: image, audio and video models, Stable Diffusion, evaluation metrics, Hugging Face, low-code and no-code platforms.
- Vector databases and graph RAG were said to be part of the RAG section.
- LangGraph was said to be part of agentic AI.
- The instructor said the course would run about three months on weekends and some weekdays. The schedule was described as weekdays 8:00 to 10:30 and, from the next day, 8:30.

### 3.14 Why LSTM was shown (62:30 to 66:14)
- The instructor said nobody writes LSTM code today for production. Current GPT, Claude and Gemini models are far larger.
- The point was to show the chain: bag of words, TF-IDF, Word2Vec, embedding, sequences.
- The embedding step is the bridge to the vector work in LLMs.

### 3.15 Class operations (74:27 to 81:11)
- Questions go in the chat. The Q&A panel is not read.
- Each class day has a Drive folder with a Word file called "temp code". The code for that day is pasted line by line.
- New or long code is explained in full. Repeated code is only named.
- A rough line-by-line Word document is uploaded after each session.
- Doubts are handled at the end, or grouped by topic.
- Sessions were described as two hours long, with the last half hour used for doubts.

### 3.16 Model lineage: from ML to LLM (81:58 to 90:30)
- The instructor's three stages: basic language models (ML), distributed language models (DL), and large language models (LLMs).
- Model progression named: name-based model, ANN, RNN, CNN (mainly image processing), LSTM, then attention and transformers.
- RNN drawback: no memory. As data size grew, memory issues appeared.
- LSTM improved memory with gates and a two-memory design (short and long term). It was better than RNN.
- LSTM drawbacks, as listed:
  1. Data size grew, and LSTM struggled to keep context over long texts (an entire book was the example).
  2. Computation and training time grew.
  3. Processing is sequential, word by word. There is no parallel processing.
  4. Long-distance dependencies were hard to keep.
- The instructor said LSTM itself was not the problem. The data growth was.

### 3.17 Attention Is All You Need (90:45 to 95:41)
- Attention was introduced in 2014 by a paper led by a researcher whose name is captioned as "Bandu". The instructor said this author did not prove everything in the paper.
- The 2017 paper "Attention Is All You Need" was from a Google research team. The instructor said it was the turning point.
- The instructor first said 2018, then corrected to 2017.
- The instructor recommended reading the paper when there is time.

### 3.18 Concept chain (96:21 to 98:10)
- Attention, then self-attention, then multi-head attention (MHA), then the transformer architecture, then LLMs.
- The instructor said attention is the concept, self-attention is a development of it, MHA builds on self-attention, and the transformer is the architecture that uses them.
- Transformer architecture would be covered in depth later. For now it was a preview.

### 3.19 Model versus application (98:10 to 101:49)
- ChatGPT, Gemini, Claude, Claude Code and GPT Codex were described as applications or interfaces.
- The models underneath are named differently: GPT-4o mini, GPT-5, Gemini Flash, Claude Sonnet and others.
- Text is converted to numbers before the model sees it. Current models use much richer embeddings than the LSTM lab.
- Every model has a training data set, a release date and a knowledge cutoff.
- The instructor said the first GPT would not know events after its cutoff.

### 3.20 AI, generative AI and the history chain (102:46 to 104:16)
- AI is the broad field. Generative AI is a subset that generates responses, not only finds existing items.
- The chain as stated: ANN, CNN (images), RNN, LSTM, attention, self-attention, transformer, LLM.

### 3.21 Why LSTM and RNN still exist (105:38 to 106:30)
- For smaller data or cases that need strict sequential processing, RNNs and LSTMs are still used, though less often.
- The instructor said new models are built on top of earlier learning, not from scratch. The analogy: moving up a school class.

### 3.22 LSTM drawbacks, summarised (106:30 to 107:30)
- Slower as data grows.
- Long-text context is lost.
- Compute and GPU needs rise.
- Information loss happens because context is lost.
- Attention was introduced to address these.

### 3.23 Attention (107:30 to 118:31)
- **Core idea:** focus on the important words instead of remembering everything.
- **Interview analogy:** after reading three long books over six months, you revise only the key notes a week before the interview. Attention does the same: it reads everything, then weights the important words.
- **Example:** "The movie was very good." The instructor said "movie" and "good" get high weights. "The" gets low weight. "Very" is medium.
- **Attention scores:** a score per word, used as a weight. The instructor used a 1 to 10 scale as a teaching aid.
- **QKV:** the instructor said Query, Key and Value are used to compute the scores. The math was deferred to a later class. The instructor said QKV is needed to understand attention and transformers.
- **Filtering:** words such as "the", "and" and "was" get low importance and are effectively removed from attention.
- **Trade-off:** attention costs more computation. It does not need to hold as much in memory, so longer texts can be read.
- The instructor said TF-IDF gives a similar kind of weighting, but attention is more advanced because it is computed in context.

### 3.24 Traditional models treat all words as equal (119:02 to 120:24)
- Traditional models were described as putting everything into memory.
- Attention reduces the memory burden by keeping only what matters.
- The instructor said this halves or reduces the memory issue, and it also fixes the long-context loss.

### 3.25 Attention is still sequential (120:38 to 123:42)
- The instructor said attention, as first used, is largely sequential.
- Sequential processing is slow and needs more GPU and cost.
- The problem with attention was processing speed, not accuracy.

### 3.26 Self-attention (123:57 to 129:22)
- **Idea:** every word looks at itself and at the other words to work out its relationship with them.
- **Parallel processing:** all words are processed together. This is faster than word by word.
- **Analogy 1:** a student who sets their own rank by comparing with classmates, like a GPA or CGPA, instead of waiting for a teacher to rank them.
- **Analogy 2:** attention is like a teacher deciding the ranking. Self-attention is like each word deciding its own rank among the others.
- **Definition given:** self-attention is a mechanism that lets each word decide which other words in the sentence matter for understanding itself.
- QKV was described again as the calculation behind self-attention.

### 3.27 Worked example: "the animal didn't cross the road because it was tired" (130:03 to 132:28)
- The question: what does "it" refer to?
- Self-attention scores the candidate words. "Animal" is about 90% relevant to "it". "Road" is about 50 to 60% relevant, so it is unlikely.
- The answer is "animal".
- Self-attention is described as the word deciding its own answer from the other words, with no third party.

### 3.28 Parallel processing and speed (132:40 to 134:55)
- Self-attention is parallel and therefore faster.
- Long input, such as a 15-line question, does not need to be read word by word.
- The instructor said attention alone can give the right answer in this example. The difference is speed.
- The instructor summarised the chain: attention is largely sequential. Self-attention is parallel. Multi-head attention is to be covered the next day.

### 3.29 Data size and computation (134:55 to 136:24)
- Processing time is reduced with parallel processing. Data growth still increases computation.
- The instructor called this a win-win: faster, but computation still depends on the data size.

### 3.30 Plan for the next sessions (136:37 to 141:41)
- Next session: multi-head attention (MHA), a brief on the transformer architecture, its history, and a brief on QKV.
- Transformer architecture would be covered in depth later.
- Prompt engineering starts the following week.
- Then: LangChain, RAG (single and multi-modal), evaluation metrics, Stable Diffusion and image, audio and video models, Hugging Face, low-code platforms, and agentic AI with LangGraph.
- The instructor said some days would be lighter, with low-code tools.

### 3.31 Tools and budget (141:41 to 145:31)
- Students will not build an LLM from scratch. The course uses hosted APIs such as OpenAI or Gemini.
- Students were asked to buy an OpenAI API key with about $10 of credit. The instructor said this is about 1,200 rupees for the whole course.
- A credit card is preferred. A debit card may work if it is internationally enabled. UPI does not work for this purpose.
- The instructor said the usage depends on how many tokens the student uses.
- The same Drive link is used for the course.

### 3.32 Q&A on enterprise tooling and free tiers (145:31 to 149:16)
- The instructor said the course uses free versions where possible. Paid versions are for the workplace.
- Tools covered are the ones used in production, as far as possible.
- Students who use other APIs, such as Mistral, must be able to adapt the code, because each provider's code differs.
- The instructor said the logic is the same, but the calls differ.

### 3.33 Tools in class and closing (149:16 to 152:57)
- Jupyter will be the main tool. Colab and VS Code will also be used.
- Python version is the most common cause of the TensorFlow errors.
- Deprecation messages are not errors.
- A float-object error in one student's notebook was traced to a missed encoding step. The fix was to restart the kernel and run the cells in order.
- The instructor promised to resolve remaining issues the next day.

---

## 4. Concept chain across both recordings

1. **Text representation:** Bag of Words, then TF-IDF, then Word2Vec, then the embedding layer. Models need numbers.
2. **Tokenizer:** builds a vocabulary of the top 5,000 words. Gives each word an ID and a frequency.
3. **Text to sequences:** converts sentences into lists of IDs using the vocabulary.
4. **Padding:** makes every sequence the same length (maxlen 50, zeros added in front, long sequences cut).
5. **Embedding:** turns each ID into a 32-number vector learned during training.
6. **LSTM:** reads the padded sequence step by step, using 32 memory units.
7. **Dense with sigmoid:** outputs a probability between 0 and 1 for spam or ham.
8. **Compile, train, test:** binary loss, Adam, accuracy. Five epochs. Test accuracy about 98%.
9. **RNN and LSTM limits:** sequential, memory-bound, context lost on long texts.
10. **Attention:** weights words by importance, using scores derived from Q, K and V.
11. **Self-attention:** each word relates itself to all other words in parallel.
12. **Multi-head attention:** covered in the next session.
13. **Transformer:** the architecture built on attention. Covered in depth later.
14. **LLMs:** large models, trained on large data, with release dates and cutoffs. Used through APIs.

---

## 5. Key taught points for interviews

- Tokenizer gives IDs. Embedding gives vectors. They are different steps.
- Padding is needed because the LSTM expects equal-length inputs. Long inputs are truncated.
- LSTM was not the problem. Data size grew, and sequential processing could not keep up.
- Attention focuses on important words using scores (weights).
- Self-attention is parallel. Attention, as first used, is largely sequential.
- QKV is the mechanism behind the scores. Learn it before the transformer.
- Transformer is the architecture. Self-attention is the concept. LLMs are models built on the transformer.
- Models are not applications. ChatGPT is an app. GPT is a model.
- Every model has a training cutoff. Newer events are not known to it.
- BERT and GPT are both transformer-based. The instructor named them as examples of transformer models, and said details come in a later session.

---

## 6. Setup and troubleshooting log (both recordings)

| Issue | Where | Cause as explained | Fix given |
|---|---|---|---|
| TensorFlow not found | A 18:32 | Not installed in the active kernel | pip install tensorflow, restart kernel |
| Kernel crashes on TensorFlow import | A 25:29 | Python version not compatible | Use a supported Python version (3.13.x reported working); separate environment |
| Kernel not switching | A 33:55 to 37:07 | Notebook still on old kernel | Select the new kernel from the top bar; open a new notebook |
| Windows command fails in notebook | A 50:40 | Windows command-line tool | Remove and use pip or Python commands |
| Pandas version error | A 56:01, 61:49 | Incompatible pandas | Install a compatible version |
| TensorFlow import warnings | A 57:31, 61:37 | Deprecation warnings | Ignore if the import works; red text means error |
| Colab runtime issues | A 43:55 | Old runtime state | Restart runtime, then import TensorFlow |
| Screen-share problems | A 40:09 | Host settings | Re-share, rejoin |
| Platform link glitch | A 65:45; B 66:12 | Platform issue | Rejoin through the new dashboard link |
| Float object in a tokenizer step | B 151:50 | Missed encoding step | Restart kernel, run cells in order |

---

## 7. Open questions and gaps

- **Dates:** confirm whether the two recordings are 25 Sep or 26 Sep. The LMS list and the player titles differ.
- **Drive folder:** the "temp code" Word file for the day is not readable. It holds the pasted code. It should be read once the browser is signed in to Google.
- **Code:** the class described the code but the captions do not contain it. The notebook in Drive is needed for exact lines.
- **Model compile and fit details:** the loss name was not captured cleanly. It should be confirmed in the notebook.
- **Threshold:** the instructor used 0.5 as the cut-off. The chosen threshold should be recorded.
- **QKV:** deferred to a later class. The full formula is not in these two recordings.
- **Transformer architecture:** deferred to a later session. Encoder and decoder details are not covered here.
- **Next session:** multi-head attention, the transformer brief, and QKV basics. Notes not yet written.

---

## 8. AI Solution Architect perspective (my addition, not taught in class)

**Note:** This section is my addition. It is not from the class. It turns the taught content into architecture points for the goal role.

### 8.1 Why the chain matters
- Each step in this lab maps to a design decision a solution architect makes: vocabulary size, input length, embedding dimension, model type, and evaluation.
- The move from LSTM to attention to transformers explains why current systems default to transformer-based models. It also explains where older models are still a good choice, such as small data and strict cost limits.

### 8.2 Decision framework (extended from the class)

| Option | Use when | Trade-offs |
|---|---|---|
| TF-IDF with a linear or Naive Bayes model | Strong baseline, small data, low cost | No word order or context |
| Embedding and LSTM (this lab) | Custom model, moderate data, no hosted model allowed | Training and tuning; sequential, slower |
| Fine-tuned encoder model (BERT-style) | Classification or search with labelled data | GPU cost, MLOps overhead |
| Hosted decoder LLM with prompting | Generation, assistants, fast start | Per-call cost, latency, privacy review, vendor dependency |
| RAG on a hosted LLM | Answers grounded in company or recent data | Retrieval quality, indexing, evaluation |

Rule of thumb: start with a simple baseline and measure. Move up only when the measured gap justifies the cost.

### 8.3 Preprocessing as an artifact
- The tokenizer's vocabulary is part of the model. Save it with the model. A different tokenizer at serving time is a common production failure.
- Fit the tokenizer on training data only, after the split. Fitting on all data leaks test information.
- Decide what happens to unseen words at inference. Use an out-of-vocabulary token.
- Choose maxlen with memory, latency and truncation in mind. Truncation silently drops data.
- Keep the padding side and value identical in training and serving.

### 8.4 Model settings as design choices
- `input_dim` must match the tokenizer vocabulary size. A mismatch is a common bug.
- `output_dim` (embedding size) and LSTM units trade capacity for compute. Pick them from a measured validation curve, not by default.
- Dropout and early stopping are standard controls against overfitting. The class mentioned dropout only briefly.
- Sigmoid with a 0.5 threshold is a convention. The threshold should be set from business cost, not habit.

### 8.5 Evaluation beyond accuracy
- Accuracy can hide poor performance on imbalanced data. Spam is often imbalanced. Report precision, recall, F1 and a confusion matrix.
- Weigh false positives (legitimate mail marked as spam) against false negatives (spam reaching the inbox). The threshold should follow that cost.
- A 98% test accuracy is a useful number only with the class balance and the baseline alongside it.
- Keep a held-out test set that is never used for tuning.

### 8.6 Reproducibility and environment
- Session problems were mostly environment problems: Python version, package versions, kernel selection, and Colab versus local.
- Pin Python and package versions in a requirements file or environment file. Use one environment per project.
- Record the working Python version. The class showed that "works for one student" is not enough.
- Package the model, tokenizer and environment together for deployment.

### 8.7 LLM risk controls (from the taught drawbacks)
- **Hallucination:** grounding (RAG), citations, confidence checks, human review for high-risk answers.
- **Knowledge cutoff:** retrieval for recent data. Tell users the model's knowledge limit.
- **Privacy:** check what data is sent to a hosted API. Apply redaction and data-retention terms.
- **Cost:** API usage is metered. Track tokens per request and set limits.
- **Vendor dependency:** the class said code differs by provider. Abstract the provider behind an internal interface.

### 8.8 Suggested study exercises
1. Rebuild the spam classifier three ways: Naive Bayes, this LSTM, and a hosted model with a prompt. Compare accuracy, precision, recall, cost and latency.
2. Write a one-page decision record for when to use each option in section 8.2.
3. Add a validation split and early stopping to the LSTM. Plot the curves.
4. Add mask_zero and compare training time and accuracy with and without it.
5. After the RAG and LangChain sessions, build a small RAG prototype and measure answer grounding.

---

## 9. Next steps

- Confirm the dates for the two recordings (25 Sep or 26 Sep).
- Sign in to Google in the built-in browser, then read the "temp code" Word file for the day and the rough line-by-line document.
- Read the notebook for exact code lines: model compile, fit and evaluate.
- Write the next session notes once the multi-head attention class is recorded.
