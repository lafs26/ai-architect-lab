# Study Guide: 25 Sep 2026 Learnbay GenAI Recordings (LSTM Lab to Attention)

**Course:** LearnBay / Learnvista GenAI, instructor Swapna. LMS module LB_GenAI_4thjuly_WKND_MR_26.

**Sources.** Two recordings, read from their full transcripts. The first is the 8:30–9:30 class, titled "GenAI DL" (1h 8m). It covers the end of the deep-learning module and the start of the LSTM spam-classifier lab. The second is the 9:30–12:00 class, titled "GenAI" (2h 33m). It finishes the lab and then introduces attention, self-attention and the transformer. The LMS lists both under 25 Sep; the player titles say 26 Sep. The matching Drive folders are "26th sep -LSTM" and "26thsep - GENAI INTRO" (also "27th sep - GENAI INTRO-2" for the next class). Their contents need a Google sign-in, so this guide is built from the transcripts only.

**How to read this.** Prose explains what was taught. Anything marked **[Added]** is my extension, to make the concept interview-ready. It is not from the class. Transcript captions are auto-generated, so a few names and numbers are garbled; the guide gives the meaning, not the garbled text.

---

## Part 1: The Bridge From Deep Learning to Language Models

The class opened by placing the lab in context. The instructor described three stages of language modelling: basic statistical models built on machine learning, deep-learning models such as RNNs and LSTMs, and today's large language models. The sequence of model families taught was the name-based model, the ANN, the RNN, the CNN, and then the LSTM. The CNN was described as mainly an image tool, so it sits to the side of the text lineage. The purpose of the lab was not to write LSTM code for production, which the instructor said nobody does today against current GPT, Claude or Gemini models. The purpose was to make the vector-based representation of text concrete before moving on.

**[Added]** The three stages map roughly to bag-of-words and TF-IDF with linear models, sequence models with learned embeddings, and transformer-based pretrained models. Knowing this chain lets you answer "why did the field move to transformers" with a concrete argument rather than a slogan.

## Part 2: Text Representation, From Bag of Words to Embeddings

The lesson began with the constraint that every model, from a Naive Bayes classifier to an LSTM, needs numbers rather than raw text. The instructor walked through the history: bag of words counts whether words appear and how often, TF-IDF adds a weight that rises for words frequent in one document but rare across the corpus, and Word2Vec, covered in the previous session, learns dense vectors from context. The LSTM adds one more step inside the network itself, an embedding layer. The class framed this as the same job done by the earlier methods, but learned end to end during training instead of computed beforehand.

**[Added]** The key distinction for interviews is between sparse and dense representations. Bag-of-words and TF-IDF vectors are sparse, with one dimension per vocabulary word, and they ignore word order. Word2Vec and embedding layers produce dense vectors, usually tens to thousands of dimensions, where similar words land near each other. Embeddings learned inside a task model adapt to that task; pretrained embeddings carry general meaning but may need adaptation.

## Part 3: The Spam Dataset and Preprocessing

The dataset was the spam/ham message set used in the Naive Bayes class, so students could compare the two approaches on the same data. Preprocessing followed the familiar steps. The label was encoded as numbers, with spam as 1 and ham as 0, so the output could be a probability. Rows with null values were removed. The message text became the input X and the label became the target y. The data was then split 80/20 into training and test sets. The instructor stressed that the split comes before the tokenizer is fitted, so the vocabulary learns only from training data. The class also noted that the proportion is a choice, with training usually the larger part.

**[Added]** Fitting any preprocessing step on the full dataset leaks information from the test set into the model. Keep the order strict: split first, then fit the tokenizer, the scaler or the encoder on training data only, then transform both sets with the fitted object.

## Part 4: The Tokenizer and Building a Vocabulary

The tokenizer was created with a vocabulary limit of 5,000 words. The instructor explained that fitting the tokenizer on the training text does not convert anything at that stage. It builds a dictionary: each distinct word receives an integer ID, and the tokenizer keeps a count of how often each word appears. Because the limit is 5,000, only the most frequent words are kept, and rarer words are dropped. Stop words, which add little meaning, were described as candidates to ignore. The instructor explained the worked example of the phrase "free call now win cash prize", where each new word gets the next ID and a repeated word increases its frequency. The instructor said the exact counting details are not something to memorise for this lab. The important idea is that the vocabulary is a finite list, and anything outside it has no ID.

**[Added]** Real systems use subword tokenizers, not whole-word vocabularies. Byte-pair encoding and WordPiece split rare words into smaller pieces, so the vocabulary stays fixed in size while unseen words can still be represented. This is how modern LLMs avoid the unknown-word problem the 5,000-word cap creates. In production, the tokenizer is part of the model: a model trained with one vocabulary cannot be served with another.

## Part 5: Text to Sequences

After the vocabulary exists, the second step converts each sentence into a list of IDs. The instructor showed the word index, where "I" maps to a small number and "to" to another, and he demonstrated converting "I will call" into the list of IDs for those three words. The raw text is no longer what the model sees; the model sees the integer sequence. The same mapping is applied to the training and test texts, using the vocabulary learned from training. The instructor reminded students that the model cannot read the word "Ravi" or "cash" directly; it reads the number assigned to that word.

## Part 6: Padding

The LSTM layer requires every input sequence to have the same length, because it processes a batch as a fixed-shape tensor. Sentences differ in length, so the code fixes a maximum length, which the instructor set to 50 tokens. Shorter sequences are padded with zeros, and longer sequences are truncated. The instructor described pre-padding, where the zeros are added at the front and the real tokens sit at the end. He stressed that the 50 refers to tokens, which are usually words, not characters. He also gave a concrete example: a five-token sentence in a fifty-slot input gets forty-five leading zeros. The choice of maximum length depends on the dataset. Padding does not carry meaning; it is only a way to make the shapes match.

**[Added]** Two consequences matter in practice. First, truncation silently discards information, so measure how many messages exceed the limit before choosing it. Second, the zeros are a real input unless masked. The instructor raised masking later (see Part 9). Pre-padding is often preferred for recurrent models because the last positions, where the model's final state is read, then hold real tokens.

## Part 7: The Model: Sequential, Embedding, LSTM and Dense

The model is built with Sequential, which stacks layers one after another. The first layer is the Embedding. It takes the integer IDs and returns a vector per word. The instructor set the input dimension to 5,000, which must match the vocabulary size, and the output dimension to 32, which is the length of each word's vector. The values in those vectors are not fixed; they are learned during training, so the model shapes each word's representation to help it predict spam or ham. The instructor said this is a step beyond Word2Vec because the vectors are trained for the task rather than computed separately.

The LSTM layer comes next, with 32 units. The instructor described it as reading the padded sequence one word at a time, keeping a memory that is updated at each step and carrying the relationships it learns across the sentence. The gates, which he recalled from the previous class, decide what to forget and what to write into memory. The number 32 was framed as a balance: more units give more capacity but more computation and a higher risk of overfitting, and fewer units may underfit. The instructor said 64 or 128 are valid choices, and that 32 was chosen to keep the demo fast.

The last layer is a Dense layer with a single output and a sigmoid activation. A sigmoid squashes the output into a value between 0 and 1, which the instructor treated as the probability of spam. He described the classification rule as a threshold, using 0.5 as the default cut-off: above 0.5 is spam, below is ham. He said the threshold can be raised or lowered depending on how much perfection is needed.

**[Added]** The LSTM's gates work as follows. The forget gate decides how much of the previous memory to keep, the input gate decides how much of the new word to write, and the output gate decides how much of the memory to expose. Each gate is a sigmoid applied to a learned combination of the current input and the previous hidden state. The cell state is a separate memory path that can carry information across many steps with little distortion, which is why LSTMs handle longer dependencies better than plain RNNs. Dropout can be added after the LSTM to randomly switch off connections during training, which reduces overfitting. The instructor mentioned a dropout of about 0.2 as an option.

## Part 8: Compile, Train and Test

The model is compiled with a binary cross-entropy loss, which is the standard loss for a two-class problem with a sigmoid output. It uses the Adam optimiser, a version of gradient descent that adapts the learning rate for each parameter. Accuracy is the reported metric. The instructor said the loss and optimiser were covered in the earlier machine-learning and deep-learning classes, so he did not revisit them in depth.

Training ran for five epochs. Each epoch is one full pass over the training data, with weights updated after batches. The instructor read out training accuracy rising from about 89.7% in the first epoch to about 99.5% by the last, while the loss fell. The test accuracy came out at about 98%. He then fed in new messages, including "Congratulations. You won a cash prize.", and the model labelled it spam.

**[Added]** A 98% accuracy is not enough to report on its own. Spam is usually imbalanced, so a model that always answers ham could score high. Report precision (of the messages flagged as spam, how many really were), recall (of the real spam, how much was caught), F1, and a confusion matrix. Choose the threshold by the relative cost of a false positive, a legitimate message sent to spam, against a false negative, spam reaching the inbox. Also watch for a gap between training and test accuracy, which signals overfitting.

## Part 9: Doubts Raised in Class

Several questions came up, and the instructor answered them in turn. The clearest concerned the difference between the tokenizer and the embedding. The tokenizer assigns an arbitrary ID to each word; the number carries no meaning, just as a student ID does not describe the student. The embedding takes that ID and returns a 32-number vector, learned during training, that represents the word's role in the task. The embedding receives only IDs, never words.

On padding, the instructor used the analogy of a class photo in which children of different heights stand on stools or kneel so they look the same height. Padding does the same job for sequences of different lengths.

On the output dimension, the instructor said 32 is a default that can be changed, and the number is not derived from the data. A student asked whether the model learns from every column; the answer was that the tokenizer only sees the text column, so extra columns do not change the vocabulary. The model learns only from the word IDs it receives.

On masking, the instructor worked the example of "win and cash" with IDs 4 and 5 padded to length five, giving 0 0 0 4 5. Without masking, the model treats the three zeros as real tokens and spends computation on them. Setting mask_zero to true tells the layers to ignore those positions. He presented masking as an option to weigh rather than a requirement.

## Part 10: Common Setup Problems and Their Fixes

Much of the first recording was spent on the environment, and it is worth knowing for real projects. TensorFlow was not found in some kernels, fixed by installing it and restarting the kernel. Kernels crashed on import, traced to Python version: 3.13.x worked for some students, and 3.11 was used by another. The instructor recommended a separate environment per course, not the shared base environment. After installing packages, students had to switch the notebook kernel to the new environment and open a fresh notebook. A Windows command-line tool, shown as "Wingit" in the captions, failed in a notebook and had to be removed. Pandas version mismatches were fixed by installing a compatible version. TensorFlow warnings are deprecation notices, not errors; red text is the error. Colab users were told to restart the runtime before importing TensorFlow. A float-object error in one tokenizer step was traced to a skipped preprocessing cell, fixed by restarting the kernel and running cells in order.

**[Added]** These issues are the everyday form of reproducibility. Record the Python and package versions that work, pin them in a requirements file, and use one environment per project. "It works on my machine" is the most common failure in team settings.

## Part 11: Attention

The second recording opened the core of the course. The instructor framed the problem: LSTMs read text sequentially, so they slow down as texts grow, they lose context over long inputs, and they need more computation as data increases. He stressed that the LSTM was not the failure; the failure came from data size growing faster than sequential processing could handle.

Attention addresses this by letting the model focus on the important words rather than trying to remember everything. The instructor's analogy was revising for an interview: after reading three long books, you do not reread them all the night before; you go back to your key notes. Attention reads the whole input, then assigns each word a score or weight that says how much it matters to the current task. For the sentence "The movie was very good", the instructor showed "movie" and "good" with high weights, "the" with a low weight, and "very" in the middle. Words such as "the", "and" and "was" carry little information and receive low weight.

The instructor noted that TF-IDF also weights words, but attention computes its weights from context: the same word can get a different weight in a different sentence. He said the mathematics behind the scores is called Query, Key and Value, and that he would explain it in a later class, once students had the concept. The full expansion was given as query, key, value.

**[Added]** The standard formulation is scaled dot-product attention: the scores are a dot product of the query with each key, divided by the square root of the key dimension, passed through a softmax so the weights sum to one, and then used to take a weighted sum of the values. Dividing by the square root of the dimension keeps the dot products from growing large, which would push the softmax into regions with tiny gradients. The softmax turns raw scores into a probability distribution over the words.

## Part 12: Self-Attention and Parallel Processing

The next step was self-attention, which the instructor described as the key innovation. In self-attention, every word looks at every other word in the same sentence, including itself, to decide how they relate. The important change is that this happens in parallel: all the words are processed together rather than one after another. The instructor said plain attention, as first used on top of recurrent models, was still largely sequential, so it inherited the speed problem. Self-attention removed that bottleneck.

He offered two analogies. In the first, a student works out their rank by comparing with classmates, like a GPA, instead of waiting for a teacher to assign the rank. In the second, attention is a teacher deciding which students are good, while self-attention is each student deciding their position relative to the rest of the class. The point in both is the same: the word derives its meaning from its relationship with the other words.

The worked example was the sentence "The animal didn't cross the road because it was tired." The question is what "it" refers to. Self-attention scores the candidates. The instructor gave "animal" a high relevance, around 90%, and "road" a much lower one, roughly 50 to 60%, so the model resolves "it" to "animal". He noted that plain attention can reach the same answer, but self-attention does so in parallel, which is much faster on long inputs, such as a question of fifteen lines.

**[Added]** In a decoder-only LLM, self-attention is masked so a word can attend only to earlier words. That is what makes next-token generation possible. Encoders such as BERT use bidirectional self-attention, where every word sees the whole sentence. Cross-attention, which lets a decoder attend to an encoder's output, is the mechanism of the original machine-translation transformer and is also used in multimodal models.

## Part 13: Multi-Head Attention and the Transformer

The instructor said multi-head attention would be the subject of the next session, and he gave only the framing. Multi-head attention runs several self-attention operations in parallel, each with its own query, key and value projections, so that different heads can capture different relationships, such as grammar, position or meaning. Their outputs are concatenated and projected back to the model dimension.

The transformer is the architecture that puts self-attention to use. The instructor described it as an encoder, which builds representations of the input, and a decoder, which generates the output. He stressed the distinction he wanted students to hold onto: the transformer is the architecture, self-attention is the concept, and large language models are trained transformers. He said positional encoding and the internal layers would be covered in depth later, because the architecture is too heavy to start with.

**[Added]** A transformer block is self-attention followed by a position-wise feed-forward network, with residual connections and layer normalisation around each. Positional encoding is needed because self-attention on its own ignores word order; the model would treat "dog bites man" and "man bites dog" identically without it. Learned or sinusoidal positional encodings are added to the embeddings to supply order.

## Part 14: From Attention to BERT, GPT and LLMs

The history traced by the instructor ran from the 2014 attention work, whose lead author is captioned as "Bandu", to the 2017 paper "Attention Is All You Need" from a Google research team. The instructor first said 2018 and corrected himself to 2017. He called the 2017 paper the turning point, because it showed attention could replace recurrence entirely.

Two transformer families were named. BERT, from Google, is encoder-based and suits understanding tasks such as classification, sentiment and search. GPT, from OpenAI, is decoder-based and suits generation, such as writing and conversation. The full forms were given as Bidirectional Encoder Representations from Transformers and Generative Pre-trained Transformer. The instructor separated models from applications: ChatGPT and Claude are applications, while GPT and Claude models such as Sonnet are the underlying models. Every model has a training cutoff, so it does not know events after its training data ends.

**[Added]** The main training regimes are pretraining, where the model learns general language from very large text by predicting the next token in decoders or masked tokens in encoders, and fine-tuning, where a pretrained model is adapted to a narrower task with labelled data. Instruction tuning and reinforcement learning from human feedback then shape a base model into an assistant. Most engineering work uses a pretrained model through an API, prompting, retrieval, or fine-tuning, rather than training from scratch, which the instructor also said is not practical for this course.

## Part 15: What an LLM Does and Where It Fails

The instructor described an LLM as a model trained on very large text, whose core mechanism is next-token prediction. Text is split into tokens, and the model estimates which token is most likely to come next given the context. He used the example of "I like to drink ___ every evening", where coffee, tea and milk are candidates, and the context ranks them. Generation is repeated prediction.

He listed the main drawbacks. Models hallucinate, producing fluent answers that are wrong. They have guardrails, but users can find ways around them. Anything typed into a hosted service should be treated as potentially exposed. Their knowledge stops at the cutoff. And their answers can miss context or reflect bias in the training data. He said these drawbacks are built in, and that prompting, grounding and guardrails reduce them without removing them.

**[Added]** The usual mitigations are retrieval-augmented generation, which supplies current or private documents at query time and asks for citations; output checks and evaluation sets for factuality; privacy review and redaction before data leaves your environment; and rate and cost controls, since API usage is metered by tokens. Temperature controls randomness in generation: low values give more deterministic output, which is usually what evaluation needs.

## Part 16: Course Direction and Practical Setup

The roadmap given was prompt engineering next, then LangChain, RAG including multi-modal RAG, evaluation metrics, Stable Diffusion and image, audio and video models, Hugging Face, low-code platforms, and agentic AI with LangGraph. The instructor said the coding that matters most for GenAI roles is in RAG and LangChain, while prompt engineering is more about designing prompts. He said low-code tools exist but debugging a production failure still requires understanding the code.

For the practical side, students were asked to buy an OpenAI API key with roughly $10 of credit, which the instructor estimated at about 1,200 rupees for the whole course. Usage is metered by tokens, so the cost depends on use. A credit card is preferred, and a debit card works only if it is internationally enabled; UPI does not work. Free tiers from Gemini were mentioned as alternatives. The instructor said code differs between providers, but the logic is the same, so a student who moves to another API must adapt the calls.

## Part 17: Class Operations

Questions go in the chat rather than the Q&A panel, because the instructor reads the chat. A new Drive folder is created for each class, with a Word document called "temp code" holding the code pasted line by line, and a rough explanatory document is uploaded after each session. The instructor explained only new code in full; repeated code is named and skipped. Weekday sessions run from 8:00 to 10:30, with the final part for questions, and weekend sessions run in the morning. He asked students to revise the recordings rather than expecting full understanding in class.

---

## Part 18: Concept Chain to Remember

Models need numbers, so text goes through a representation step: bag of words, then TF-IDF, then Word2Vec, then learned embeddings. A tokenizer builds a finite vocabulary and maps words to IDs. Padding makes sequences the same length. The LSTM reads the sequence step by step, and its gates decide what to keep. A sigmoid output gives a spam probability. The sequential design became the bottleneck as data grew, leading to attention, which weights words by importance using query, key and value. Self-attention lets every word relate to every other in parallel. Multi-head attention runs several such relations at once. The transformer assembles these into an architecture, and large language models are large transformers trained on large data, used through APIs, prompting and retrieval.

## Part 19: Interview Points

Be ready to explain why LSTMs were replaced. The answer is not that LSTMs were wrong, but that sequential processing and memory limits did not scale with data. Be ready to say what a tokenizer does and what an embedding does, and why they are different. Explain why padding is needed and what truncation costs. Explain attention as weighting by relevance, and self-attention as parallel relation-building. Be able to state that the transformer is the architecture and self-attention the mechanism. Know BERT is for understanding and GPT is for generation. Explain pretraining versus fine-tuning, and the three main LLM risks: hallucination, cutoff and privacy. Finally, be able to discuss evaluation beyond accuracy: precision, recall, F1 and the threshold.

## Part 20: Open Items

Confirm the date: the LMS shows 25 Sep, the player titles 26 Sep. Read the Drive folders "26th sep -LSTM" and "26thsep - GENAI INTRO" once signed in to Google, to add the exact code lines and the instructor's line-by-line notes. The next class covers multi-head attention, positional encoding and QKV in more depth, and those notes are still to be written.
