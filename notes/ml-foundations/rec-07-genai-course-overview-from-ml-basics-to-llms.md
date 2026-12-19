# Recording 7: GenAI Course Overview, From ML Basics to LLMs

**Source:** LMS recording "7- GenAI_Course_Overview_From_ML_Basics_to_LLMs" (Video), length 3:40:08. Transcript read from the LMS. Drive date not confirmed in this note.
**Track:** ML Foundations (not part of the GenAI track).
**Coverage:** Transcript read 00:00 to about 210:00 (the closing logistics and career Q&A from 210:00 to 220:00 were skimmed only).

---

## 1. Where AI, ML, DL and GenAI sit

Artificial intelligence is the broadest term. Machine learning is a subset of AI, deep learning is a subset of ML, and generative AI is a class of models that sits within deep learning. LLMs and agentic AI sit inside generative AI.

```mermaid
graph TD
    AI["Artificial Intelligence"] --> ML["Machine Learning"]
    ML --> DL["Deep Learning (neural networks)"]
    DL --> GEN["Generative AI"]
    GEN --> LLM["Large Language Models"]
    LLM --> AG["Agentic AI"]
```

AI has two broad families. Rule-based AI encodes an explicit formula or rule. Machine-learning-based AI learns a behaviour from data, and its rules are not written by hand. Neural networks are a further family inside the learning-based approach, built from weighted connections that loosely mimic neurons.

**Correction or clarification:** The lesson introduced a rule-based example with x and y values 2, 3, 4, 5 mapping to 4, 6, 8, 10 and asked whether the rule is x² or 2x. The data fits y = 2x (2→4, 3→6, 4→8, 5→10). x² would give 4, 9, 16, 25. The lesson's answer of "2x" is right; the question's framing of x² as the alternative is a distractor.

---

## 2. Data: labelled and unlabelled

Labelled data attaches a target or tag to every item, for example a photo marked "cat" or "not cat", or a review marked positive, negative or neutral. Labelling gives higher accuracy and more reliable models, but it needs careful and often costly human review.

Unlabelled data has no tags. The model finds patterns and groups on its own. This suits very large datasets where manual labelling is impractical. The trade-off is that accuracy is usually lower than with well-labelled data.

**Correction or clarification:** During the supervised example the lesson called the input columns (such as square feet) "tags" or "labels". They are features, which are inputs. The label is the target the model must predict (here, the price).

---

## 3. Supervised learning

Supervised learning trains a model on labelled examples of inputs and correct outputs. The model learns the relationship between input and output, and then predicts the output for unseen data. Every supervised problem is either regression or classification.

```mermaid
flowchart LR
    D["Labelled data: inputs + correct output"] --> T["Training: learn input→output relationship"]
    T --> M["Trained model"]
    N["Unseen input"] --> M
    M --> P["Predicted output"]
```

A house-price example makes the idea concrete. Price rises as square footage rises, so a model fitted to points such as 1,000 sq ft at 50 lakh and 2,000 sq ft at 60 lakh can estimate roughly 70 lakh for 3,000 sq ft. Real prices depend on many features, including location, builder, amenities and floor, so the model learns a relationship over several inputs.

### Regression

A regression model predicts a continuous numerical value, such as a house price, rainfall in millimetres, or temperature. The output is a single number, not a range.

### Classification

A classification model predicts a category.
- **Binary** classification has two classes, such as rain or no rain, or spam or ham.
- **Multi-class** classification has more than two classes, such as a one-to-five-star rating.

**Clarification:** The model's internal maths can use a regression equation even when the output is a class. Logistic regression is a classifier because its output is a category. The output type decides regression versus classification.

---

## 4. Unsupervised learning

Unsupervised learning works on unlabelled data. The model finds structure by itself, typically through grouping (clustering), finding unusual points (outliers), or finding relationships between items.

```mermaid
flowchart LR
    U["Unlabelled data"] --> A["Algorithm finds similarity and structure"]
    A --> G["Groups / clusters / unusual points"]
```

**Clustering** groups similar data points. A height example shows this: with no labels, a model given heights might form ranges such as short, medium and tall. A health example groups regions into low, medium and high outbreak levels by case count.

**Association rules** find items that occur together. Market basket analysis is the usual example: bread is often bought with butter, so a shop can suggest one when a customer picks the other.

---

## 5. Reinforcement learning

Reinforcement learning is trial and error. An agent takes actions in an environment and receives rewards or penalties. It adjusts its behaviour to maximise reward over time. The lesson used a game level as the illustration: each failed attempt teaches the agent something until it clears the level.

**Clarification:** Thumbs-up and thumbs-down feedback on chatbot answers is a separate technique called reinforcement learning from human feedback (RLHF). It is related but not the same as the general trial-and-error definition above.

---

## 6. Recommendation systems

A recommendation system suggests items a user is likely to want. Common styles are:
- **Collaborative (user-based):** users with similar behaviour get similar suggestions, such as "customers who bought this also bought that".
- **Content-based:** suggestions are based on the attributes of items a user already engaged with, such as the genre of films watched.
- **Hybrid:** a mix of both.
- **Popularity-based:** the most-liked or most-bought items are promoted.

The lesson said a recommender is "mostly unsupervised" because platforms cannot label every interaction. It also noted that a recommender can be built with supervised classification (will this user like this item: yes or no) or with regression (predicted rating), so the learning type depends on how the problem is framed.

**Clarification:** A recommender is an application, not a learning type. It can be solved with supervised, unsupervised or reinforcement methods.

---

## 7. Generative AI

Generative AI is a class of models that take an input and create new content. Output types include text, images, audio, video and code. The input and output can be any combination of these, for example image plus text in, video out.

Typical categories:
- Text to text (large language models such as GPT, Gemini, Llama, Claude)
- Text to image
- Text to speech and speech to text
- Text to video
- Image to text

**App versus model:** ChatGPT is an application. The GPT model family runs underneath it. The same split applies to other products: an application sits on top of one or more models.

**Clarification:** The lesson said ML developers' coding work has fallen to about 10% because of AI code generation. This is an opinion on the market, not a measured fact, and it should not be quoted as one.

---

## 8. Why learn ML before GenAI

Generative AI sits on top of machine learning and deep learning; it does not replace them. Classification, regression and clustering are still used in production. A GenAI model can produce code or a first draft, but the engineer still needs the foundations to check, debug and adapt it.

Blind use of generated code is risky. Company data should not be pasted into a public chatbot. Systems built on a model such as GPT run on private data inside the organisation, with safeguards (guardrails). This is the role the course is building toward.

---

## 9. Machine learning life cycle

The lifecycle has six stages. Data preparation receives the most attention, because the preprocessing of data often matters more than the model.

```mermaid
flowchart LR
    A["1. Business understanding and data collection"] --> B["2. Exploratory data analysis (EDA)"]
    B --> C["3. Data preparation (cleaning, noise removal, adjustments)"]
    C --> D["4. Build model"]
    D --> E["5. Evaluate model"]
    E --> F["6. Deploy"]
    E -.->|"poor results"| C
```

The loop from evaluation back to preparation is the normal case in practice, not an exception.

---

## 10. Course structure, as stated in this session

The planned broader topics were:
1. ML and DL basics, including supervised, unsupervised and reinforcement learning, then neural networks.
2. Transformers and the attention mechanism.
3. Prompt engineering with the OpenAI and Gemini APIs.
4. LangChain.
5. Graph RAG and multimodal RAG.
6. Azure deployment.
7. Evaluation metrics and fine-tuning.
8. Stable Diffusion.
9. Agentic AI and MCP, plus no-code and low-code tools.

Python was stated to be finished and was not repeated. Each ML concept was to be followed by one short code example, and the coding would be about 50/50 with no-code tools.

**Gaps (⚠️ GAP): topics named in this session that were not taught in it**
- Linear regression, decision trees and random forests were named as coming, with no derivation or code in this recording.
- K-means and hierarchical clustering were named but not taught.
- Claude Code was raised by a learner, and the instructor said she would check whether it is in the course. No answer is recorded in this recording.
- MLOps was asked about; the instructor said she would confirm. Not confirmed here.
- Effort estimation and project risk management were ruled out of scope, and a GenAI-specific risk topic (guardrails) was said to be covered later.
- Project sessions were said to be scheduled separately.

---

## 11. Self-test (answer key follows)

1. What is the relationship between AI, ML, DL and GenAI?
2. What is the difference between labelled and unlabelled data, and what is the cost of each?
3. A model predicts 3,000 sq ft will cost 70 lakh. Is this regression or classification, and why?
4. Give one example each of clustering and association rules.
5. What makes reinforcement learning different from supervised learning?
6. Why is ChatGPT not the same thing as a GPT model?
7. Why does the ML lifecycle loop back from evaluation to data preparation?

**Answer key**
1. AI is the broadest field. ML is a subset of AI, DL is a subset of ML, and GenAI is a class of deep-learning models within that.
2. Labelled data has a correct answer attached to each item, giving better accuracy but needing costly review. Unlabelled data has no answers, so it scales to large sets at the cost of lower accuracy.
3. Regression, because the output is a continuous number (a price).
4. Clustering: grouping customers by behaviour. Association: bread bought with butter.
5. Reinforcement learning learns from rewards and penalties through trial and error. Supervised learning learns from labelled correct answers.
6. ChatGPT is an application; the GPT model runs underneath it.
7. Evaluation often shows the data or the model needs more preparation, so the cycle repeats.

---

## 12. Coverage checklist

- [x] AI, ML, DL, GenAI hierarchy
- [x] Rule-based versus learning-based AI
- [x] Labelled and unlabelled data
- [x] Supervised learning, regression, binary and multi-class classification
- [x] Unsupervised learning, clustering, association rules
- [x] Reinforcement learning
- [x] Recommendation system types
- [x] Generative AI categories and app versus model
- [x] Why ML is still needed before GenAI
- [x] ML lifecycle
- [x] Course outline
- [ ] Logistics and career Q&A (210:00 to 220:00), skimmed only
- [ ] ⚠️ GAP items listed in section 10
