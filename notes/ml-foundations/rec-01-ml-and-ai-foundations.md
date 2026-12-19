# Recording 01: ML and AI Foundations (course orientation, life cycle, EDA, supervised and unsupervised learning)

**Course:** Learnbay / Learnvista GenAI. Module 1 (ML and DL basics), taught before the GenAI module.
**LMS title:** 1- ML_and_AI_Foundations (video and PDF).
**Date:** first session of the ML module. The course index gives the date range Jul 4 to Aug 1; confirm the exact date in the LMS.
**Status:** full transcript read (136,847 characters). This is a non-GenAI foundations recording, so it belongs to the ML Foundations book.

> **Legend.** ⚠️ **GAP** marks a topic this lesson introduced but did not finish, or a topic the course will need and did not cover. **Correction or clarification** marks a statement in the lesson that is wrong or needs a qualifier.

---

## 1. Where this module sits

The module has three parts. The first part (about one third of the time) covers the basics of machine learning and deep learning, enough to follow generative AI. The second part covers generative AI (prompting, LLMs, retrieval-augmented generation). The third part covers agentic AI, with frameworks such as LangGraph, AutoGen or CrewAI, and the Model Context Protocol (MCP).

The lesson's point is that the ML and DL section is a vocabulary and intuition course. Full statistics, the detailed ML course and deep learning theory were said to come later. Linear and logistic regression were the only two algorithms the lesson planned to teach in depth.

⚠️ **GAP: statistics.** Probability, hypothesis testing and sampling were raised by students and deferred. The lesson covered mean, median, mode, variance, standard deviation, percentiles and correlation only. Revise probability separately.

---

## 2. What machine learning is

Machine learning is a subset of artificial intelligence in which a program improves its performance on a task with experience, using data, without being explicitly programmed for every rule. In practical terms it is a mathematical function fitted to data so that it can make predictions or decisions on new data.

The lesson gave three reasons machine learning exists. First, data volume has grown too large for people to inspect by hand. Second, better business decisions follow from understanding behaviour in the data. Third, patterns and complex relationships can be found that are not visible by manual analysis.

```mermaid
flowchart TD
    AI[Artificial intelligence] --> ML[Machine learning]
    ML --> DL[Deep learning]
    DL --> GEN[Generative AI and agentic AI]
```

Each layer is built on the one before it. Statistics underpins machine learning, machine learning underpins deep learning, and deep learning underpins the generative and agentic systems covered later.

---

## 3. The machine learning life cycle

A machine learning project starts from a problem statement. The lesson's sequence is shown below. Each step depends on the one before it.

```mermaid
flowchart LR
    P[Problem statement] --> B[Business understanding]
    B --> D[Data collection and engineering]
    D --> C[Basic data preparation]
    C --> E[Exploratory data analysis]
    E --> M[Data preparation for modelling]
    M --> T[Model building]
    T --> V[Evaluation]
    V --> DEP[Deployment]
```

**Business understanding.** Questions such as what, when, where, who, why and how are used to find out the business context. The answers define the KPIs (key performance indicators) that the project must move. A KPI is a metric that measures part of a business or process.

**Data collection.** Data engineers build pipelines that bring data from several sources into a store (a warehouse or a lakehouse) where analysis and modelling can run. Collection involves choosing columns, getting access from vendors or clients, and proving why each column is needed.

**Basic data preparation.** Duplicates and obvious errors are removed so that the data can be explored.

**Exploratory data analysis (EDA).** EDA examines the data to find its structure, its outliers and its relationships before any model is built.

**Data preparation for modelling.** Feature selection, feature engineering, encoding of text categories into numbers, and handling of missing values all belong here. Machine learning algorithms only understand numbers, so a value such as a neighbourhood name must be converted.

**Model building, evaluation and deployment.** A model is trained, tested on held-out data, judged for trustworthiness, and then made available to users. The lesson's analogy: a calculator that gives a wrong answer loses user trust, so evaluation must come before deployment.

⚠️ **GAP: deployment details.** The lesson said deployment is a different discipline and would not be covered in this module. Deployment is covered later in the course (Streamlit, FastAPI and containers).

---

## 4. Vocabulary: variables, rows, columns and fields

A **variable** is any attribute or property of the object under study. In a table, each column is a variable and each row is one observation (also called a record, data point, or sample). Columns, variables and fields refer to the same thing in different disciplines.

This meaning differs from a Python variable. In Python a variable is a reference to a memory location. In statistics a variable is a property being measured.

EDA distinguishes three analysis depths:

| Type | Meaning | Example |
|---|---|---|
| Univariate | one variable | count of males and females in a gender column |
| Bivariate | relationship between two variables | loan status against gender |
| Multivariate | relationships among more than two variables | a correlation matrix across all numeric columns |

---

## 5. Supervised and unsupervised learning

These two families are distinguished by whether the data has a target output (a label).

**Supervised learning** trains on labelled data, where each row has the output to be predicted. The output acts as a supervisor: the model learns the pattern that connects inputs to the known output. Placement prediction from CGPA, extracurricular score and social score is an example, because each training row records whether the person was placed.

**Unsupervised learning** works on data with no output column. The algorithm finds groups or structure by itself. Clustering is the main example. In the lesson, patients were grouped by blood sugar and HbA1c levels without being told who was diabetic. Grouping is also what a family WhatsApp group or a product catalogue does manually.

```mermaid
flowchart TD
    DATA[Dataset] --> Q{Does each row have a known output?}
    Q -->|Yes| S[Supervised learning]
    S --> SC[Classification: output is a category]
    S --> SR[Regression: output is a number]
    Q -->|No| U[Unsupervised learning]
    U --> UC[Clustering: find groups]
```

**Supervised tasks split into two kinds:**
- **Classification** predicts a category, such as loan status yes or no, or spam or not spam.
- **Regression** predicts a continuous number, such as a house price or a loan amount.

The lesson gave a mixed example. A mobile phone company trained a supervised model on purchase records from one region (Shanghai). It applied the model to a second region (India), which gave a list of likely buyers. It then grouped those likely buyers by income, age and phone-use days to design different marketing messages. The first step is supervised and the second is unsupervised.

**Correction or clarification (spam example).** A student asked whether grouping spam into types is supervised. The lesson resolved it this way: classifying an email as spam or not spam is supervised, because each training email has a label. Splitting the spam emails into sub-groups is unsupervised, because no sub-type labels exist. Both can coexist in one project.

---

## 6. Standard EDA workflow (practical part)

The practical example used a loan dataset with 614 rows and 13 columns. The steps below are the ones the lesson ran in Python.

```mermaid
flowchart TD
    L[Load the CSV with pandas] --> S[shape: rows and columns]
    S --> I[info: non-null counts and data types]
    I --> DS[describe: summary statistics for numeric columns]
    DS --> U[Univariate plots: histogram, box plot, count plot]
    U --> BV[Bivariate plots: bar plot, scatter plot]
    BV --> CR[Correlation matrix and heat map]
    CR --> PR[Profiling report for an automatic overview]
```

Key points the lesson made about each step:
- `info()` shows non-null counts. A column with 601 non-null values out of 614 has 13 missing values.
- A **numerical** column supports arithmetic (mean, sum). A **categorical** column does not, even if its values are numbers. Credit history contains only 0 and 1, so it is categorical.
- `describe()` reports count, mean, standard deviation, minimum, the 25th, 50th and 75th percentiles, and maximum.
- A **histogram** shows the shape of a distribution. A **box plot** shows the median, the spread and the outliers. A **count plot** shows the frequency of each category.
- **Class imbalance** in the target column matters. If 80% of rows are "yes", a random sample may train a model that only learns "yes".

---

## 7. Mean, median, mode and outliers

**Mean** is the arithmetic average. It is a balance point of the data, not the middle of the data. Adding one large value pulls the mean towards it.

**Median** is the middle value after sorting. It is the 50th percentile. Adding a very large value does not change it much.

**Mode** is the most frequent value.

An **outlier** is a value that is far from the rest of the data. Outliers may be errors or may be real. They must be investigated before being removed.

Worked example from the lesson. For the set 10, 10, 10, 10 the mean is 10. For the set 10, 10, 10, 10, 100 the sum is 140 and the mean is 140 ÷ 5 = 28. The median stays 10. The mean moved towards the outlier, the median did not.

**Correction or clarification (arithmetic).** The lesson wrote the mean of that second set as "135" and "32.5" while speaking. The correct mean is 28. Use 28 in your notes.

---

## 8. Spread: variance, standard deviation and percentiles

Two data sets can share a mean and median and still look different. The spread shows how far values sit from the centre.

**Variance** is the average of squared deviations from the mean:

variance = (1 / n) × Σ (xᵢ − x̄)²

The square removes the sign (negative and positive deviations would otherwise cancel to zero) and gives more weight to points far from the mean. The cost is units: if x is in kilometres, the variance is in square kilometres, which is hard to interpret.

**Standard deviation** is the square root of the variance. It returns the spread to the original units.

**Percentiles** say what share of the data lies below a value. The 25th percentile has 25% of values below it.

**Interquartile range (IQR)** is the 75th percentile minus the 25th. Outlier rules based on IQR use it (IQR method for outliers in a later session).

⚠️ **GAP: IQR outlier rule.** The lesson named IQR but did not give the outlier fences (1.5 × IQR). Recording 10 covers it.

---

## 9. Correlation

Correlation measures the strength and direction of a linear relationship between two numeric variables. It takes values from −1 to +1.

- **+1** means a perfect positive linear relationship (one rises as the other rises).
- **−1** means a perfect negative linear relationship (one rises as the other falls).
- **0** means no linear relationship.

The lesson's example: distance and time at constant time give a direct (positive) relationship with speed, while speed and time at constant distance give an inverse relationship.

**Correction or clarification (−1 wording).** The lesson said −1 means the variables are "100% opposite". Correlation describes a linear relationship. A value of −1 means the points lie exactly on a downward straight line.

**Rule of thumb used in the lesson.** Two input columns are highly correlated when their correlation is above about 0.6 to 0.7 (in absolute value).

**Why this matters.** Highly correlated input columns carry the same information. A model then cannot separate their effects, and performance can fall. This problem is called multicollinearity. One column is usually dropped.

⚠️ **GAP: multicollinearity method.** The lesson said linear regression would cover this in detail. Revisit it under linear regression.

The lesson's example: applicant income and loan amount had correlation about 0.57, which is a moderate positive relationship. Loan term and credit history were close to zero.

---

## 10. Concept summary

1. ML learns a function from data to make predictions or decisions.
2. The life cycle moves from problem to business understanding, data, EDA, preparation, model, evaluation and deployment.
3. Columns are variables. Rows are observations.
4. Supervised learning uses labels (classification for categories, regression for numbers). Unsupervised learning groups data without labels.
5. Mean is pulled by outliers. Median is not.
6. Variance is in squared units. Standard deviation is in original units.
7. Correlation measures linear relationship, from −1 to +1. Highly correlated inputs hurt model performance.
8. Class imbalance in the target can bias a model.

---

## 11. Self-test

1. Name the stages of the ML life cycle in order.
2. What is the difference between a Python variable and a statistical variable?
3. Why do we use a square in variance, and why do we take the square root for standard deviation?
4. Given 2, 4, 6, 8, 100, which is more affected by the outlier, the mean or the median?
5. Give one supervised and one unsupervised example.
6. What correlation value suggests two input columns are too similar to keep both?

**Answer key**

1. Problem statement, business understanding, data collection, basic preparation, EDA, data preparation for modelling, model building, evaluation, deployment.
2. A Python variable is a name for a memory reference. A statistical variable is an attribute measured on each object.
3. The square removes the sign and penalises distant points. The square root restores the original units.
4. The mean is affected (it moves towards 100). The median stays at 6.
5. Supervised: predicting placement from CGPA. Unsupervised: grouping customers by purchase behaviour.
6. Above about 0.6 to 0.7 in absolute value.

---

## 12. Hands-on exercises

**Exercise 1 (30 minutes): summary statistics.** Load any CSV with pandas. Run `shape`, `info()` and `describe()`. Write one sentence per numeric column saying whether its mean and median differ and why.

**Exercise 2 (30 minutes): one outlier.** Take one numeric column. Plot a histogram and a box plot. Note the outliers and write one reason each could be an error or a real value.

**Exercise 3 (30 minutes): correlation.** Compute the correlation matrix for the numeric columns. List any pair above 0.6 in absolute value.

---

## 13. Coverage checklist

- [x] ML definition and motivation.
- [x] ML life cycle.
- [x] Variables, observations and fields.
- [x] Supervised and unsupervised learning, with the mixed example.
- [x] EDA steps in the practical.
- [x] Mean, median, mode, outliers, variance, standard deviation, percentiles.
- [x] Correlation and multicollinearity.
- [ ] Probability and hypothesis testing (not covered; ⚠️ GAP).
- [ ] IQR outlier fences (⚠️ GAP, see recording 10).
- [ ] Exact session date (confirm in the LMS).
