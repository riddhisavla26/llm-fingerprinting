# LLM Fingerprinting: Who Wrote This Text?

Identifying which of 18 large language models wrote a short passage (40 to 250 words), using the Kaggle competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm). The project is a study in authorship attribution: which stylistic habits give a model away, and how far can they take a classifier?

**Result at a glance**

| Measure | Score | Chance |
|---|---|---|
| Public leaderboard (submitted model) | 0.328 | 0.056 |
| Local cross-validation (same model) | 0.368 | 0.056 |
| Lab-level (6 labs) cross-validation | 0.578 | 0.167 |

Metric: balanced accuracy over 18 classes. About half of the model's mistakes (51%) stay inside the correct lab, so it recognises a lab's style far better than the exact version.

## Problem

- 2,699 training passages written for 150 prompts, by 18 models from 6 labs (OpenAI, Google, Anthropic, Qwen, ZAI, Moonshot AI).
- Test passages come from prompts that never appear in training, so topic words cannot be relied on.
- The competition warns against length shortcuts, and in this data the average length per model is similar anyway (about 100 to 124 words).

## Validation

All results below use **5-fold GroupKFold on `prompt_id`**, so every passage of a prompt stays in the same fold. A random split would let the model learn topics from training passages and inflate the score. Changing to StratifiedGroupKFold moved scores by less than 0.007, so the numbers do not depend on how the folds were drawn.

## Approach

The submitted model is a class-balanced linear SVM on two kinds of features:

1. **Character n-gram TF-IDF** (1 to 4 characters, case kept), which picks up punctuation, spelling and capitalisation habits.
2. **14 handcrafted style features**, such as curly versus straight apostrophes, em-dash, colon and semicolon rates, comma density, average word and sentence length, and type-token ratio. Raw length features were excluded on purpose.

## Results (local cross-validation)

| Model | Balanced accuracy |
|---|---|
| Word TF-IDF (1 to 2 grams) | 0.262 |
| Character TF-IDF | 0.326 |
| Word + character TF-IDF | 0.326 |
| Style features only (random forest) | 0.236 |
| **Character TF-IDF + style features (submitted)** | **0.368** |
| Fine-tuned DistilRoBERTa alone | 0.263 |
| SVM + DistilRoBERTa blend (30% / 70%) | 0.385 |

The transformer is weaker alone, but the two models disagree on 71% of passages, which is why blending them helps. The blend is not part of the submitted notebook.

### Which features matter (ablation)

Removing one feature group at a time from the final model:

| Setup | Balanced accuracy |
|---|---|
| All features | 0.368 |
| Minus formatting | 0.368 |
| Minus lexical statistics | 0.363 |
| Minus quotes and dashes | 0.353 |
| Minus punctuation | 0.351 |

- Quote, dash and punctuation habits carry most of the useful signal (about 1.5 points each).
- Formatting features add nothing, because the passages are plain paragraphs. Newlines, lists and blank lines are zero in almost every passage, so 11 of the 25 features I built were nearly always zero. Dropping them left the score unchanged at 0.368.
- Random-forest feature importance ranked word-length and type-token ratio highest, which the ablation contradicts. Impurity-based importance favours continuous features, so I trust the ablation.

![Style profile per model](figures/style_profile.png)

The heatmap shows each model's average style, standardised. For example, GPT models use curly apostrophes more, Claude and GLM models use straight ones, and Gemini models rarely use em dashes.

### Where it succeeds and fails

- Easiest: `gemini-3.1-pro-preview` (recall about 0.82), `gpt-6-astra` (0.69), `claude-opus-5` (0.64).
- Hardest: `claude-fable-5` (0.10), `glm-5.3-flash` (0.15), `glm-5.3` (0.16), `gpt-5.6-sol` (0.17).
- Most confusion is between sibling versions: the Gemini 3.6, 3.7 and 3.8 Flash models, the GPT-5.6 variants, and the two GLM-5.3 models.

![Confusion matrix](figures/confusion_matrix.png)

## Experiment: exploiting dataset structure (reported separately)

In the training data every prompt is answered by each model about once. So within a group of passages answering the same prompt, no two should share a model. I tested enforcing that with an assignment step.

| Setup | Balanced accuracy |
|---|---|
| SVM + DistilRoBERTa blend | 0.385 |
| Same, matching within groups of the **true** prompt IDs (upper bound) | 0.489 |
| Same, matching within **recovered** topic clusters (K=150, purity 0.98) | 0.486 |
| SVM alone, recovered clusters | 0.444 |

Clusters were recovered from text only (word TF-IDF, SVD, k-means), so it does not need the prompt IDs. The result is fairly stable to the cluster count (K=100: 0.442, K=200: 0.479).

**Caveat:** this uses how the dataset is built, not better style recognition. The gain is measured on training data where the one-answer-per-model-per-prompt structure holds exactly. Whether it transfers to the hidden test set is not verified, so it is not part of the headline numbers above.

## Limitations

- Short text carries little evidence: em dashes appear in only 39% of passages and curly apostrophes in 21%.
- Versions from the same lab are hard to separate.
- The public leaderboard score (0.328) is lower than local cross-validation (0.368). That is expected with unseen prompts and a different mix of models, but it means local numbers are a little optimistic.
- The transformer was a single run with a community-uploaded `distilroberta-base` checkpoint from Kaggle Models and a small number of epochs; I did not tune it.

## Repository contents

```
notebooks/
  01_data_exploration.ipynb   data checks, class balance, length, style comparisons
  02_baseline.ipynb           word / character TF-IDF baselines, confusion analysis, lab-level accuracy
  03_style_features.ipynb     style features, ablation, final model
  04_transformer_model.ipynb  DistilRoBERTa fine-tuning and blending (run on a Kaggle GPU)
  05_final_submission.ipynb   the notebook submitted to the competition
figures/
requirements.txt
```

## Running it

1. `pip install -r requirements.txt`
2. Download `train.csv`, `test.csv` and `sample_submission.parquet` from the [competition page](https://www.kaggle.com/competitions/name-that-llm) and put them in a `data/` folder. The data is **not** included in this repository, and the competition rules do not allow redistributing it.
3. Update `DATA_PATH` at the top of each notebook, then run notebooks 01 to 03 in order. Notebooks 04 and 05 were run on Kaggle (04 needs a GPU and a DistilRoBERTa model added as an input; 05 runs offline).

## Demo app

A small Streamlit app that takes a pasted paragraph and shows the closest lab and top 3 models.

![Demo](figures/demo1.png)
![Demo](figures/demo2.png)

    cd app
    python train_model.py     # trains on data/train.csv and saves model.joblib
    streamlit run app.py

