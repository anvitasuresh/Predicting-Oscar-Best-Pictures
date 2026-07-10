# Predicting Oscar Best Picture Winners

Can you predict which film will win Best Picture from its nominee pool? This project builds and evaluates classification models on historical Oscar data, testing which features — number of nominations, IMDB rating, Rotten Tomatoes score, release month, genre — are the strongest predictors of winning.

**Course:** COGS 108 — Data Science in Practice, UC San Diego

---

## Research Question

> Which variables best predict whether an Oscar-nominated film will win Best Picture, and can we build a classifier that outperforms random chance?

**Hypothesis:** Number of Oscar nominations across all categories will be the strongest predictor of winning Best Picture.

---

## Data

Two datasets merged on movie title:

| Dataset | Source | Size | Key Variables |
|---|---|---|---|
| **Academy Awards Nominees & Winners** (1927–present) | [DataHub](https://datahub.io/rufuspollock/oscars-nominees-and-winners) | 11,058 rows | year, category, nominee, winner status |
| **Oscar Best Picture Movies** | [Kaggle](https://www.kaggle.com/datasets/martinmraz07/oscar-movies) | 571 rows | genres, studio, release date, IMDB rating, Rotten Tomatoes rating, runtime |

**Processing:** Filtered to years ≥ 1962, merged on title, created binary target variable (1 = winner, 0 = nominee), dropped low-signal features. The merged dataset is heavily class-imbalanced — many nominees, very few winners each year — which required balancing before classification.

---

## Methods

### Exploratory Analysis
- Genre distribution among winners vs. nominees
- Release month patterns (winners skew heavily toward Nov–Dec)
- Correlation matrix across numeric features
- Nomination count distributions by outcome

### Classification
- **Logistic Regression** — predicts winner/nominee from individual and combined features
- **80/20 train-test split**
- **Dataset balancing** via downsampling the majority class (nominees) to address the severe class imbalance
- Evaluated with accuracy, confusion matrix, and qualitative error analysis

---

## Results

| Feature(s) | Test Accuracy |
|---|---|
| Number of nominations | **79%** |
| IMDB rating | 54% |
| Release month | 39% |
| Nominations + IMDB (balanced) | 75% |

**The hypothesis was confirmed.** Number of Oscar nominations across all categories is by far the strongest single predictor. Films that receive many nominations (across acting, directing, writing, technical categories) are disproportionately likely to win Best Picture.

IMDB rating showed weak predictive power — audience scores alone don't predict Academy votes. Release month was the weakest predictor, though winners are concentrated in late-year releases.

Balancing the dataset improved the combined model's recall for winners (fewer false negatives), at the cost of some overall accuracy.

---

## Key Findings

- **Drama is the dominant winner genre** — comedies, action, and horror films rarely win
- **November–December releases dominate** the winner pool; summer blockbusters rarely convert nominations to wins
- **Nomination count outperforms all other signals** — a film nominated in 10+ categories is far more likely to win than one nominated in 3, regardless of ratings
- The confusion matrix showed the model is more prone to **false negatives** (missing actual winners) than false positives — winning is rare enough that the model is conservative

---

## Project Structure

```
Predicting-Oscar-Best-Pictures/
├── ProjectProposal_Group101_FA23.ipynb   # research question and plan
├── DataCheckpoint_Group101_FA23.ipynb    # data collection and cleaning
├── EDACheckpoint_Group101_FA23.ipynb     # exploratory data analysis
├── FinalProject_Group101_FA23.ipynb      # full analysis and models
├── data_csv.csv                          # merged cleaned dataset
└── oscars_df.csv                         # raw Oscar nominees/winners data
```

---

## Tech Stack

Python · pandas · scikit-learn · matplotlib · seaborn
