# CritiCast: predicting Metacritic critic scores from pre-release game metadata

MLME mini-project 2026, Markus Engel Møller

## What this is
A regression model that predicts a video game's Metacritic critic score (0-100) using only information known before release: platform, release year, genre, publisher, developer and age rating. It is an advisory prototype, not a decision-maker.

## Data
- Kaggle dataset "Video Game Sales with Ratings" (Metacritic scores combined with VGChartz sales data): https://www.kaggle.com/datasets/rush4ratio/video-game-sales-with-ratings. Author: [add the author name from the Kaggle page].
- 16,719 games in total, 8,137 with a critic score, 7,983 after dropping games without a release year. Games released 1996-2016.
- The dataset is **not included** in this repository. Download it from Kaggle and place the CSV (`Video_Games_Sales_as_at_22_Dec_2016.csv`) where the notebook expects it.
- **Leakage control:** sales columns, `User_Score`, `User_Count` and `Critic_Count` are post-release information and are excluded. The notebook contains an `assert` that fails if any of them ends up in the feature set.

## Method
- One-hot encoding of categorical features (categories with fewer than 20 games are grouped), standard scaling of the release year.
- Models compared with 5-fold cross-validation on the training set: mean baseline, Ridge, Random Forest, Gradient Boosting (default settings).
- Random Forest tuned with a small grid search (`min_samples_leaf`, `max_features`).
- Fixed random seed (42) throughout.

## Results (mean absolute error in score points, lower is better)
| Evaluation | Baseline | Random Forest | Improvement |
|---|---|---|---|
| Random 80/20 split, test set | 11.42 | 8.90 | 22.0% |
| Split grouped by game name | 10.88 | 9.28 | 14.7% |
| Time split (train up to 2012, test 2013-2016) | 10.67 | 9.23 | 13.5% |

The grouped and time-based splits are the more realistic estimates. Predictions are pulled toward the middle of the score range, so the model cannot reliably identify very bad or very good games.

## How to run
1. Open `CritiCast.ipynb` in Google Colab (or Jupyter).
2. Upload the Kaggle CSV to the session (or put it next to the notebook).
3. Run all cells from top to bottom. The notebook trains the models, evaluates them, and saves the figures and the trained model (`criticast_model.joblib`).

## Limitations
The data covers 1996-2016 and only games that received a critic score, so it favours large publishers and under-represents indie and recent games. Publisher is the most important feature, which reflects publisher bias in the data rather than causes of quality. Critic score distributions may drift on modern releases.

## Credits
Built with scikit-learn, pandas and matplotlib. Dataset as credited above.