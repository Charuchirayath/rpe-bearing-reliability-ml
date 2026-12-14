# Bearing Reliability Prediction from Field Data

Predicting whether a rolling bearing functions correctly from manufacturing and field data, and comparing four classification models with a focus on safety-critical errors.

This project was completed as part of the laboratory course **Computer-aided Product Design Methods (RPE)** in the M.Sc. Electromobility (ACES) program at Friedrich-Alexander-Universität Erlangen-Nürnberg, 2026. The workflow follows the **CRISP-DM** process model: business and data understanding, data preparation, modelling and evaluation.

## Key results

| Model | Test accuracy | 5-fold CV accuracy | Faulty bearings predicted as OK |
|---|---|---|---|
| Decision Tree | 0.779 | 0.660 ± 0.091 | 21 of 144 (14.6%) |
| KNN | 0.752 | 0.691 ± 0.099 | 22 of 144 (15.3%) |
| **MLP** | 0.775 | 0.689 ± 0.102 | **12 of 144 (8.3%)** |
| Naive Bayes | 0.756 | 0.700 ± 0.121 | 25 of 144 (17.4%) |

- **The lubricant matters more than the bearing.** Bearing manufacturer A with lubricant manufacturer A is the most reliable combination (96.5% functional, 139 of 144). Every combination using lubricant B stays below 35%.
- **Accuracy alone is misleading here.** The Decision Tree has the highest test accuracy, but the MLP lets through roughly half as many faulty bearings. When a missed failure is the expensive error, the MLP is the better choice.
- **A single split overstates performance.** Five-fold cross-validation gives accuracies of about 0.66 to 0.70, below the 0.75 to 0.78 from the single 80/20 split, and the spread between folds is large. The dataset (1,309 parts) is small enough that the result depends on which parts land in the test set.
- **Batch number carries no usable signal.** There are 929 distinct batch numbers across 1,309 parts, so almost every batch appears once and a model cannot learn anything general from it. It is excluded from the features, together with product ID, supplier (75% missing) and free-text notes.

![Bearing reliability by manufacturer combination](figures/bearing_reliability.png)

![Confusion matrices of the four models](figures/confusion_matrices.png)

## Method

1. **Data understanding.** 1,309 bearings with manufacturer, lubricant, lubricant film height, two contamination counts, price, place of manufacture and a binary label `Function OK` (38.2% functional).
2. **Data preparation.** Non-predictive and mostly empty columns are dropped, categorical columns are label-encoded, and missing numeric values (mainly lubricant film height) are filled with the median.
3. **Modelling.** Decision Tree, k-Nearest Neighbours, Multi-Layer Perceptron and Gaussian Naive Bayes are trained on the same 80/20 split with a fixed random seed, so every model sees identical training and test data and the comparison is fair. All models except the Decision Tree get standardised inputs.
4. **Evaluation.** Test accuracy, confusion matrices, recall on faulty bearings, and 5-fold cross-validation for a more stable estimate.

## Warm-up: California Housing regression

Before the field data, the course introduced regression on the scikit-learn California Housing dataset. `src/california_housing.py` compares a Ridge regression with an MLP regressor and reports RMSE and MAE in dollars and relative to the mean house value.

<p float="left">
  <img src="figures/housing_map.png" width="49%" />
  <img src="figures/ridge_coefficients.png" width="49%" />
</p>

## Repository structure

```
├── data/
│   └── README.md               how to add Field-Data.xlsx
├── figures/                    generated plots
├── results/                    generated CSV tables
└── src/
    ├── common.py               paths and data loading
    ├── explore.py              batch check and reliability per manufacturer combination
    ├── train_models.py         four classifiers, confusion matrices, cross-validation
    └── california_housing.py   warm-up regression
```

## How to run

```bash
pip install -r requirements.txt
python src/explore.py
python src/train_models.py
python src/california_housing.py   # downloads the dataset on first run
```

Exact accuracies can differ slightly between scikit-learn versions (for example, KNN gave 0.760 with an earlier version and 0.752 with 1.9).

## Possible improvements

- Tune hyperparameters with cross-validated grid search instead of using library defaults.
- Use one-hot encoding instead of label encoding, so the models do not read an order into manufacturer names.
- Weight the classes or move the decision threshold to reduce missed failures further.
- Collect more data, or engineer features such as contamination relative to film height.

## Tools

Python, pandas, scikit-learn, matplotlib, seaborn
