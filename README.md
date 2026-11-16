# 🚢 Titanic Survival Prediction

Predict whether a Titanic passenger survived from their class, gender, age, family and fare, and find out which factors mattered most.

![Survival rate by gender and class](docs/survival_by_gender_class.png)

## Dataset

712 passengers from the [Kaggle Titanic](https://www.kaggle.com/c/titanic) training data, in a version where names and ticket numbers are anonymised.

| Column | Meaning |
|---|---|
| `Survived` | Target: 0 = did not survive, 1 = survived |
| `Pclass` | Ticket class: 1st, 2nd or 3rd |
| `Sex`, `Age` | Gender and age |
| `SibSp`, `Parch` | Siblings/spouses and parents/children aboard |
| `Fare` | Ticket price |
| `Embarked` | Port of boarding: C = Cherbourg, Q = Queenstown, S = Southampton |

## What I did

1. **Data cleaning:** removed `Cabin` (70% missing), filled missing ages with the median age and the 2 missing ports with the most common one.
2. **Exploratory analysis:** survival rate by gender, class, gender and class together, age, and family size.
3. **Feature engineering:** `FamilySize` and `IsAlone`, and turned gender and port into numbers.
4. **Model comparison:** Logistic Regression (with scaling) and Random Forest, compared with 5-fold cross-validation.
5. **Evaluation:** accuracy, confusion matrix and classification report on a held-out test set.
6. **Prediction:** a `survival_chance()` function that gives the survival chance of any new passenger.

## Results

| Model | Accuracy (5-fold CV) |
|---|---|
| **Logistic Regression** | **79.8% ± 1.4%** |
| Random Forest (max depth 5) | 81.3% ± 2.3% |
| Baseline: always "did not survive" | 61.7% |

Both models beat the baseline by about 20 points. Their difference is smaller than the fold-to-fold spread,
so I chose **Logistic Regression** because it is simpler and its coefficients explain the prediction.
On a held-out test set of 143 passengers it scored **77.6%**.

### Key insights

- **Gender** mattered most: 74% of women survived, but only 19% of men.
- **Class** came next: 97% of 1st-class women survived, but only 13% of 3rd-class men.
- **Age:** young children had a better chance; older passengers had a lower one.
- **Family:** passengers in small families (2–4 people) did best; those alone or in families of 5+ did worse.

![Effect of each feature](docs/feature_effects.png)

### Would you have survived?

| Passenger | Survival chance |
|---|---|
| 20-year-old man, 3rd class, alone | 11% |
| 35-year-old man, 1st class, with wife | 45% |
| 17-year-old woman, 1st class, with parents | 95% |

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/titanic.ipynb
```

## Project structure

```
├── data/train.csv              # passenger data
├── notebooks/titanic.ipynb     # cleaning, analysis, models and predictions
├── docs/                       # charts used in this README
└── requirements.txt
```

## Technologies

Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn
