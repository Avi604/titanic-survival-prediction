# Titanic Survival Prediction

This project builds a machine learning model to predict whether a passenger survived the Titanic disaster based on passenger information such as age, gender, class, and fare.

The goal of this project was to practice the complete machine learning workflow: cleaning data, exploring patterns, building models, and evaluating their performance.

**Dataset**

The dataset comes from the Kaggle Titanic competition and contains passenger details such as:
Passenger class
Age
Gender
Fare
Family members aboard
Port of embarkation

Target variable:
Survived
0 → did not survive
1 → survived

**What I Did**

1. Data Cleaning

Removed the Cabin column because it had too many missing values
Filled missing Age values using the median
Filled missing Embarked values using the most frequent value

2. Exploratory Data Analysis

Used visualizations to understand survival patterns. Some observations:
Female passengers had much higher survival rates
First-class passengers were more likely to survive
Most passengers were between 20–40 years old

3. Feature Engineering

Created additional useful features such as:
FamilySize
IsAlone

4. Model Training

Trained two machine learning models:
Logistic Regression
Random Forest

5. Model Evaluation

Evaluated the models using accuracy, confusion matrix, and classification report.
Results
Model	Accuracy
Logistic Regression	~0.78
Random Forest	~0.77

Logistic Regression performed slightly better on this dataset.