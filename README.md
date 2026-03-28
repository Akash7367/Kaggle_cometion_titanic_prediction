# Titanic Survival Prediction

A machine learning project for Kaggle's Titanic: Machine Learning from Disaster competition. The goal is to predict whether a passenger survived the Titanic shipwreck using demographic and travel-related features.

## Results
- Cross-validation accuracy: 83.39%
- Validation accuracy: 82.68%

## Tech Stack
- Python 3
- pandas
- scikit-learn

## Features Used
- Pclass
- Sex
- Age
- SibSp
- Parch
- Fare
- Embarked
- Title
- Deck
- TicketPrefix
- FamilySize
- FarePerPerson
- AgeBand
- FareBand
- FamilyType
- IsAlone
- IsChild
- Mother

## Model
The final solution uses an ensemble learning approach with:
- Logistic Regression
- Random Forest
- Extra Trees

These models are combined with a soft voting classifier to improve prediction stability and overall performance.

## Project Structure
```text
kaggle_titanic/
|- train_titanic.py
|- requirements.txt
|- README.md
|- .gitignore
|- train.csv
|- test.csv
|- submission.csv
```

## Setup
```powershell
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
```

## Run
Place `train.csv` and `test.csv` in the project folder, then run:

```powershell
py train_titanic.py
```

The script trains the model, prints validation metrics, and creates `submission.csv` in Kaggle submission format.

## Output Format
The generated `submission.csv` contains exactly two columns:
- `PassengerId`
- `Survived`

## Kaggle Competition
Competition link: [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)
