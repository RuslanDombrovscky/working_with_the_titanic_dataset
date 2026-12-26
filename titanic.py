import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report)

#Загрузка датасета
df = pd.read_csv('titanic.csv')   # train.csv с Kaggle
print(df.shape)                    # (891, 12)
df.head()

#Подсчет пропущенных значений
df.isnull().sum()                                  # сколько NaN в каждом столбце
(df.isnull().sum() / len(df) * 100).round(1)       # и в процентах

#Анализ выживаемости по полу и классу
df.groupby('sex')['survived'].mean()
df.groupby('pclass')['survived'].mean()
pd.pivot_table(df, values='survived', index='sex', columns='pclass')

#Разбитие данных на проценты
X = df[['sex', 'age', 'fare']].copy()      # признаки: пол, возраст, цена билета
y = df['survived']                          # целевая переменная

X['sex'] = X['sex'].map({'male': 0, 'female': 1})     # кодируем пол числом
X['age'] = X['age'].fillna(X['age'].median())         # заполняем пропуски медианой

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y) # stratify — сохраняем долю выживших
print(X_train.shape, X_test.shape)   # (712, 3) (179, 3)

#Постраение модели дерева решений
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

#Метрики и построение матрицы ошибок
print('Accuracy: ', accuracy_score(y_test, y_pred))
print('Precision:', precision_score(y_test, y_pred))
print('Recall:   ', recall_score(y_test, y_pred))
print('F1-score: ', f1_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))