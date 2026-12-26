"""ЛР № 6. Загрузка, проверка и подготовка набора Wine."""

# %% Библиотеки для подготовки данных
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_wine
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42


# %% Очистка данных
def load_data():
    data = load_wine(as_frame=True)
    frame = data.frame.replace([np.inf, -np.inf], np.nan)
    print(f"Исходная таблица: {len(frame)} строк, {len(data.feature_names)} признаков.")
    print("Пропусков в признаках:", frame[data.feature_names].isna().sum().sum())
    print("Пропусков в целевой переменной:", frame["target"].isna().sum())
    print("Полных дубликатов:", frame.duplicated().sum())

    frame = frame.dropna(subset=["target"]).drop_duplicates()
    X = frame[data.feature_names].copy()
    y = frame["target"].astype(int)
    print("Категориальных признаков:", X.select_dtypes(exclude="number").shape[1])
    print("После очистки осталось объектов:", len(X))
    return X, y


# %% Разделение с сохранением пропорций классов
def split_data(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )
    assert X_train.index.intersection(X_test.index).empty
    counts = pd.DataFrame({
        "Всего": y.value_counts(),
        "Обучение": y_train.value_counts(),
        "Тест": y_test.value_counts(),
    }).sort_index()
    counts.index.name = "Класс"
    counts.loc["Итого"] = counts.sum()
    print(counts.to_string())
    return X_train, X_test, y_train, y_test


# %% Предобработка внутри каждого разбиения
def make_preprocessor(X_train):
    numbers = X_train.select_dtypes(include="number").columns.tolist()
    categories = X_train.select_dtypes(exclude="number").columns.tolist()
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        [("num", numeric, numbers), ("cat", categorical, categories)],
        verbose_feature_names_out=False,
    )


# %% Отдельная проверка подготовки данных
if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    transformer = make_preprocessor(X_train)
    print("Обучающая матрица:", transformer.fit_transform(X_train).shape)
    print("Тестовая матрица:", transformer.transform(X_test).shape)
