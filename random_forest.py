"""ЛР № 6. Запуск всей работы: python3 random_forest.py."""

from preparation import SEED, load_data, make_preprocessor, split_data

# %% Библиотеки для эксперимента
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

COLORS = ["#206087", "#14816C", "#BD591D"]
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlepad": 12, "font.size": 10,
})


# %% Вывод графиков
def show_plot(fig, name):
    """В ноутбуке показываем график, при запуске скрипта сохраняем PNG."""
    if "__file__" in globals():
        folder = Path(__file__).resolve().parent / "plots"
        folder.mkdir(exist_ok=True)
        fig.savefig(folder / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


# %% Метрики классификации
def evaluate(y_true, prediction):
    options = {"average": "macro", "zero_division": 0}
    return {
        "Accuracy": accuracy_score(y_true, prediction),
        "Precision": precision_score(y_true, prediction, **options),
        "Recall": recall_score(y_true, prediction, **options),
        "F1": f1_score(y_true, prediction, **options),
    }


# %% Матрица ошибок
def draw_matrix(ax, y_true, prediction, title):
    labels = sorted(y_true.unique())
    ConfusionMatrixDisplay.from_predictions(
        y_true, prediction, labels=labels, display_labels=labels,
        ax=ax, cmap="Blues", colorbar=False, values_format="d",
        im_kw={"vmin": 0, "vmax": y_true.value_counts().max()},
    )
    ax.set(title=title, xlabel="Прогноз", ylabel="Истинный класс")
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)


def main():
    # %% Загрузка
    X, y = load_data()
    print(X.iloc[:5, :5].to_string())

    # %% Разделение данных
    X_train, X_test, y_train, y_test = split_data(X, y)

    # %% Описательная статистика
    stats = X_train.describe().T[["min", "mean", "50%", "max", "std"]]
    stats.columns = ["Минимум", "Среднее", "Медиана", "Максимум", "Ст. откл."]
    print(stats.round(3).to_string())

    # %% Распределение классов и двух признаков
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    counts = y_train.value_counts().sort_index()
    bars = axes[0].bar(counts.index, counts, width=0.62, color=COLORS)
    axes[0].bar_label(bars, padding=4)
    axes[0].set(xticks=counts.index, ylim=(0, counts.max() * 1.18),
                title="Обучающая выборка", xlabel="Класс", ylabel="Число образцов")
    for label, color in zip(counts.index, COLORS):
        group = X_train.loc[y_train == label]
        axes[1].scatter(group["alcohol"], group["color_intensity"],
                        color=color, alpha=0.8, s=28, label=f"Класс {label}")
    axes[1].set(title="Разделимость классов", xlabel="Содержание спирта",
                ylabel="Интенсивность цвета")
    axes[1].legend(frameon=False, fontsize=9)
    show_plot(fig, "data")

    # %% Обучение базовой модели
    baseline = Pipeline([
        ("prep", make_preprocessor(X_train)),
        ("rf", RandomForestClassifier(random_state=SEED)),
    ])
    baseline.fit(X_train, y_train)
    pred_base = baseline.predict(X_test)
    print("Деревьев в исходном лесу:", len(baseline["rf"].estimators_))
    print("Первые 10 истинных меток:", y_test.to_numpy()[:10])
    print("Первые 10 прогнозов:     ", pred_base[:10])

    # %% Оценка исходной модели
    base_scores = evaluate(y_test, pred_base)
    print(pd.Series(base_scores).round(4).to_string())
    print(f"Верных прогнозов: {(pred_base == y_test).sum()} из {len(y_test)}")
    fig, ax = plt.subplots(figsize=(4.1, 3.1), layout="constrained")
    draw_matrix(ax, y_test, pred_base, "Исходный случайный лес")
    show_plot(fig, "baseline")

    # %% Настройка параметров
    grid = {
        "rf__n_estimators": [50, 100, 200],
        "rf__max_depth": [3, 5, None],
        "rf__min_samples_leaf": [1, 2],
        "rf__max_features": ["sqrt", 0.5],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = GridSearchCV(
        estimator=baseline, param_grid=grid, scoring="f1_macro",
        cv=cv, refit=True, n_jobs=1, error_score="raise",
    )
    search.fit(X_train, y_train)
    print("Проверено комбинаций:", len(search.cv_results_["params"]))
    for key, value in search.best_params_.items():
        print(key.removeprefix("rf__"), "=", value)
    print(f"Лучшая средняя F1 macro: {search.best_score_:.4f}")

    # %% Сравнение на одних и тех же разбиениях
    results = pd.DataFrame(search.cv_results_)
    params = pd.DataFrame(results["params"].tolist(), dtype=object)
    params.columns = params.columns.str.removeprefix("rf__")
    base_params = {key: baseline.get_params()[key] for key in grid}
    base_row = results.loc[results["params"] == base_params].iloc[0]
    table = params.assign(F1=results["mean_test_score"], SD=results["std_test_score"])
    print(table.nlargest(5, "F1").round(4).to_string(index=False))
    print(f"Средняя F1 исходного леса: {base_row['mean_test_score']:.4f}")
    print(f"Разность средних F1: {search.best_score_ - base_row['mean_test_score']:+.4f}")

    # %% Повторная оценка после автоматического переобучения
    tuned = search.best_estimator_
    pred_tuned = tuned.predict(X_test)
    comparison = pd.DataFrame({
        "Исходная": base_scores,
        "После настройки": evaluate(y_test, pred_tuned),
    }).T
    comparison.loc["Изменение"] = comparison.iloc[1] - comparison.iloc[0]
    print(comparison.round(4).to_string())
    print(f"Верных прогнозов после настройки: {(pred_tuned == y_test).sum()} из {len(y_test)}")

    # %% Сопоставление ошибок
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.4), layout="constrained")
    draw_matrix(axes[0], y_test, pred_base, "Исходная модель")
    draw_matrix(axes[1], y_test, pred_tuned, "После настройки")
    show_plot(fig, "comparison")

    # %% Просмотр ошибочных прогнозов
    check = pd.DataFrame({"Метка": y_test, "До": pred_base, "После": pred_tuned})
    check.index.name = "Образец"
    for label, probability in zip(tuned.classes_, tuned.predict_proba(X_test).T):
        check[f"P(класс {label})"] = probability
    errors = check[(check["Метка"] != check["До"]) | (check["Метка"] != check["После"])]
    print(errors.round(3).to_string() if len(errors) else "Ошибок нет.")

    # %% Важность признаков
    importance = pd.Series(
        tuned["rf"].feature_importances_,
        index=tuned["prep"].get_feature_names_out(),
    ).sort_values(ascending=False)
    assert np.isclose(importance.sum(), 1)
    leaders = importance.head(3)
    print("Три ведущих признака, %:")
    print((100 * leaders).round(2).to_string())
    print(f"Суммарная доля: {leaders.sum():.2%}")

    # %% График важности
    names = {
        "alcohol": "Содержание спирта", "malic_acid": "Яблочная кислота",
        "ash": "Зола", "alcalinity_of_ash": "Щёлочность золы",
        "magnesium": "Магний", "total_phenols": "Сумма фенолов",
        "flavanoids": "Флавоноиды", "nonflavanoid_phenols": "Нефлавоноидные фенолы",
        "proanthocyanins": "Проантоцианины", "color_intensity": "Интенсивность цвета",
        "hue": "Оттенок", "od280/od315_of_diluted_wines": "Отношение OD280/OD315",
        "proline": "Пролин",
    }
    fig, ax = plt.subplots(figsize=(9, 5.3), layout="constrained")
    colors = [COLORS[1] if key in leaders.index else "#83A8BF" for key in importance.index]
    bars = ax.barh(importance.rename(index=names).index, 100 * importance, color=colors)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.2f", padding=5, fontsize=9)
    ax.set(xlim=(0, 115 * importance.max()), title="Важность признаков после настройки",
           xlabel="Доля суммарного снижения неоднородности, %")
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.18)
    show_plot(fig, "importance")

    # %% Интерпретация в исходных единицах
    medians = X_train.groupby(y_train)[leaders.index.tolist()].median()
    medians.index.name = "Класс"
    print(medians.rename(columns=names).round(3).to_string())
    print("Корреляция флавоноидов и суммы фенолов:",
          round(X_train["flavanoids"].corr(X_train["total_phenols"]), 3))


if __name__ == "__main__":
    main()
