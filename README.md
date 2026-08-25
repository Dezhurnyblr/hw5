# Домашняя работа 5

Регрессия: предсказать **Amount** (сумму транзакции) на датасете Credit Card Fraud Detection.

Будет использоваться `data/creditcard.csv`. Если файла нет — `main.py` сам скачает.

## Как запускать

Python 3.10+.

```bash
python -m venv .venv
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

Windows (cmd): `.\.venv\Scripts\activate.bat`

Linux/mac: `source .venv/bin/activate`

Графики падают в `output/`. Можно так же пройтись по ноутбуку `hw5.ipynb`.

Крутится несколько минут: кросс-валидация, подбор гиперпараметров, графики.

## Что за данные

Транзакций около 285 тысяч. Цель — непрерывная величина `Amount` (mean ≈ 88, std ≈ 250, max ≈ 25k). Признаки: `Time`, `V1`–`V28`, `Class`.

Смотрел в первую очередь на **R²**, ещё RMSE, MAE, MSE, MAPE, MSLE.

Разбил 60/20/20 (train / val / test). Тест до самого конца не трогал — ни сравнение моделей, ни подбор параметров.

## Что делал

Сравнивал модели через KFold(5). Потом paired t-test по фолдам. LightGBM и RandomForest были рядом по mean, но t-test дал p=0.0009 — разница значимая, взял **LightGBM**.

GridSearch не использовал. Там обычно 2–3 значения на параметр — это края сетки, а что внутри непонятно. Крутил **Optuna** и **Hyperopt** по нормальным диапазонам. У бустингов subsample, colsample_bytree, reg_alpha, reg_lambda, num_leaves / gamma — без них подбор бессмысленный. У лесов ещё max_leaf_nodes, min_impurity_decrease, bootstrap.

Переобучение смотрел нормально, не только train/test: learning curves, validation curve, таблица train/val/test. У LightGBM/XGBoost early stopping на validation.

### Какие регрессоры брал (из списка ДЗ)

- GradientBoosting — sklearn GBR
- LightGBM — LGBMRegressor
- XGBoost — экстремальный градиентный бустинг
- ExtraTrees — ExtraTreesRegressor
- RandomForest — RandomForestRegressor

Линейные (Lasso/Ridge) и KNN не брал: на 285k с PCA-признаками деревья/бустинги уместнее, а линейное обычно слабее на таких зависимостях. CatBoost и AdaBoost тоже лишние — два бустинга уже есть.

## Что получилось

Запускал `python main.py`.

**CV (KFold 5), выбирал по R²:**

| model | R² mean | R² std | RMSE mean |
|---|---|---|---|
| LightGBM | 0.8341 | 0.1668 | 112.86 |
| RandomForest | 0.8223 | 0.1642 | 117.42 |
| GradientBoosting | 0.8157 | 0.1614 | 119.42 |
| ExtraTrees | 0.8063 | 0.1689 | 123.43 |
| XGBoost | 0.7527 | 0.1462 | 137.33 |

t-test LightGBM vs RandomForest: p=0.0009. Разница значимая, взял LightGBM.

Параметры крутил Optuna и Hyperopt. На валидации лучше Optuna (R² 0.958 против 0.954). Взял его:

- n_estimators=359
- learning_rate≈0.158
- num_leaves=23
- max_depth=4
- min_child_samples=8
- subsample≈0.66
- colsample_bytree≈0.69
- reg_alpha≈2.8e-6
- reg_lambda≈0.287

**Тест (смотрел один раз):**

| model | R² test | RMSE | MAE | MSE | MSLE |
|---|---|---|---|---|---|
| ExtraTrees | 0.9651 | 42.94 | 19.73 | 1843.54 | 0.9226 |
| RandomForest | 0.9649 | 43.07 | 16.05 | 1854.92 | 0.7962 |
| **LightGBM** | **0.9598** | **46.07** | **16.45** | **2122.77** | **0.7955** |
| XGBoost | 0.9519 | 50.43 | 22.50 | 2543.40 | 1.1526 |
| GradientBoosting | 0.9035 | 71.39 | 35.16 | 5096.78 | 1.7534 |

Итого LightGBM: R² **0.960**, RMSE **46.1**, MAE **16.4**. На тесте ExtraTrees/RandomForest чуть выше по R², но модель выбирал по CV до теста — так и надо, иначе подгонка под test.

Переобучение: на train R² 0.989, на val 0.958, на test 0.960. Gap train–val небольшой (≈0.03). Val и test почти совпали (|Δ|=0.0015) — на тесте не подгонялся. У ExtraTrees на learning curve gap больше (≈0.25) — леса сильнее запоминают train.

## Файлы

```
main.py
hw5.ipynb
requirements.txt
data/creditcard.csv
modules/     — датасет, модели, тюнинг, графики
output/      — картинки
```
