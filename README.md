# Домашняя работа 5

Регрессия: предсказать **Amount** (сумму транзакции) на датасете Credit Card Fraud Detection.

Будет использовать `data/creditcard.csv`. Если файла нет — `main.py` сам скачает.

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

Транзакций около 285 тысяч. Цель — непрерывная величина `Amount` (mean ≈ 88, std ≈ 250, max ≈ 25k, сильный правый хвост).

**Признаки:** `Time`, `V1`–`V28` — **без `Class`** (это метка мошенничества, утечка при предсказании суммы).

Смотрел в первую очередь на **R²**, ещё RMSE, MAE, MSE, MAPE, MSLE.

Разбил 60/20/20 (train / val / test). Тест до самого конца не трогал — ни сравнение моделей, ни подбор параметров.

## Препроцессинг (исправления по замечаниям)

1. **Утечка:** убрал `Class` из признаков — с Amount сильно связан, давал R² ≈ 0.96.
2. **Хвост Amount:** обучаю на `log1p(Amount)`, метрики считаю на исходном масштабе (`expm1` при predict).
3. **Масштабирование:** `StandardScaler` на все признаки (Time + V1..V28), fit только на train-фолде / train-сплите — без утечки в CV.
4. **Тюнинг:** Optuna 50 / Hyperopt 40 trials, KFold 5 фолдов при подборе.

## Что делал

Сравнивал модели через KFold(5). Потом paired t-test по фолдам. LightGBM и XGBoost близко (p=0.14) — взял **LightGBM** как проще.

GridSearch не использовал. Крутил **Optuna** и **Hyperopt** по нормальным диапазонам.

Переобучение смотрел: learning curves, validation curve, таблица train/val/test. У LightGBM/XGBoost early stopping на validation.

### Какие регрессоры брал (из списка ДЗ)

- GradientBoosting — sklearn GBR
- LightGBM — LGBMRegressor
- XGBoost — экстремальный градиентный бустинг
- ExtraTrees — ExtraTreesRegressor
- RandomForest — RandomForestRegressor

## Что получилось

Запускал `python main.py`.

**CV (KFold 5), выбирал по R²:**

| model | R² mean | R² std | RMSE mean |
|---|---|---|---|
| LightGBM | 0.7725 | 0.1889 | 132.81 |
| XGBoost | 0.7377 | 0.1620 | 142.35 |
| RandomForest | 0.6997 | 0.1829 | 153.44 |
| ExtraTrees | 0.5693 | 0.1471 | 182.59 |
| GradientBoosting | 0.5345 | 0.1822 | 187.86 |

t-test LightGBM vs XGBoost: p=0.14. Разница незначимая, взял LightGBM.

Параметры крутил Optuna и Hyperopt. На валидации победил Optuna (R² 0.814):

- n_estimators=356
- learning_rate≈0.21
- num_leaves=98
- max_depth=10
- min_child_samples=19
- subsample≈0.58
- colsample_bytree≈0.92

**Тест (смотрел один раз):**

| model | R² test | RMSE | MAE | MSLE |
|---|---|---|---|---|
| RandomForest | 0.9098 | 69.03 | 19.84 | 0.4727 |
| **LightGBM** | **0.8642** | **84.70** | **24.86** | **0.5123** |
| ExtraTrees | 0.8389 | 92.26 | 30.79 | 0.5770 |
| XGBoost | 0.8175 | 98.21 | 32.74 | 0.6842 |
| GradientBoosting | 0.6387 | 138.18 | 43.36 | 0.9322 |

Итого LightGBM (выбран по CV): R² **0.864**, RMSE **84.7**, MAE **24.9**. На тесте RandomForest чуть выше по R², но модель выбирал по CV до теста.

Переобучение LightGBM: train R² 0.817, val 0.814, test 0.864. Gap train–val ≈ 0.003 — нормально. Без Class метрики реалистичнее, чем прежние 0.96.

## Файлы

```
main.py
hw5.ipynb
requirements.txt
data/creditcard.csv
modules/     — датасет, модели, тюнинг, графики
output/      — картинки
```
