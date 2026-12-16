# Ранжирование объявлений Авито

CatBoostRanker сортирует объявления внутри каждой поисковой выдачи. Итоговая модель использует 19 признаков, включая долю совпавших слов, скор MiniLM для пары «запрос — заголовок», место по `pctr` и отношение цены к медиане выдачи. На отложенном дне 4 модель с параметрами Optuna TPE получила **NDCG@10 = 0,29845**.

## Запуск с нуля

### Docker Compose

Запусти Docker Desktop или Docker Engine с Compose. [Скачай репозиторий в ZIP](https://github.com/Favck/avito-search-ranking/archive/refs/heads/main.zip), распакуй и выполни в папке с `compose.yaml` одну команду.

```bash
docker compose up --build
```

Docker установит Python и зависимости. Скрипт скачает данные и MiniLM, обучит CatBoostRanker и упакует прогнозы. В контейнере вычисления идут на CPU, поэтому первый запуск может занять несколько часов.

**Файл для Stepik** появится на компьютере в `data/submission-ranker-tpe/submission-top10.txt`. Скопируй его содержимое в поле ответа. Папка `data/` сохраняется после остановки контейнера. Если расчёт прервался, повтори команду.

### В браузере без установки программ

[**Открыть решение в Google Colab**](https://colab.research.google.com/github/Favck/avito-search-ranking/blob/main/notebooks/submission.ipynb)

Войди в Google, выбери GPU T4, если он доступен, и нажми **«Среда выполнения → Выполнить все»**. Ноутбук скачает код, подготовит окружение и запустит решение. После завершения браузер предложит сохранить `submission-top10.txt`. Сохрани файл до отключения среды Colab.

### Локально без Docker

Для macOS или Linux нужны Git, Python 3.11 с модулем `venv` и `make`. В Windows можно использовать WSL или Colab.

```bash
git clone https://github.com/Favck/avito-search-ranking.git && cd avito-search-ranking && make submission
```

Если репозиторий уже скачан, выполни в его корне `make submission`.

### Что произойдёт при запуске

1. Установятся зависимости из `requirements-submission.txt`. Скрипт скачает с [Яндекс Диска](https://disk.yandex.ru/d/j5Z5loitHyjUjg) три исходных файла (около 310 МБ) и проверит SHA-256 каждого.
2. Загрузится [MiniLM](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/tree/1427fd652930e4ba29e8149678df786c240d8825) для оценки соответствия запроса заголовку. Расчёт признаков идёт блоками на CUDA, Apple MPS или CPU.
3. CatBoostRanker обучится на всех размеченных данных. Параметры лучшего запуска Optuna зафиксированы в [коде](ranking/predict_submission_tpe.py). Повторять подбор не требуется.
4. Скрипт сформирует `submission.csv` и упакует прогнозы через `pack_submission.py`.

Первый запуск требует интернета и может занять несколько часов. Данные, веса и промежуточные файлы остаются в `data/` и исключены из Git. В той же среде повторный запуск подхватит сохранённые блоки. Если Яндекс Диск ограничил скачивание, положи `train.csv.gz`, `test.csv.gz` и `sample_submission.csv` из папки задания в `data/` и повтори запуск.

## Структура репозитория

| Путь | Что здесь |
|---|---|
| `Dockerfile`, `compose.yaml` | Сборка окружения и запуск финального решения |
| `notebooks/submission.ipynb` | Запуск финального решения в Colab |
| `ranking/download_data.py` | Скачивание и проверка данных |
| `data/` | Исходные данные, кэш признаков, модели и прогнозы |
| `notebooks/data.ipynb` | Разбор данных и проверка `pctr` |
| `ranking/predict_submission_tpe.py` | Подготовка признаков, обучение финальной модели и сборка файла для Stepik |
| `ranking/tune_optuna_tpe.py` | Подбор параметров CatBoostRanker |
| `ranking/train.py` | Первые эксперименты с классификатором и ранкером |
| `ranking/metrics.py` | NDCG@10 по правилам задания |
| `pack_submission.py` | Упаковка прогнозов в формат задания |
| `mlruns/` | Локальная база MLflow и файлы экспериментов |
| `docs/competition.md` | Описание задания от организаторов |

## Дополнительные эксперименты

Для получения файла Stepik следующие шаги можно пропустить.

### Базовые эксперименты

Выполни команды из корня репозитория.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ranking.download_data
python -m ranking.train
```

Для отдельного запуска используй `python -m ranking.train --model classifier` или `python -m ranking.train --model ranker`.

- **Классификатор** предсказывает вероятности классов. Скор для сортировки равен `P(target=1) + 3 * P(target=3)`.
- **Ранкер** учится с группировкой по `search_id` и возвращает скор для каждого объявления.

Обе модели используют одинаковый набор признаков. В него входят `pctr`, цена, возраст объявления, категория, локация и история просмотров. Идентификаторы нужны для группировки и правил сортировки. Текст и день в набор признаков не входят.

### Результаты в MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

Открой [MLflow](http://127.0.0.1:5000) и выбери эксперимент `avito-search-ranking`. Метрика `ndcg_at_10` показывает результат модели, `pctr_ndcg_at_10` — результат базовой сортировки, `delta_vs_pctr` — разницу между ними.

Для воспроизведения каждого запуска в MLflow записываются SHA-256 исходных данных, версия Python, день валидации, число строк, признаки и фактические параметры обученной модели. В артефактах запуска есть копии кода и зафиксированных зависимостей.

### Отдельный тест T-Decision

`python -m ranking.experiment_tdecision` берёт 200 случайных выдач дня 4 с seed 42. T-Decision получает запрос, заголовок и признаки показа. По вероятностям действий считаем скор `P(1) + 3 × P(3)` и сравниваем с сортировкой по `pctr` на той же выборке. Результат и скоры сохраняются в MLflow.

В активированном окружении установи зависимости адаптера и скачай файлы фиксированной версии модели.

```bash
python -m pip install httpx==0.29.0 transformers==5.27.1 tokenizers==0.23.3
hf download t-tech/T-Decision-1-0.8B-GGUF \
  --revision 03bbed48a65b0df9afcba4e767935ca888fa46e3 \
  --include 'tokenizer/*' --include 'src/tdecision_adapter.py' \
  --include 'T-Decision-1-0.8B-Q4_K_M.gguf' \
  --local-dir data/tdecision
```

Запусти локальный [llama-server b13335](https://github.com/ggml-org/llama.cpp/releases/tag/b13335) и оставь его открытым на время теста.

```bash
llama-server -m data/tdecision/T-Decision-1-0.8B-Q4_K_M.gguf \
  --alias T-Decision-1 --host 127.0.0.1 --port 30000 \
  --ctx-size 1024 --batch-size 1024 --ubatch-size 1024 --parallel 1 \
  --no-cache-prompt --cache-ram 0 --ctx-checkpoints 0 --no-context-shift \
  --n-gpu-layers 999 --flash-attn on
```

В другом терминале из корня проекта запусти `.venv/bin/python -m ranking.experiment_tdecision`. Для короткой проверки можно передать `--searches 5`. Если запуск прервался, повтор той же команды подхватит скоры из последнего сохранения в `mlruns/`.

### Прогнозы первого ранкера

Положи `train.csv.gz`, `test.csv.gz` и `sample_submission.csv` в `data/`. Скрипт обучает CatBoostRanker с тремя текстовыми признаками на всём `train` и записывает для каждой пары из шаблона один скор. Запусти из корня проекта с активированным окружением.

```bash
python -m ranking.predict_submission
python pack_submission.py data/submission-ranker-text/submission.csv \
  --candidates data/test.csv.gz \
  --output data/submission-ranker-text/submission-top10.txt
```

Для повторной генерации можно передать сохранённую модель через `--model data/submission-ranker-text/ranker.cbm` и выбрать новую папку через `--output-dir`.

### Эксперимент с cross-encoder MiniLM

Из корня проекта установи зависимости и запусти эксперимент с фиксированной ревизией модели.

```bash
.venv/bin/python -m pip install torch==2.10.0 transformers==5.27.1 tokenizers==0.23.3
.venv/bin/python -m ranking.experiment_cross_encoder
```

Скрипт сначала считает NDCG@10 для MiniLM и `pctr` на дне 4. Затем обучает CatBoostRanker на днях 0–3 с двумя текстовыми признаками `query_word_coverage` и `cross_encoder_score` и оценивает его на дне 4. При желании начать с отдельной оценки MiniLM запусти с `--cross-encoder-only`.

В `data/cross-encoder/` сохраняются веса MiniLM, `ranker.cbm`, признаки для обучения и валидации в Parquet, `dataset.json` с версией данных и два файла с метриками. Метрики и ранкер также сохраняются в MLflow. Повторный запуск с теми же настройками подхватывает готовые части датасета.
