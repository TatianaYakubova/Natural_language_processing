# Анализ тональности русских текстов с помощью TextCNN и Optuna

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1N7IwBbSY8RhmzeAkKD-cf1X3JKDOkmFJ?usp=sharing)

# Ссылка на датасет sentiment_dataset.csv — 
 https://disk.yandex.ru/d/QTkQ2T3OV_MEDQ

**Команда:** 14, кейс 2  
**Участники:** Баширова Диана, Баширов Артур, Якубова Татьяна, Нагорный Иван

## Задача
Бинарная классификация отзывов на русском языке: **Negative (1)** / **Positive (0)**.  
Класс Neutral (≈33% исходного датасета) исключён. Перекодировка меток согласована на всех этапах пайплайна.

## Объём данных
- Исходный датасет: `sentiment_dataset.csv`
- После удаления Neutral и дублей: **190 436 объектов** (Positive: 95 365, Negative: 95 071)
- Разбиение: **Train / Val / Test = 80 / 10 / 10**, стратифицированное, единое для всех моделей

## Пайплайн
1. **EDA и очистка**: удаление дублей, фильтрация Neutral, перекодировка меток, визуализация баланса классов.
2. **Предобработка текста**: lowercase, удаление символов вне кириллицы с сохранением `!` и `?`, токенизация, лемматизация `pymorphy3` с кэшированием (`lru_cache`). Стоп-слова не удаляются — частицы «не», «очень», «но» несут тональность.
3. **Эмбеддинги**: Navec (300d, словарь 500K), `freeze=True`, PAD=0, UNK — среднее первых 1000 векторов Navec. Длина последовательности `MAX_LEN=100`.
4. **Модели**:
   - **TextCNN**: параллельные свёртки с ядрами 2, 3, 4, 5, ReLU, Dropout, global max-pool, конкатенация, FC на 2 класса.
   - **TF-IDF + LogisticRegression**: word n-grams (1–2) + char_wb n-grams (3–5), подбор C по val.
   - **rubert-tiny2**: дообучение всех параметров + новый классификатор на 2 класса.
   - **rubert-tiny2 + TTS**: дообучение на расшифровках Whisper (600 отзывов), имитирующих ошибки ASR.
5. **Подбор гиперпараметров TextCNN**: Optuna (TPESampler + MedianPruner), 15 trials, поиск `lr`, `dropout`, `num_filters`, `batch_size`, `label_smoothing`. Лучшие параметры: lr≈6.44e-4, dropout≈0.227, num_filters=128, batch_size=128, label_smoothing≈0.068.
6. **Обучение и инференс**: AdamW, CrossEntropyLoss с label smoothing; выбор эпохи по val macro-F1; инференс батчами (batch_size=512) без градиентов.
7. **Оценка**: accuracy, macro-F1, weighted-F1, PR-AUC, ROC-AUC (положительный класс — Negative), матрицы ошибок, разбор ошибок.

## Результаты на test
| Модель | val macro-F1 | accuracy | macro-F1 | weighted-F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|---|
| TF-IDF + LogReg | 0.9217 | 0.9199 | 0.9199 | 0.9199 | 0.9742 | 0.9745 |
| TextCNN | 0.9011 | 0.9005 | 0.9005 | 0.9005 | 0.9633 | 0.9641 |
| rubert-tiny2 | 0.9298 | 0.9290 | 0.9289 | 0.9289 | 0.9786 | 0.9789 |
| **rubert-tiny2 + TTS** | **0.9301** | 0.9273 | 0.9273 | 0.9273 | **0.9789** | **0.9794** |

**Выбор для Telegram-бота:** `rubert-tiny2 + TTS` — лучший val macro-F1, лучшие PR-AUC/ROC-AUC, компактность и работа на CPU, устойчивость к ошибкам распознавания речи.

## Анализ ошибок выбранной модели
- Всего ошибок: **1 384 из 19 044 (7.27%)**
- Смещение в сторону Negative: 887 позитивных отзывов отнесены к негативным, 497 негативных — к позитивным.
- Пример: смешанный отзыв «Платье пошито хорошо. НО. Материал ужасен…» (метка Positive) предсказан как Negative.
- Встречается шум разметки (явно позитивные тексты с меткой Negative и уверенностью 100%).

## Технологический стек
Python, PyTorch, Optuna, pymorphy3, navec, faster-whisper, transformers, scikit-learn, pandas/numpy, matplotlib/seaborn, Google Colab (GPU).

## Артефакты
- Ноутбук: `team14_hw.ipynb` (Colab)
- README: https://github.com/TatianaYakubova/Natural_language_processing/blob/main/README.md
- Colab: https://colab.research.google.com/drive/1N7IwBbSY8RhmzeAkKD-cf1X3JKDOkmFJ?usp=sharing

## Распределение ролей

**Баширова Диана — ML Engineer, Deep Learning Engineer, Developer, QA**  
Участвовала в разработке ML-пайплайна, предобработке текста и обучении моделей, включая нейросетевые архитектуры, а также в тестировании корректности меток и оценке качества классификации.

**Баширов Артур — NLP Engineer, ML Engineer, Research Scientist / ML Researcher, Developer, QA**  
Занимался реализацией TextCNN и работой с эмбеддингами Navec, проводил эксперименты по подбору гиперпараметров через Optuna и сравнительный анализ моделей, а также проверял инференс.

**Якубова Татьяна — Data Analyst, Product Owner, QA**  
Отвечала за постановку задачи, анализ датасета и требований к отчётности, ведение документации, а также проверку воспроизводимости и полноты материалов.

**Нагорный Иван — NLP Engineer, ML Engineer, Deep Learning Engineer, Developer, Data Analyst**  
Реализовал и оптимизировал Colab-ноутбук с полным пайплайном (EDA → предобработка → эмбеддинги → обучение → оценка → инференс), включая ASR/TTS-часть и дообучение rubert-tiny2, и проводил анализ данных и ошибок моделей.
