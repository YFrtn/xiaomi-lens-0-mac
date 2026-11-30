# Xiaomi-Lens-0 for Mac (unofficial)

> **Unofficial port.** Not affiliated with, reviewed or endorsed by Xiaomi.
> Original: [xiaomi-research/xiaomi-lens-0](https://github.com/xiaomi-research/xiaomi-lens-0).
> License: Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
> The original Xiaomi README is kept unchanged as [README_XIAOMI.md](README_XIAOMI.md).
>
> **Неофициальный порт.** Это не проект Xiaomi, Xiaomi его не проверяла и не одобряла.
> Оригинал: [xiaomi-research/xiaomi-lens-0](https://github.com/xiaomi-research/xiaomi-lens-0).
> Лицензия: Apache-2.0 (см. [LICENSE](LICENSE) и [NOTICE](NOTICE)).
> Оригинальный README Xiaomi без изменений: [README_XIAOMI.md](README_XIAOMI.md).

<p align="center"><img src="assets/mac_demo.jpg" alt="Xiaomi-Lens-0 results on Apple Silicon" width="800"></p>
<p align="center"><sub>Results on Apple Silicon (M4 Pro) · Результаты на Mac M4 Pro</sub></p>

[English](#english) · [Русский](#русский)

---

## English

Xiaomi-Lens-0 (4B, built on Qwen3.5-4B) finds objects in a photo from a text description and outlines them with a mask and a bounding box. Officially it runs only on NVIDIA (CUDA + FlashAttention-2). This port runs it on Apple Silicon Macs via MPS.

### Features

- Web UI in English or Russian with three modes:
  1. **Find and highlight**: "red car", "cat on the left".
  2. **Question + show on photo**: the model reasons, then highlights the answer.
  3. **Just a question**: text answer, no highlighting.
- Auto-translation: queries in other languages (e.g. Russian) are translated to English by the same model; in the Russian UI the answer is translated back.
- Mask threshold and image size limit in settings.
- Everything runs locally: your photos never leave the machine. Internet is needed only to download the model once.

### Requirements

- Apple Silicon Mac (M1 or newer).
- Memory: 16 GB minimum, 24 GB recommended.
- About 10 GB of free disk space.
- Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

### Install

```bash
git clone https://github.com/YFrtn/xiaomi-lens-0-mac.git && cd xiaomi-lens-0-mac
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-mac.txt
uv pip install --python .venv/bin/python --no-deps -e .
./web.sh --lang en
```

Open http://127.0.0.1:7860. Without `--lang en` the UI is in Russian; you can also set `LENS_LANG=en`. The first run downloads the model from Hugging Face (about 9 GB).

Optional, download the model in advance:

```bash
.venv/bin/hf download xiaomi-research/Xiaomi-Lens-0 --local-dir checkpoints/Xiaomi-Lens-0
```

If `checkpoints/Xiaomi-Lens-0` exists it is used; otherwise the model is loaded from Hugging Face.

### Command line

```bash
./run.sh photo.jpg "red car"
```

Output: `photo_lens.jpg` next to the input file.

### Benchmarks (MacBook M4 Pro, 24 GB)

| | |
|---|---|
| One request in the web demo | 4–10 s |
| Peak memory | about 11.7 GB |
| Model on disk | about 9 GB |

### Limitations

- The model is more accurate in English, hence the auto-translation.
- The `flash-linear-attention` and `causal_conv1d` kernels are not available on Mac; a slower but correct fallback is used.
- Fine-tuning (`train.py`) does not work on Mac (needs CUDA and DeepSpeed).
- `FutureWarning` messages from transformers are harmless.
- The model's reasoning is always in English.

### Changes from the original

- `infer.py`: device selection (CUDA, then MPS, then CPU) and `sdpa` attention instead of FlashAttention-2 outside CUDA.
- Added: `app_mac.py` (web demo, English and Russian UI), `web.sh`, `run.sh`, `requirements-mac.txt`, `NOTICE`, this README. The original README moved to `README_XIAOMI.md` unchanged.

---

## Русский

Xiaomi-Lens-0 (4B, на основе Qwen3.5-4B) находит предметы на фото по описанию и выделяет их контуром (маской) и рамкой. Официально модель запускается только на NVIDIA (CUDA + FlashAttention-2). Здесь она работает на Mac с Apple Silicon через MPS.

### Что умеет

- Веб-интерфейс на русском или английском, три режима:
  1. **Найти и выделить**: «красная машина», «кот слева».
  2. **Вопрос + показать на фото**: модель рассуждает и выделяет ответ.
  3. **Просто вопрос**: текстовый ответ без выделения.
- Автоперевод: запрос RU→EN и ответ EN→RU делает эта же модель.
- Порог маски и ограничение размера фото в настройках.
- Все работает локально: фото никуда не отправляется. Интернет нужен только для первой загрузки модели.

### Требования

- Mac на Apple Silicon (M1 и новее).
- Память: от 16 ГБ, лучше 24 ГБ.
- Около 10 ГБ свободного места на диске.
- Python 3.12 и [`uv`](https://docs.astral.sh/uv/).

### Установка

```bash
git clone https://github.com/YFrtn/xiaomi-lens-0-mac.git && cd xiaomi-lens-0-mac
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-mac.txt
uv pip install --python .venv/bin/python --no-deps -e .
./web.sh
```

Откройте http://127.0.0.1:7860. Первый запуск скачает модель с Hugging Face (около 9 ГБ).

Английский интерфейс: `./web.sh --lang en` (или `LENS_LANG=en ./web.sh`).

Скачать модель заранее (по желанию):

```bash
.venv/bin/hf download xiaomi-research/Xiaomi-Lens-0 --local-dir checkpoints/Xiaomi-Lens-0
```

Если папка `checkpoints/Xiaomi-Lens-0` есть, используется она, иначе модель берется с Hugging Face.

### Командная строка

```bash
./run.sh photo.jpg "red car"
```

Результат: `photo_lens.jpg` рядом с исходным файлом. Запрос в командной строке пишите по-английски.

### Замеры (MacBook M4 Pro, 24 ГБ)

| | |
|---|---|
| Один запрос в веб-демо | 4–10 с |
| Пиковая память | около 11,7 ГБ |
| Модель на диске | около 9 ГБ |

### Ограничения

- На английском модель точнее, поэтому в веб-демо есть автоперевод.
- Ускорители `flash-linear-attention` и `causal_conv1d` на Mac недоступны: используется медленная, но корректная реализация.
- Дообучение (`train.py`) на Mac не работает (нужны CUDA и DeepSpeed).
- Предупреждения `FutureWarning` от transformers безвредны.
- Рассуждение модели всегда на английском.

### Что изменено относительно оригинала

- `infer.py`: выбор устройства (CUDA, иначе MPS, иначе CPU) и внимание `sdpa` вместо FlashAttention-2 вне CUDA.
- Добавлены: `app_mac.py` (веб-демо, интерфейс на русском и английском), `web.sh`, `run.sh`, `requirements-mac.txt`, `NOTICE`, этот README. Оригинальный README перенесен в `README_XIAOMI.md` без изменений.

---

## Credits and licenses / Благодарности и лицензии

- **Xiaomi-Lens-0** by Xiaomi Corporation: [code](https://github.com/xiaomi-research/xiaomi-lens-0), [model](https://huggingface.co/xiaomi-research/Xiaomi-Lens-0), [paper (arXiv 2610.23279)](https://arxiv.org/abs/2610.23279), [project page](https://xiaomi-research.github.io/xiaomi-lens-0/), [online demo](https://huggingface.co/spaces/SeerRay-Lab/xiaomi-lens-0). Apache-2.0.
- **Qwen3.5-4B** by the Alibaba Qwen team ([QwenLM](https://github.com/QwenLM)). Apache-2.0.
- This port: Apache-2.0. "Xiaomi" is a trademark of Xiaomi Corporation; its use here is only to identify the original project.
