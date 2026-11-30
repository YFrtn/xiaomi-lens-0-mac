# Copyright 2026 YFrtn. Unofficial, not affiliated with or endorsed by Xiaomi.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# Local web demo for Xiaomi-Lens-0 on Apple Silicon (MPS), Russian or English UI
# (`./web.sh --lang en` or LENS_LANG=en).
# Uses the official inference helpers from infer.py (Xiaomi Corporation, Apache-2.0).
"""Веб-демо Xiaomi-Lens-0 для Mac: загрузил фото, написал запрос, получил контуры."""

from __future__ import annotations

import os
import re
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
warnings.filterwarnings("ignore", category=FutureWarning)  # transformers deprecation noise

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

try:  # iPhone photos (HEIC/HEIF)
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

from infer import (  # noqa: E402
    build_inputs,
    generate_completion,
    load_model_and_processor,
    parse_answer_bboxes,
    run_forward,
    split_answer_content,
    visualize_pixel_mask,
)

CHECKPOINT = os.environ.get("LENS_CHECKPOINT", str(ROOT / "checkpoints" / "Xiaomi-Lens-0"))
if not Path(CHECKPOINT).exists():
    CHECKPOINT = "xiaomi-research/Xiaomi-Lens-0"  # download from Hugging Face on first run

if torch.cuda.is_available():
    DEVICE, ATTN = torch.device("cuda"), "flash_attention_2"
elif torch.backends.mps.is_available():
    DEVICE, ATTN = torch.device("mps"), "sdpa"
else:
    DEVICE, ATTN = torch.device("cpu"), "sdpa"


def _ui_lang() -> str:
    """UI language: `--lang en` / `--lang=en` or LENS_LANG=en; Russian by default."""
    lang = os.environ.get("LENS_LANG", "ru")
    for i, arg in enumerate(sys.argv):
        if arg.startswith("--lang="):
            lang = arg.split("=", 1)[1]
        elif arg == "--lang" and i + 1 < len(sys.argv):
            lang = sys.argv[i + 1]
    return "en" if lang.lower().startswith("en") else "ru"


LANG = _ui_lang()

T = {
    "ru": {
        "title": "Xiaomi-Lens-0 на Mac",
        "header": (
            "# Xiaomi-Lens-0: найди и выдели на фото\n"
            "Неофициальное демо. Открытая модель Xiaomi (4B) работает локально, фото никуда не уходит. "
            "Пишите по-русски: запрос сначала переводится на английский этой же моделью, так она находит точнее."
        ),
        "modes": {"find": "Найти и выделить", "ask_show": "Вопрос + показать на фото", "ask": "Просто вопрос (без выделения)"},
        "image": "Фото", "query": "Запрос",
        "placeholder": "например: кошка слева · все бутылки · чем можно упаковать подарок?",
        "mode": "Режим", "translate": "Переводить запрос на английский (точнее)",
        "settings": "Настройки", "threshold": "Порог маски", "max_side": "Максимальная сторона фото, px",
        "button": "Найти", "result": "Результат",
        "empty": "Загрузите фото и напишите запрос.",
        "prompt_used": "Запрос для модели", "answer": "Ответ",
        "thought": "Рассуждение модели (англ.)", "found": "Найдено объектов", "time": "Время", "sec": "с",
        "examples": [
            ("cats.jpg", "кошка слева", "find"),
            ("cats.jpg", "пульт", "find"),
            ("street.jpg", "Чем в этой комнате можно посмотреть новости?", "ask_show"),
        ],
        "device": "Устройство", "model": "модель",
    },
    "en": {
        "title": "Xiaomi-Lens-0 on Mac",
        "header": (
            "# Xiaomi-Lens-0: find and outline objects in a photo\n"
            "Unofficial demo. Xiaomi's open 4B model runs locally; your photo never leaves this Mac."
        ),
        "modes": {"find": "Find and highlight", "ask_show": "Question + show on photo", "ask": "Just a question (no highlighting)"},
        "image": "Photo", "query": "Query",
        "placeholder": "e.g. cat on the left · all bottles · what could I use to wrap a gift?",
        "mode": "Mode", "translate": "Translate non-English queries to English (more accurate)",
        "settings": "Settings", "threshold": "Mask threshold", "max_side": "Max image side, px",
        "button": "Find", "result": "Result",
        "empty": "Upload a photo and type a query.",
        "prompt_used": "Prompt sent to the model", "answer": "Answer",
        "thought": "Model reasoning", "found": "Objects found", "time": "Time", "sec": "s",
        "examples": [
            ("cats.jpg", "cat on the left", "find"),
            ("cats.jpg", "remote control", "find"),
            ("street.jpg", "What could someone use to watch the news in this room?", "ask_show"),
        ],
        "device": "Device", "model": "model",
    },
}[LANG]

print(f"{T['device']}: {DEVICE}, {T['model']}: {CHECKPOINT}, UI: {LANG}")
MODEL, PROCESSOR, MASK_ID = load_model_and_processor(CHECKPOINT, DEVICE, ATTN)

MODES = {
    "find": (
        'Locate all instances in the image that match the description "{q}". '
        "Report bbox coordinates and masks."
    ),
    "ask_show": "{q} Locate the answer in the image and report bbox coordinates and masks.",
    "ask": "{q}",
}

_TAG_RE = re.compile(r"<bbox>.*?</bbox>|<mask>.*?</mask>|<\|mask\|>|<\|im_end\|>|<\|endoftext\|>", re.S)


def _clean(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", _TAG_RE.sub("", text)).strip()


_CYR = re.compile(r"[А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]")


def _text_only(instruction: str, text: str, max_new_tokens: int = 200) -> str:
    msgs = [{"role": "user", "content": [{"type": "text", "text": instruction + "\n\n" + text}]}]
    prompt = PROCESSOR.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = PROCESSOR.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    with torch.inference_mode():
        out = MODEL.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
    res = PROCESSOR.tokenizer.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return res.split("</think>")[-1].strip()


def to_english(text: str) -> str:
    """Translate a short non-English query with the same model (text-only, greedy).

    The model was trained on English grounding prompts; Russian phrases work but
    find fewer instances, so the demo translates first.
    """
    if not _CYR.search(text):
        return text
    res = _text_only("Translate into English. Reply with the translation only, no quotes, no explanations.", text)
    res = res.strip('"').strip()
    return res.splitlines()[0].strip() if res else text


def to_russian(text: str) -> str:
    if not text or _CYR.search(text):
        return text
    return _text_only("Переведи на русский язык. Ответь только переводом, без пояснений.", text, 600) or text


def run(image: Image.Image | None, query: str, mode: str, translate: bool, threshold: float, max_side: int):
    if image is None or not query.strip():
        return None, T["empty"]
    t0 = time.time()
    image = image.convert("RGB")
    if max(image.size) > max_side:  # keep memory and time predictable on 24 GB Macs
        image.thumbnail((max_side, max_side), Image.LANCZOS)

    q = query.strip()
    q_en = to_english(q) if translate else q
    prompt = MODES[mode].format(q=q_en)
    inputs, _ = build_inputs(PROCESSOR, image, prompt, DEVICE)
    completion_ids, text, total_masks = generate_completion(MODEL, PROCESSOR, inputs, 1024, MASK_ID)
    answer, thought_masks = split_answer_content(text)
    thought = text.partition("</think>")[0] if "</think>" in text else ""
    n_masks = max(0, total_masks - thought_masks)

    result = image
    if n_masks:
        masks = run_forward(MODEL, inputs, completion_ids, MASK_ID, DEVICE)[:, thought_masks:]
        boxes = parse_answer_bboxes(text)
        result = visualize_pixel_mask(
            image, masks, inputs["image_grid_thw"], threshold=threshold,
            bboxes=boxes if len(boxes) == masks.shape[1] else None, draw_bbox=True,
        )

    lines = []
    if q_en != q:
        lines.append(f"_{T['prompt_used']}: {q_en}_")
    ans = _clean(answer)
    if ans:
        back_to_ru = LANG == "ru" and translate and _CYR.search(q)
        lines.append(f"**{T['answer']}:** {to_russian(ans) if back_to_ru else ans}")
    if _clean(thought):
        lines.append(f"<details><summary>{T['thought']}</summary>\n\n{_clean(thought)}\n\n</details>")
    lines.append(f"**{T['found']}:** {n_masks}" if mode != "ask" else "")
    lines.append(f"_{T['time']}: {time.time() - t0:.1f} {T['sec']} · {DEVICE}_")
    return result, "\n\n".join(x for x in lines if x)


with gr.Blocks(title=T["title"]) as demo:
    gr.Markdown(T["header"])
    with gr.Row():
        with gr.Column():
            img_in = gr.Image(type="pil", label=T["image"])
            query = gr.Textbox(label=T["query"], placeholder=T["placeholder"])
            mode = gr.Radio([(T["modes"][k], k) for k in MODES], value="find", label=T["mode"])
            translate = gr.Checkbox(value=True, label=T["translate"])
            with gr.Accordion(T["settings"], open=False):
                threshold = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label=T["threshold"])
                max_side = gr.Slider(512, 2048, value=1280, step=128, label=T["max_side"])
            btn = gr.Button(T["button"], variant="primary")
        with gr.Column():
            img_out = gr.Image(label=T["result"])
            txt_out = gr.Markdown()
    inputs_ = [img_in, query, mode, translate, threshold, max_side]
    btn.click(run, inputs_, [img_out, txt_out])
    query.submit(run, inputs_, [img_out, txt_out])

    examples_dir = ROOT / "test_images"
    ex = [[str(examples_dir / f), q, m] for f, q, m in T["examples"] if (examples_dir / f).exists()]
    if ex:
        gr.Examples(ex, [img_in, query, mode])

if __name__ == "__main__":
    demo.queue(max_size=4).launch(
        server_name=os.environ.get("LENS_HOST", "127.0.0.1"),
        server_port=int(os.environ.get("LENS_PORT", "7860")),
        inbrowser="--no-browser" not in sys.argv,
    )
