import argparse
import csv
import json
import sys
import unicodedata
import wave
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory


DATA_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = DATA_DIR.parent / "models" / "vosk-model-small-ru-0.22"
CLASSES = ("pickup", "tracking", "handover", "damage")
SPLITS = ("train", "test")
DATA_FIELDS = (
    "clip_id", "wav_path", "speaker_id", "card_id", "category", "split",
    "transcript_manual",
)
PLAN_FIELDS = ("clip_id", "wav_path", "card_id", "category", "split")
CARD_FIELDS = ("card_id", "category", "category_name", "split", "scenario")
PREDICTION_FIELDS = (
    "clip_id", "category", "transcript_manual", "transcript_asr",
    "pred_manual", "pred_asr",
)


def read_csv(path, expected_fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if sorted(fields) != sorted(expected_fields):
            raise ValueError(f"{path.name} — ожидаются столбцы {', '.join(expected_fields)}")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path.name}, строка {reader.line_num} — неверное число полей")
            rows.append(row)
        return rows


def index_records(rows, field, filename):
    indexed = {}
    for row in rows:
        value = row[field]
        if not value.strip() or value in indexed:
            raise ValueError(f"{filename} — пустое или повторное значение {field}: {value!r}")
        indexed[value] = row
    return indexed


def wav_problem(path):
    try:
        with wave.open(str(path), "rb") as wav:
            audio_format = (
                wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype(),
            )
            if audio_format != (1, 2, 16000, "NONE"):
                return (
                    f"формат {audio_format}, ожидается WAV PCM, моно, 16 бит, 16000 Гц"
                )
            frames = wav.getnframes()
            if frames == 0:
                return "нет аудиокадров"
            if len(wav.readframes(frames)) != frames * 2:
                return "файл обрезан, аудиокадров меньше, чем указано в заголовке"
    except FileNotFoundError:
        return "файл отсутствует"
    except (OSError, EOFError, wave.Error) as error:
        return f"WAV не читается ({error or type(error).__name__})"
    return None


def validate_dataset(data_dir):
    cards = index_records(read_csv(data_dir / "cards.csv", CARD_FIELDS), "card_id", "cards.csv")
    plan_rows = read_csv(data_dir / "plan.csv", DATA_FIELDS)
    plan = index_records(plan_rows, "clip_id", "plan.csv")
    plan_cards = index_records(plan_rows, "card_id", "plan.csv")
    index_records(plan_rows, "wav_path", "plan.csv")
    if cards.keys() != plan_cards.keys():
        difference = sorted(cards.keys() ^ plan_cards.keys())
        raise ValueError(f"Наборы карточек в plan.csv и cards.csv различаются: {', '.join(difference)}")
    for card_id, row in plan_cards.items():
        card = cards[card_id]
        if any(row[field] != card[field] for field in ("category", "split")):
            raise ValueError(f"{card_id} — category или split различаются в plan.csv и cards.csv")
        wav_path = Path(row["wav_path"])
        if wav_path.parts != ("audio", f"{row['clip_id']}.wav") or wav_path.anchor:
            raise ValueError(f"plan.csv, {card_id} — некорректный wav_path: {row['wav_path']}")

    rows = read_csv(data_dir / "dataset.csv", DATA_FIELDS)
    errors = []
    clip_ids = set()
    wav_names = set()
    seen_cards = {}
    counts = Counter()

    for row in rows:
        clip_id = row["clip_id"]
        split = row["split"]
        card_id = row["card_id"]
        label = f"dataset.csv, {clip_id or '(пустой clip_id)'}"
        if clip_id in clip_ids:
            errors.append(f"{label} — повторный clip_id")
        clip_ids.add(clip_id)
        wav_name = Path(row["wav_path"]).name.casefold()
        if wav_name in wav_names:
            errors.append(f"{label} — повторное имя WAV {wav_name!r}")
        wav_names.add(wav_name)
        if card_id in seen_cards:
            issue = "есть в train и test" if seen_cards[card_id] != split else "повторяется"
            errors.append(f"{label} — карточка {card_id} {issue}")
        seen_cards[card_id] = split

        expected = plan.get(clip_id)
        if expected is None:
            errors.append(f"{label} — такого clip_id нет в плане")
        else:
            for field in PLAN_FIELDS:
                if row[field] != expected[field]:
                    errors.append(f"{label} — {field} должен быть {expected[field]!r}")
            if row["wav_path"] == expected["wav_path"]:
                problem = wav_problem(data_dir / row["wav_path"])
                if problem:
                    errors.append(f"{row['wav_path']} — {problem}")

        for field in ("speaker_id", "transcript_manual"):
            if not row[field].strip():
                errors.append(f"{label} — не заполнено поле {field}")
        counts[row["category"], split] += 1

    for clip_id in sorted(plan.keys() - clip_ids):
        errors.append(f"dataset.csv — пропущен {clip_id}")
    if len(rows) != 32:
        errors.append(f"dataset.csv — {len(rows)} записей, ожидается 32")
    for category in CLASSES:
        for split in SPLITS:
            count = counts[category, split]
            if count != 4:
                errors.append(f"{category}, {split} — {count} записей, ожидается 4")
    if errors:
        raise ValueError("Проверка датасета не пройдена.\n" + "\n".join(errors))
    return rows, counts


def transcribe(wav_path, model):
    from vosk import KaldiRecognizer

    segments = []
    with wave.open(str(wav_path), "rb") as wav:
        recognizer = KaldiRecognizer(model, wav.getframerate())
        while chunk := wav.readframes(4000):
            if recognizer.AcceptWaveform(chunk):
                segments.append(json.loads(recognizer.Result())["text"])
        segments.append(json.loads(recognizer.FinalResult())["text"])
    return " ".join(text for text in segments if text)


def normalize(text):
    characters = (
        " " if unicodedata.category(char).startswith("P") else char
        for char in text.lower()
    )
    return " ".join("".join(characters).split())


def supporting_words(vector, coefficients, features):
    contributions = [
        (weight * coefficients[index], features[index])
        for index, weight in zip(vector.indices, vector.data, strict=True)
        if coefficients[index] > 0
    ]
    return ", ".join(word for _, word in sorted(contributions, reverse=True)[:3]) or "нет"


def predict(train, test, automatic_texts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    classifier = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
    classifier.fit(
        [normalize(row["transcript_manual"]) for row in train],
        [row["category"] for row in train],
    )
    vectorizer, regression = classifier.steps[0][1], classifier.steps[1][1]
    features = vectorizer.get_feature_names_out()
    coefficients = dict(zip(regression.classes_, regression.coef_, strict=True))
    manual_vectors = vectorizer.transform([normalize(row["transcript_manual"]) for row in test])
    asr_vectors = vectorizer.transform([normalize(text) for text in automatic_texts])
    manual = regression.predict(manual_vectors)
    automatic = regression.predict(asr_vectors)

    rows = []
    for index, (row, text, manual_label, automatic_label) in enumerate(
        zip(test, automatic_texts, manual, automatic, strict=True)
    ):
        rows.append({
            "clip_id": row["clip_id"],
            "category": row["category"],
            "transcript_manual": row["transcript_manual"],
            "transcript_asr": text,
            "pred_manual": manual_label,
            "pred_asr": automatic_label,
            "manual_words": supporting_words(manual_vectors[index], coefficients[manual_label], features),
            "asr_words": supporting_words(asr_vectors[index], coefficients[automatic_label], features),
        })
    return rows


def confusion_summary(matrix):
    pairs = [
        (int(matrix[i, j]), f"{actual} → {predicted}")
        for i, actual in enumerate(CLASSES)
        for j, predicted in enumerate(CLASSES)
        if i != j and matrix[i, j]
    ]
    if not pairs:
        return "ошибок нет"
    highest = max(count for count, _ in pairs)
    return ", ".join(f"{pair} ({count})" for count, pair in pairs if count == highest)


def format_report(rows, counts, predictions, results, model_dir, team):
    manual_f1, manual_matrix = results["manual"]
    asr_f1, asr_matrix = results["asr"]
    speakers = Counter((row["speaker_id"], row["split"]) for row in rows)
    train_voices = {row["speaker_id"] for row in rows if row["split"] == "train"}
    test_voices = {row["speaker_id"] for row in rows if row["split"] == "test"}
    changed = [row for row in predictions if row["pred_manual"] != row["pred_asr"]]
    manual_errors = [row for row in predictions if row["pred_manual"] != row["category"]]
    new_errors = [
        row for row in changed
        if row["pred_manual"] == row["category"] and row["pred_asr"] != row["category"]
    ]
    examples = sorted(
        predictions,
        key=lambda row: row["pred_manual"] == row["pred_asr"] == row["category"],
    )[:3]

    lines = [
        "ЛР № 4. Голосовая диспетчерская",
        f"Группа и участники: {team}",
        "Вариант 03. Доставка посылок",
        "",
        "1. Данные",
        "WAV: 16 train, 16 test. Количество по категориям:",
        "category  train  test",
        *[f"{name:9} {counts[name, 'train']:5} {counts[name, 'test']:5}" for name in CLASSES],
        f"Дикторов: {len(train_voices | test_voices)}",
        *[f"{voice}: train {speakers[voice, 'train']}, test {speakers[voice, 'test']}"
          for voice in sorted(train_voices | test_voices)],
        "Датасет сверен с планом и карточками. Все 32 WAV читаются и имеют нужный формат.",
        "Коды дикторов и ручные расшифровки заполнены. Общих карточек в train и test нет.",
        "",
        "2. Метод",
        f"Python {sys.version.split()[0]}, Vosk {version('vosk')}, "
        f"scikit-learn {version('scikit-learn')}.",
        f"Модель Vosk: {model_dir.name}. Распознаны все 16 тестовых WAV.",
        "Нормализация: нижний регистр, замена пунктуации пробелами, удаление лишних пробелов.",
        "TfidfVectorizer со стандартными параметрами и LogisticRegression(max_iter=1000).",
        "Оба компонента обучены на 16 ручных расшифровках train.",
        "",
        "3. Результаты на одних и тех же 16 клипах",
        f"Macro-F1 для ручного текста: {manual_f1:.4f}",
        f"Macro-F1 для автоматического текста: {asr_f1:.4f}",
        f"Разница (автоматический минус ручной): {asr_f1 - manual_f1:+.4f}",
        f"Число записей со сменой категории: {len(changed)}",
        f"Число пустых расшифровок Vosk: {sum(row['transcript_asr'] == '' for row in predictions)}",
        f"confusion_manual.csv. Самые частые ошибки: {confusion_summary(manual_matrix)}.",
        f"confusion_asr.csv. Самые частые ошибки: {confusion_summary(asr_matrix)}.",
        "",
        "4. Разбор трёх клипов",
        "Показаны до трёх слов с наибольшим положительным вкладом в оценку предсказанного класса.",
    ]
    for row in examples:
        lines.extend([
            f"{row['clip_id']}, истинная категория — {row['category']}",
            f"  Ручной текст: {row['transcript_manual']!r}",
            f"  Текст Vosk: {row['transcript_asr']!r}",
            f"  Предсказания: {row['pred_manual']} по ручному тексту, {row['pred_asr']} по Vosk.",
            f"  Слова, поддержавшие ручное предсказание: {row['manual_words']}.",
            f"  Слова, поддержавшие предсказание по Vosk: {row['asr_words']}.",
        ])

    lines.extend(["", "5. Вывод", "Записи со сменой категории:"])
    lines.extend(
        [f"  {row['clip_id']}: {row['pred_manual']} → {row['pred_asr']}" for row in changed]
        or ["  нет"]
    )
    for title, matches in (("Ошибки на ручном тексте", manual_errors),
                           ("Новые ошибки после распознавания", new_errors)):
        lines.append(f"{title}: {', '.join(row['clip_id'] for row in matches) or 'нет'}.")
    lines.append(f"Голоса test, представленные в train: {', '.join(sorted(train_voices & test_voices)) or 'нет'}.")
    unseen = sorted(test_voices - train_voices)
    if unseen:
        lines.append(f"Голоса test, отсутствующие в train: {', '.join(unseen)}.")
        lines.append("Общие метрики относятся ко всем тестовым записям.")
    else:
        lines.append("Все тестовые дикторы есть в train. Качество на новых голосах не оценивалось.")
    return "\n".join(lines) + "\n"


def write_results(data_dir, rows, counts, predictions, model_dir, team):
    from sklearn.metrics import confusion_matrix, f1_score

    actual = [row["category"] for row in predictions]
    results = {}
    for run in ("manual", "asr"):
        predicted = [row[f"pred_{run}"] for row in predictions]
        results[run] = (
            f1_score(actual, predicted, labels=CLASSES, average="macro", zero_division=0),
            confusion_matrix(actual, predicted, labels=CLASSES),
        )

    report = format_report(rows, counts, predictions, results, model_dir, team)
    with TemporaryDirectory(prefix="lab4-", dir=data_dir) as temporary:
        staging = Path(temporary)
        with (staging / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=PREDICTION_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(predictions)
        for run, (_, matrix) in results.items():
            with (staging / f"confusion_{run}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("true_category", *CLASSES))
                writer.writerows((category, *row) for category, row in zip(CLASSES, matrix, strict=True))
        (staging / "report.txt").write_text(report, encoding="utf-8-sig")
        for filename in ("predictions.csv", "confusion_manual.csv", "confusion_asr.csv", "report.txt"):
            (staging / filename).replace(data_dir / filename)


def main():
    parser = argparse.ArgumentParser(description="ЛР № 4, вариант 03 «Доставка посылок»")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Папка с CSV и audio")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Папка модели Vosk")
    parser.add_argument("--team", default="Не указаны", help="Группа и участники для отчёта")
    parser.add_argument("--validate-only", action="store_true", help="Только проверка датасета")
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()

    try:
        rows, counts = validate_dataset(data_dir)
        print("Проверка пройдена. Категория, train, test:")
        for category in CLASSES:
            print(f"{category:9} {counts[category, 'train']:5} {counts[category, 'test']:5}")
        if args.validate_only:
            return

        from vosk import Model, SetLogLevel

        model_dir = args.model.resolve()
        if not all((model_dir / name).is_dir() for name in ("am", "conf")):
            raise ValueError(f"Модель не найдена: {model_dir}. Нужна папка с каталогами am и conf.")
        SetLogLevel(-1)
        try:
            model = Model(str(model_dir))
        except Exception as error:
            raise ValueError(f"Vosk не загрузил модель {model_dir}: {error}") from error

        train = [row for row in rows if row["split"] == "train"]
        test = [row for row in rows if row["split"] == "test"]
        automatic_texts = [transcribe(data_dir / row["wav_path"], model) for row in test]
        predictions = predict(train, test, automatic_texts)
        write_results(data_dir, rows, counts, predictions, model_dir, args.team)
        print(f"Предсказания, матрицы ошибок и отчёт записаны в {data_dir}")
    except (OSError, ValueError, csv.Error, ImportError, wave.Error) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
