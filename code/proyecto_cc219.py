"""Minería de texto para recomendación, estrellas y departamento de una reseña."""

# === IMPORTACIONES Y PARÁMETROS ===
import argparse
import hashlib
import html
import io
import json
import platform
import re
import unicodedata
import urllib.request
import zipfile
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

SEED = 42
SOURCE = "https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews"
DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download/nicapotato/womens-ecommerce-clothing-reviews"
EXPECTED_SHA256 = "bd93cc515747ad1f87b8bc863c9e40da758509e6db6506a96d06976e61e36ee0"
REQUIRED = [
    "Clothing ID", "Age", "Title", "Review Text", "Rating", "Recommended IND",
    "Positive Feedback Count", "Division Name", "Department Name", "Class Name",
]
TASKS = {
    "recomendacion": ("Recommended IND", [0, 1]),
    "calificacion": ("Rating", [1, 2, 3, 4, 5]),
    "departamento": ("Department Name", ["Bottoms", "Dresses", "Intimate", "Jackets", "Tops", "Trend"]),
}
BASELINE = "Mayoría"
ESTIMATORS = {
    BASELINE: DummyClassifier(strategy="most_frequent"),
    "Naive Bayes": MultinomialNB(alpha=1.0),
    "Regresión logística": LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED,
    ),
    "SVM lineal": LinearSVC(
        C=1.0, class_weight="balanced", dual="auto", max_iter=5000, random_state=SEED,
    ),
}
NAVY = "#1B3553"
TEAL = "#087E78"
CORAL = "#B75643"

# === CARGA Y PREPARACIÓN ===
def hash_archivo(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def descargar(path):
    """Recupera el CSV original publicado en Kaggle si no está disponible localmente."""
    try:
        with urllib.request.urlopen(DOWNLOAD, timeout=60) as response:
            content = response.read()
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(names) != 1:
                raise ValueError("La descarga no contiene exactamente un CSV.")
            csv = archive.read(names[0])
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise RuntimeError(f"Descarga el CSV desde {SOURCE} y colócalo en {path}.") from exc
    if hashlib.sha256(csv).hexdigest() != EXPECTED_SHA256:
        raise ValueError("La descarga no coincide con la versión del conjunto de datos del proyecto.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(csv)


def directorio_datos(ubicacion):
    for base in (ubicacion, ubicacion.parent):
        for name in ("Dataset", "data"):
            folder = base / name
            if (folder / "reviews_original.csv").is_file():
                return folder
    return ubicacion / "data"


def guardar_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def normalizar_texto(value):
    """Conserva apóstrofos y negaciones del texto en inglés."""
    text = html.unescape(unicodedata.normalize("NFKC", value))
    text = text.lower().replace("’", "'").replace("‘", "'")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def cargar_y_preparar(input_path, output):
    checksum = hash_archivo(input_path)
    if checksum != EXPECTED_SHA256:
        raise ValueError("El SHA-256 del CSV difiere del original del proyecto.")
    raw = pd.read_csv(input_path)
    missing = set(REQUIRED) - set(raw.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {sorted(missing)}")
    audit = pd.DataFrame({
        "variable": raw.columns, "tipo": raw.dtypes.astype(str).values,
        "nulos": raw.isna().sum().values, "porcentaje_nulos": raw.isna().mean().values * 100,
    })
    clean = raw.rename(columns={"Unnamed: 0": "review_id"}).copy()
    if clean.review_id.isna().any() or clean.review_id.duplicated().any():
        raise ValueError("El identificador de reseña debe ser único y estar completo.")
    if clean["Clothing ID"].isna().any():
        raise ValueError("Los identificadores de producto deben estar completos.")

    stages = [{"etapa": "Carga original", "eliminadas": 0, "restantes": len(raw)}]
    excluded = []

    def descartar(mask, motivo):
        nonlocal clean
        excluded.append(clean.loc[mask, ["review_id"]].assign(motivo=motivo))
        clean = clean.loc[~mask].copy()
        stages.append({"etapa": motivo, "eliminadas": int(mask.sum()), "restantes": len(clean)})

    descartar(clean["Review Text"].fillna("").str.strip().eq(""), "Texto ausente o vacío")
    invalid = ~clean.Rating.isin(TASKS["calificacion"][1]) | ~clean["Recommended IND"].isin([0, 1])
    descartar(invalid, "Etiqueta numérica inválida")
    clean["texto_limpio"] = clean["Review Text"].map(normalizar_texto)
    descartar(clean.texto_limpio.eq(""), "Texto vacío tras normalizar")
    duplicate_exact = int(clean[REQUIRED].duplicated().sum())
    duplicate_text = int(clean.texto_limpio.duplicated().sum())
    targets = [target for target, _ in TASKS.values()]
    variations = clean.groupby("texto_limpio")[targets].nunique(dropna=False)
    conflicts = variations.index[variations.gt(1).any(axis=1)]
    descartar(clean.texto_limpio.isin(conflicts), "Texto idéntico con etiquetas contradictorias")
    descartar(clean.texto_limpio.duplicated(), "Texto normalizado repetido")
    clean["Title"] = clean["Title"].fillna("")
    clean["n_palabras"] = clean.texto_limpio.str.split().str.len()
    clean["n_caracteres"] = clean["Review Text"].str.len()
    clean["apta_departamento"] = clean["Department Name"].notna()

    output.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output / "auditoria_columnas.csv", index=False)
    pd.DataFrame(stages).to_csv(output / "balance_limpieza.csv", index=False)
    pd.concat(excluded, ignore_index=True).to_csv(output / "filas_excluidas.csv", index=False)
    guardar_json(output / "origen.json", {
        "fuente": SOURCE, "sha256_original": checksum,
        "filas_originales": len(raw), "columnas_originales": len(raw.columns),
        "duplicados_exactos_excedentes": duplicate_exact,
        "textos_normalizados_excedentes": duplicate_text,
        "grupos_textuales_en_conflicto": len(conflicts),
        "filas_limpias": len(clean), "filas_con_departamento": int(clean.apta_departamento.sum()),
        "versiones": {
            "Python": platform.python_version(), "pandas": pd.__version__, "NumPy": np.__version__,
            "scikit-learn": sklearn.__version__, "Matplotlib": matplotlib.__version__,
        },
    })
    return raw, clean, audit, pd.DataFrame(stages)


def separar_productos(clean, data_dir, output):
    # Se reserva el 20 % de los productos, no el 20 % exacto de las reseñas.
    groups = clean["Clothing ID"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_idx, test_idx = next(splitter.split(clean, groups=groups))
    clean = clean.copy()
    clean["particion"] = np.where(np.isin(np.arange(len(clean)), test_idx), "prueba", "entrenamiento")
    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])
    if train_groups & test_groups:
        raise ValueError("Se encontraron productos compartidos entre entrenamiento y prueba.")
    split = (clean.groupby("particion").agg(
        resenas=("review_id", "size"), productos=("Clothing ID", "nunique"),
        con_departamento=("apta_departamento", "sum"),
    ).reset_index())
    clean.to_csv(data_dir / "reviews_limpias.csv", index=False)
    split.to_csv(output / "particiones.csv", index=False)
    return clean, split


# === EXPLORACIÓN Y VISUALIZACIÓN ===
def configurar_graficos():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": NAVY, "axes.titlecolor": NAVY, "text.color": NAVY,
    })


def guardar_figura(fig, path):
    fig.savefig(path, dpi=175, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def graficar_balance(distributions, path):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.55), layout="constrained")
    for ax, (title, counts) in zip(axes, distributions.items()):
        names = [str(label) for label in counts.index]
        if title == "Recomendación":
            names = ["No", "Sí"]
        bars = ax.barh(names, counts.values, color=[CORAL if n == min(counts) else TEAL for n in counts])
        ax.bar_label(bars, labels=[f"{n:,}".replace(",", " ") for n in counts], padding=4, fontsize=9)
        ax.set(xlim=(0, counts.max() * 1.27), title=title, xlabel="Reseñas")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.14)
        ax.set_axisbelow(True)
    guardar_figura(fig, path)


def explorar(clean, output):
    figures = output / "graficos"
    figures.mkdir(exist_ok=True)
    ratings = clean.Rating.value_counts().sort_index()
    rec = clean["Recommended IND"].value_counts().sort_index()
    dept = clean["Department Name"].value_counts()
    distributions = {"Recomendación": rec, "Calificación": ratings, "Departamento": dept}
    for (task, _), counts in zip(TASKS.items(), distributions.values()):
        counts.to_frame("cantidad").assign(porcentaje=counts / counts.sum() * 100).to_csv(
            output / f"distribucion_{task}.csv", index_label="clase",
        )
    graficar_balance(distributions, figures / "01_balance.png")

    lengths = clean.n_palabras.describe(percentiles=[.25, .5, .75, .95])
    lengths.to_csv(output / "longitud.csv", header=["palabras"])
    fig, ax = plt.subplots(figsize=(7.0, 3.5), layout="constrained")
    ax.hist(clean.n_palabras, bins=np.arange(0, 122, 4), color=TEAL, edgecolor="white")
    ax.axvline(lengths["50%"], color=CORAL, linestyle="--", label=f"Mediana = {lengths['50%']:.0f}")
    ax.set(xlabel="Palabras por reseña", ylabel="Reseñas")
    ax.legend(frameon=False)
    guardar_figura(fig, figures / "02_longitud.png")

    cross = pd.crosstab(clean.Rating, clean["Recommended IND"])
    cross.to_csv(output / "calificacion_recomendacion.csv")
    proportions = cross.div(cross.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(7.0, 3.5), layout="constrained")
    ax.bar(proportions.index, proportions[0], label="No recomienda", color=CORAL)
    bars = ax.bar(proportions.index, proportions[1], bottom=proportions[0], label="Sí recomienda", color=TEAL)
    ax.bar_label(bars, labels=[f"{v:.1f} %".replace(".", ",") for v in proportions[1]],
                 label_type="center", color="white", fontweight="bold")
    ax.set(xticks=ratings.index, xlabel="Estrellas observadas", ylabel="% dentro de la calificación", ylim=(0, 119))
    ax.legend(frameon=False, loc="upper center", ncol=2)
    guardar_figura(fig, figures / "03_cruce.png")

    train = clean.loc[clean.particion.eq("entrenamiento"), "texto_limpio"]
    stops = sorted(set(ENGLISH_STOP_WORDS) - {"no", "not", "never", "nor"})
    vectorizer = CountVectorizer(stop_words=stops, binary=True, min_df=2)
    matrix = vectorizer.fit_transform(train)
    counts = np.asarray(matrix.sum(axis=0)).ravel()
    words = pd.Series(counts, index=vectorizer.get_feature_names_out()).nlargest(15)
    words.rename("documentos_entrenamiento").to_csv(output / "terminos_frecuentes.csv", index_label="termino")
    fig, ax = plt.subplots(figsize=(7.0, 4.0), layout="constrained")
    ax.barh(words.index[::-1], words.values[::-1], color=TEAL)
    ax.set(xlabel="Reseñas de entrenamiento que contienen el término")
    guardar_figura(fig, figures / "04_terminos.png")
    return distributions, lengths, cross, words


# === VALIDACIÓN Y PRUEBA ===
def vector_tfidf():
    # El patrón admite tokens de un carácter y conserva contracciones como don't.
    return TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, sublinear_tf=True, norm="l2",
        lowercase=False, token_pattern=r"(?u)\b[a-z0-9]+(?:'[a-z0-9]+)*\b",
    )


def medir(task, labels, actual, pred):
    scores = {
        "f1_macro": f1_score(actual, pred, labels=labels, average="macro", zero_division=0),
        "accuracy": accuracy_score(actual, pred),
    }
    if task == "calificacion":
        scores["mae_estrellas"] = mean_absolute_error(actual, pred)
    return scores


def graficar_confusion(task, labels, matrix, path):
    proportions = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.15, 4.5), layout="constrained")
    heat = ax.imshow(proportions, cmap="Blues", vmin=0, vmax=1)
    ticks = labels if task != "recomendacion" else ["No", "Sí"]
    ax.set_xticks(range(len(labels)), ticks, rotation=23, ha="right")
    ax.set_yticks(range(len(labels)), ticks)
    ax.set(xlabel="Predicción", ylabel="Etiqueta real")
    for i, j in np.ndindex(matrix.shape):
        value = proportions[i, j]
        ax.text(j, i, f"{matrix[i, j]}\n{value:.0%}", ha="center", va="center",
                color="white" if value > 0.55 else NAVY, fontsize=9)
    fig.colorbar(heat, ax=ax, label="Proporción dentro de la clase real", fraction=.04)
    guardar_figura(fig, path)


def entrenar_y_evaluar(clean, output):
    """El conjunto de prueba se puntúa con el ganador de validación y la referencia."""
    models_dir = output / "modelos"
    models_dir.mkdir(exist_ok=True)
    cv_rows, support_rows, test_rows, per_class_rows, test_predictions, examples = [], [], [], [], [], []
    trained = {}

    for task, (target, labels) in TASKS.items():
        known = clean.loc[clean[target].notna()]
        train = known.loc[known.particion.eq("entrenamiento")]
        test = known.loc[known.particion.eq("prueba")]
        x_train, y_train = train.texto_limpio, train[target]
        x_test, y_test = test.texto_limpio, test[target]
        groups = train["Clothing ID"]
        if set(y_train.unique()) != set(labels) or set(y_test.unique()) != set(labels):
            raise ValueError(f"La partición de {task} debe cubrir todas las clases.")

        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        fold_rows = []
        for fold, (left, right) in enumerate(folds.split(x_train, y_train, groups), start=1):
            y_fit, y_val = y_train.iloc[left], y_train.iloc[right]
            if set(groups.iloc[left]) & set(groups.iloc[right]):
                raise ValueError(f"Hay productos compartidos en el pliegue {fold} de {task}.")
            if set(y_fit.unique()) != set(labels):
                raise ValueError(f"El entrenamiento del pliegue {fold} de {task} omite alguna clase.")
            for label in labels:
                support_rows.append({
                    "tarea": task, "pliegue": fold, "clase": label,
                    "soporte_entrenamiento": int(y_fit.eq(label).sum()),
                    "soporte_validacion": int(y_val.eq(label).sum()),
                    "productos_entrenamiento": groups.iloc[left].nunique(),
                    "productos_validacion": groups.iloc[right].nunique(),
                })

            # El vocabulario y el IDF se ajustan de nuevo con la porción de ajuste de cada pliegue.
            vectorizer = vector_tfidf()
            x_fit = vectorizer.fit_transform(x_train.iloc[left])
            x_val = vectorizer.transform(x_train.iloc[right])
            for name, estimator in ESTIMATORS.items():
                model = clone(estimator).fit(x_fit, y_fit)
                pred = model.predict(x_val)
                fold_rows.append({
                    "tarea": task, "modelo": name, "pliegue": fold,
                    **medir(task, labels, y_val, pred),
                })
        cv_rows.extend(fold_rows)
        average = (pd.DataFrame(fold_rows).groupby("modelo")[["f1_macro", "accuracy"]]
                   .mean().sort_values(["f1_macro", "accuracy"], ascending=False))
        winner = average.index[0]
        for name in dict.fromkeys([winner, BASELINE]):
            model = make_pipeline(vector_tfidf(), clone(ESTIMATORS[name])).fit(x_train, y_train)
            pred = model.predict(x_test)
            test_rows.append({
                "tarea": task, "modelo": name, "seleccionado": name == winner,
                "n_prueba": len(y_test), **medir(task, labels, y_test, pred),
            })
            if name == winner:
                trained[task] = model
                joblib.dump(model, models_dir / f"{task}.joblib", compress=3)
                matrix = confusion_matrix(y_test, pred, labels=labels)
                pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
                    output / f"matriz_{task}.csv", index_label="real / prediccion",
                )
                graficar_confusion(task, labels, matrix, output / "graficos" / f"confusion_{task}.png")
                precision, recall, f1, support = precision_recall_fscore_support(
                    y_test, pred, labels=labels, zero_division=0,
                )
                for label, p, r, f, n in zip(labels, precision, recall, f1, support):
                    per_class_rows.append({
                        "tarea": task, "clase": label, "precision": p, "recall": r, "f1": f, "soporte": n,
                    })
                cases = test[["review_id", "Clothing ID", "Review Text", "n_palabras"]].assign(
                    tarea=task, real=y_test.to_numpy(), prediccion=pred,
                    acierto=y_test.to_numpy() == pred,
                )
                test_predictions.append(cases.drop(columns=["Review Text", "n_palabras"]))
                # Un acierto y un error reales, con la menor clase de interés cuando es posible.
                focus = {"recomendacion": 0, "calificacion": 3, "departamento": "Tops"}[task]
                for correct in [True, False]:
                    subset = cases.loc[cases.acierto.eq(correct) & cases.real.eq(focus)]
                    subset = subset.loc[subset.n_palabras.between(10, 36)]
                    if subset.empty:
                        subset = cases.loc[cases.acierto.eq(correct)]
                    examples.append(subset.iloc[[0]])
        print(f"{task}: {winner} por validación | {len(y_test):,} reseñas en prueba")

    cv = pd.DataFrame(cv_rows)
    cv.to_csv(output / "validacion_por_pliegue.csv", index=False)
    summary = cv.groupby(["tarea", "modelo"], sort=False).agg(
        f1_macro_cv=("f1_macro", "mean"),
        f1_macro_sd=("f1_macro", "std"),
        accuracy_cv=("accuracy", "mean"),
        mae_cv=("mae_estrellas", "mean"),
    ).reset_index()
    scores = pd.DataFrame(test_rows)
    classes = pd.DataFrame(per_class_rows)
    predictions = pd.concat(test_predictions, ignore_index=True)
    examples = pd.concat(examples, ignore_index=True).drop(columns="n_palabras")
    summary.to_csv(output / "validacion_resumen.csv", index=False)
    scores.to_csv(output / "metricas_prueba.csv", index=False)
    classes.to_csv(output / "metricas_por_clase.csv", index=False)
    predictions.to_csv(output / "predicciones_prueba.csv", index=False)
    examples.to_csv(output / "ejemplos_prueba.csv", index=False)
    pd.DataFrame(support_rows).to_csv(output / "soporte_validacion.csv", index=False)
    return trained, summary, scores, classes, predictions, examples


# === ANÁLISIS DE ERRORES Y DEMOSTRACIÓN ===
def analizar_errores(clean, predictions, output):
    stars = predictions.loc[predictions.tarea.eq("calificacion")].copy()
    distance = (stars.real.astype(int) - stars.prediccion.astype(int)).abs()
    error_counts = distance.value_counts().reindex(range(5), fill_value=0).sort_index()
    stars_errors = pd.DataFrame({"distancia": error_counts.index, "cantidad": error_counts.to_numpy()})
    stars_errors["proporcion"] = stars_errors.cantidad / len(stars)
    stars_errors.to_csv(output / "distancia_estrellas.csv", index=False)

    # Coincidencia literal con el nombre del departamento observado o una variante singular.
    # Es un análisis descriptivo posterior a la prueba y usa la etiqueta real para formar grupos.
    terms = {
        "Bottoms": r"bottoms?", "Dresses": r"dress(?:es)?", "Intimate": r"intimates?",
        "Jackets": r"jackets?", "Tops": r"tops?", "Trend": r"trends?",
    }
    departments = predictions.loc[predictions.tarea.eq("departamento")].merge(
        clean[["review_id", "texto_limpio"]], on="review_id", validate="one_to_one",
    )
    departments["menciona_departamento"] = [
        bool(re.search(rf"\b(?:{terms[label]})\b", text))
        for label, text in zip(departments.real, departments.texto_limpio)
    ]
    mentions = departments.groupby("menciona_departamento").acierto.agg(
        resenas="size", aciertos="sum", accuracy="mean",
    ).reset_index()
    mentions.to_csv(output / "mencion_departamento.csv", index=False)
    return stars_errors, mentions


def cargar_modelos(output):
    """Lee los artefactos generados por este proyecto en el mismo entorno de Python."""
    return {task: joblib.load(output / "modelos" / f"{task}.joblib") for task in TASKS}


def predecir_reseñas(modelos, textos):
    normalized = [normalizar_texto(text) for text in textos]
    if any(not text for text in normalized):
        raise ValueError("Cada reseña debe contener texto utilizable en inglés.")
    result = pd.DataFrame({"reseña": textos})
    for task, model in modelos.items():
        result[task] = model.predict(normalized)
    result["recomendacion"] = result.recomendacion.map({0: "No recomienda", 1: "Sí recomienda"})
    return result


DEMO = [
    "I love this dress. It fits perfectly and the fabric feels soft. I would buy it again.",
    "This jacket looked nice online, but the sleeves were too tight and I returned it.",
]


# === EJECUCIÓN DESDE TERMINAL ===
def main():
    code_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=directorio_datos(code_dir))
    parser.add_argument("--resultados", type=Path, default=code_dir / "resultados")
    parser.add_argument("--texto", action="append", help="Reseña en inglés. Puede repetirse.")
    args = parser.parse_args()

    if args.texto:
        print(predecir_reseñas(cargar_modelos(args.resultados), args.texto).to_string(index=False))
        return

    original = args.datos / "reviews_original.csv"
    if not original.exists():
        descargar(original)
    configurar_graficos()
    _, clean, _, _ = cargar_y_preparar(original, args.resultados)
    clean, split = separar_productos(clean, args.datos, args.resultados)
    print(split.to_string(index=False))
    explorar(clean, args.resultados)
    with threadpool_limits(limits=1):
        models, _, scores, _, predictions, _ = entrenar_y_evaluar(clean, args.resultados)
    analizar_errores(clean, predictions, args.resultados)
    print(scores.round(4).to_string(index=False))
    demo = predecir_reseñas(models, DEMO)
    demo.to_csv(args.resultados / "demostracion.csv", index=False)
    print(demo.to_string(index=False))


if __name__ == "__main__":
    main()
