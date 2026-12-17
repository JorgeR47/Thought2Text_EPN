"""[EPN] Evaluación y análisis de métricas de rendimiento para Thought2Text.

Lee un archivo CSV de resultados generado por inference.py (por ejemplo,
eval/mistral_results.csv), calcula las métricas de clasificación de la Etapa 1
(objeto esperado vs. predicho) y las métricas NLG de las Etapas 2 y 3 (captions)
usando las mismas definiciones de eval/metrics_based_evaluation_notebook.ipynb
para garantizar comparabilidad directa con los resultados del artículo
(eval/results/Results.ods).

Uso:
    python eval/evaluate_results.py \
        --csv eval/mistral_results.csv \
        --output_dir eval/analysis_mistral
"""

import argparse
import json
import os
import re
import statistics
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
from nltk.tokenize import word_tokenize
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from nltk.translate.meteor_score import single_meteor_score
from rouge import Rouge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

warnings.filterwarnings("ignore", category=UserWarning)

# Baseline oficial del artículo (eval/results/Results.ods -> Mistral-7B-v0.3_ALL)
PAPER_BASELINES = {
    "Mistral-7B-v0.3_ALL": {
        "Mean BLEU Score": 0.061,
        "Mean BLEU Unigram Score": 0.260,
        "Mean ROUGE-1": 0.306,
        "Mean ROUGE-2": 0.088,
        "Mean ROUGE-l": 0.280,
        "Mean Meteor Score": 0.262,
        "Mean BERTScore": 0.893,
    },
    "Llama-3-8B-ALL": {
        "Mean BLEU Score": 0.055,
        "Mean BLEU Unigram Score": 0.255,
        "Mean ROUGE-1": 0.300,
        "Mean ROUGE-2": 0.081,
        "Mean ROUGE-l": 0.266,
        "Mean Meteor Score": 0.263,
        "Mean BERTScore": 0.891,
    },
    "Qwen2.5-7B-ALL": {
        "Mean BLEU Score": 0.037,
        "Mean BLEU Unigram Score": 0.227,
        "Mean ROUGE-1": 0.264,
        "Mean ROUGE-2": 0.046,
        "Mean ROUGE-l": 0.228,
        "Mean Meteor Score": 0.211,
        "Mean BERTScore": 0.882,
    },
}


def ensure_nltk_resources():
    """Descarga los recursos de NLTK requeridos si aún no están presentes."""
    for pkg, path in [
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


def read_result_csv(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    if df.columns[0].startswith("Unnamed") or df.columns[0] == "":
        df = df.drop(df.columns[0], axis=1)
    return df


def clean_text(text: str) -> str:
    """Limpieza idéntica a eval/metrics_based_evaluation_notebook.ipynb."""
    regex = r"[^a-zA-Z0-9.,!?;:'\"()\[\]{}\-\s]"
    cleaned_text = re.sub(regex, "", str(text))
    lines = re.split(r"(?<=[.!?]) +", cleaned_text)

    seen = set()
    unique_lines = []
    for line in lines:
        cleaned_line = re.sub(r"\s+", " ", line).strip()
        if cleaned_line and cleaned_line not in seen:
            seen.add(cleaned_line)
            unique_lines.append(cleaned_line)

    unique_lines = unique_lines[:1]
    return " ".join(unique_lines)


def cleanup_pred_captions(predicted_captions: pd.Series) -> list[str]:
    predicted_captions = predicted_captions.fillna("")
    clean_captions = []
    for caption in predicted_captions:
        clean_caption = "No response."
        if str(caption).strip():
            candidate = clean_text(caption)
            if candidate.strip() and re.search(r"[a-zA-Z0-9]", candidate):
                clean_caption = candidate
        if len(clean_caption) <= 1:
            clean_caption = "No response."
        clean_captions.append(clean_caption)
    return clean_captions


def compute_bleu(reference: list[str], candidate: list[str]) -> tuple[float, float]:
    ref_tok = [[r.split()] for r in reference]
    cand_tok = [c.split() for c in candidate]
    smoothing = SmoothingFunction().method4
    scores = [
        corpus_bleu([r], [c], smoothing_function=smoothing)
        for r, c in zip(ref_tok, cand_tok)
    ]
    return round(float(np.mean(scores)), 3), round(float(np.std(scores)), 3)


def compute_bleu_unigram(
    reference: list[str], candidate: list[str]
) -> tuple[float, float]:
    ref_tok = [[r.split()] for r in reference]
    cand_tok = [c.split() for c in candidate]
    smoothing = SmoothingFunction().method4
    weights = (1, 0, 0, 0)
    scores = [
        corpus_bleu([r], [c], smoothing_function=smoothing, weights=weights)
        for r, c in zip(ref_tok, cand_tok)
    ]
    return round(float(np.mean(scores)), 3), round(float(np.std(scores)), 3)


def compute_rouge(
    reference: list[str], candidate: list[str]
) -> tuple[float, float, float, float, float, float]:
    rouge = Rouge()
    r1, r2, rl = [], [], []
    for ref, cand in zip(reference, candidate):
        safe_cand = cand if re.search(r"[a-zA-Z0-9]", cand) else "No response"
        safe_ref = ref if re.search(r"[a-zA-Z0-9]", ref) else "No response"
        score = rouge.get_scores(safe_cand, safe_ref, avg=True)
        r1.append(score["rouge-1"]["f"])
        r2.append(score["rouge-2"]["f"])
        rl.append(score["rouge-l"]["f"])
    return (
        round(float(np.mean(r1)), 3),
        round(float(np.mean(r2)), 3),
        round(float(np.mean(rl)), 3),
        round(float(np.std(r1)), 3),
        round(float(np.std(r2)), 3),
        round(float(np.std(rl)), 3),
    )


def compute_meteor_scores(
    reference: list[str], candidate: list[str]
) -> tuple[float, float]:
    tokenized_cands = [
        word_tokenize(c.replace("<s>", "").replace("</s>", "").strip())
        for c in candidate
    ]
    tokenized_refs = [word_tokenize(r) for r in reference]
    scores = [
        single_meteor_score(ref, cand)
        for ref, cand in zip(tokenized_refs, tokenized_cands)
    ]
    mean_val = sum(scores) / len(scores)
    std_val = statistics.stdev(scores) if len(scores) > 1 else 0.0
    return round(float(mean_val), 3), round(float(std_val), 3)


def compute_bert_score(
    reference: list[str], candidate: list[str]
) -> tuple[float, float] | None:
    try:
        import bert_score
    except ImportError:
        return None
    _, _, f1 = bert_score.score(candidate, reference, lang="en", verbose=False)
    return round(float(f1.mean().item()), 3), round(float(f1.std().item()), 3)


def compute_nlg_metrics(
    references: list[str], candidates: list[str], with_bertscore: bool = False
) -> dict:
    results = {}
    bleu_m, bleu_sd = compute_bleu(references, candidates)
    results["Mean BLEU Score"] = bleu_m
    results["SD BLEU Score"] = bleu_sd

    bleu1_m, bleu1_sd = compute_bleu_unigram(references, candidates)
    results["Mean BLEU Unigram Score"] = bleu1_m
    results["SD BLEU Unigram Score"] = bleu1_sd

    r1_m, r2_m, rl_m, r1_sd, r2_sd, rl_sd = compute_rouge(references, candidates)
    results["Mean ROUGE-1"] = r1_m
    results["SD ROUGE-1"] = r1_sd
    results["Mean ROUGE-2"] = r2_m
    results["SD ROUGE-2"] = r2_sd
    results["Mean ROUGE-l"] = rl_m
    results["SD ROUGE-l"] = rl_sd

    meteor_m, meteor_sd = compute_meteor_scores(references, candidates)
    results["Mean Meteor Score"] = meteor_m
    results["SD Meteor Score"] = meteor_sd

    if with_bertscore:
        bs = compute_bert_score(references, candidates)
        if bs is not None:
            results["Mean BERTScore"] = bs[0]
            results["SD BERTScore"] = bs[1]
        else:
            results["Mean BERTScore"] = None
            results["SD BERTScore"] = None

    return results


def compute_classification_metrics(
    y_true: pd.Series, y_pred: pd.Series
) -> tuple[dict, pd.DataFrame, list[dict], np.ndarray, list[str]]:
    labels = sorted(set(y_true.unique()) | set(y_pred.unique()))
    acc = accuracy_score(y_true, y_pred)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    per_class_df = pd.DataFrame(
        {
            "Clase": labels,
            "Precision": np.round(p_cls, 4),
            "Recall": np.round(r_cls, 4),
            "F1": np.round(f1_cls, 4),
            "Soporte": sup_cls.astype(int),
        }
    ).sort_values("F1", ascending=False, ignore_index=True)

    # Pares de confusión más frecuentes (cuando Expected != Predicted)
    conf_pairs = Counter(
        (t, p) for t, p in zip(y_true, y_pred) if t != p
    ).most_common(10)
    top_confusions = [
        {"esperado": t, "predicho": p, "errores": c} for (t, p), c in conf_pairs
    ]

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    summary = {
        "Total Ejemplos": int(len(y_true)),
        "Total Clases": int(len(labels)),
        "Aciertos Objeto": int((y_true == y_pred).sum()),
        "Errores Objeto": int((y_true != y_pred).sum()),
        "Accuracy Objeto": round(float(acc), 4),
        "Precision Macro": round(float(p_macro), 4),
        "Recall Macro": round(float(r_macro), 4),
        "F1 Macro": round(float(f1_macro), 4),
        "Precision Weighted": round(float(p_w), 4),
        "Recall Weighted": round(float(r_w), 4),
        "F1 Weighted": round(float(f1_w), 4),
    }
    return summary, per_class_df, top_confusions, cm, labels


def save_plots(
    output_dir: Path,
    nlg_all: dict,
    nlg_correct: dict,
    nlg_incorrect: dict,
    per_class_df: pd.DataFrame,
    cm: np.ndarray,
    labels: list[str],
    baseline_name: str,
):
    sns.set_theme(style="whitegrid")

    # 1. Comparación con el baseline del paper
    metric_keys = [
        ("Mean BLEU Score", "BLEU-4"),
        ("Mean BLEU Unigram Score", "BLEU-1"),
        ("Mean ROUGE-1", "ROUGE-1"),
        ("Mean ROUGE-2", "ROUGE-2"),
        ("Mean ROUGE-l", "ROUGE-L"),
        ("Mean Meteor Score", "METEOR"),
    ]
    if nlg_all.get("Mean BERTScore") is not None:
        metric_keys.append(("Mean BERTScore", "BERTScore"))

    baseline = PAPER_BASELINES.get(baseline_name)
    if baseline:
        x = np.arange(len(metric_keys))
        width = 0.36
        ours_vals = [nlg_all[k] for k, _ in metric_keys]
        paper_vals = [baseline[k] for k, _ in metric_keys]

        fig, ax = plt.subplots(figsize=(10, 5.2))
        b1 = ax.bar(x - width / 2, ours_vals, width, label="EPN (mistral_results.csv)", color="#2563eb")
        b2 = ax.bar(x + width / 2, paper_vals, width, label=f"Paper ({baseline_name})", color="#94a3b8")
        ax.set_ylabel("Puntuación (0 - 1)")
        ax.set_title(f"Comparación de métricas NLG: EPN vs. {baseline_name}")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metric_keys])
        ax.set_ylim(0, max(max(ours_vals), max(paper_vals)) * 1.18)
        ax.legend()
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
        fig.tight_layout()
        fig.savefig(output_dir / "paper_comparison.png", dpi=180)
        plt.close(fig)

    # 2. Métricas NLG: Objeto correcto vs. incorrecto
    x = np.arange(len(metric_keys))
    width = 0.36
    corr_vals = [nlg_correct[k] for k, _ in metric_keys]
    incorr_vals = [nlg_incorrect[k] for k, _ in metric_keys]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    b1 = ax.bar(x - width / 2, corr_vals, width, label="Objeto predicho correcto (Etapa 1 OK)", color="#16a34a")
    b2 = ax.bar(x + width / 2, incorr_vals, width, label="Objeto predicho incorrecto (Etapa 1 Error)", color="#dc2626")
    ax.set_ylabel("Puntuación (0 - 1)")
    ax.set_title("Impacto de la Etapa 1 (EEG Encoder) en las métricas de generación de texto")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metric_keys])
    ax.set_ylim(0, max(max(corr_vals), max(incorr_vals)) * 1.18)
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    fig.tight_layout()
    fig.savefig(output_dir / "correct_vs_incorrect_nlg.png", dpi=180)
    plt.close(fig)

    # 3. F1 por clase (40 clases)
    ordered = per_class_df.sort_values("F1", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 11))
    colors = ["#dc2626" if v < 0.4 else "#eab308" if v < 0.6 else "#16a34a" for v in ordered["F1"]]
    ax.barh(ordered["Clase"], ordered["F1"], color=colors)
    ax.axvline(per_class_df["F1"].mean(), color="#1e293b", linestyle="--", linewidth=1.2, label=f"F1 Macro ({per_class_df['F1'].mean():.3f})")
    ax.set_xlabel("F1-Score")
    ax.set_title("Rendimiento por clase de objeto (Etapa 1 — 40 clases)")
    ax.set_xlim(0, 1.0)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_dir / "f1_per_class.png", dpi=180)
    plt.close(fig)

    # 4. Matriz de confusión 40x40
    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(
        cm,
        xticklabels=labels,
        yticklabels=labels,
        cmap="Blues",
        square=True,
        cbar_kws={"shrink": 0.75},
        ax=ax,
    )
    ax.set_xlabel("Objeto Predicho")
    ax.set_ylabel("Objeto Esperado")
    ax.set_title("Matriz de Confusión — Clasificación de Objetos desde EEG (40 clases)")
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def write_markdown_report(
    output_dir: Path,
    csv_path: str,
    clf_summary: dict,
    nlg_all: dict,
    nlg_correct: dict,
    nlg_incorrect: dict,
    per_class_df: pd.DataFrame,
    top_confusions: list[dict],
    baseline_name: str,
):
    baseline = PAPER_BASELINES.get(baseline_name, {})
    lines = [
        f"# Reporte de Métricas de Rendimiento — `{Path(csv_path).name}`",
        "",
        "## 1. Rendimiento de Clasificación de Objetos (Etapa 1 — EEG Encoder)",
        "",
        "| Métrica | Valor |",
        "| --- | ---: |",
        f"| Total de ejemplos evaluados | {clf_summary['Total Ejemplos']} |",
        f"| Total de clases | {clf_summary['Total Clases']} |",
        f"| Aciertos / Errores | {clf_summary['Aciertos Objeto']} / {clf_summary['Errores Objeto']} |",
        f"| **Accuracy global** | **{clf_summary['Accuracy Objeto']*100:.2f}%** |",
        f"| Precision (Macro / Weighted) | {clf_summary['Precision Macro']:.4f} / {clf_summary['Precision Weighted']:.4f} |",
        f"| Recall (Macro / Weighted) | {clf_summary['Recall Macro']:.4f} / {clf_summary['Recall Weighted']:.4f} |",
        f"| **F1-Score (Macro / Weighted)** | **{clf_summary['F1 Macro']:.4f} / {clf_summary['F1 Weighted']:.4f}** |",
        "",
        "## 2. Métricas de Generación de Texto (Etapas 2 y 3 — LLM) vs. Paper",
        "",
        f"| Métrica | EPN (Media ± DE) | Paper `{baseline_name}` | Diferencia |",
        "| --- | :---: | :---: | :---: |",
    ]

    metric_rows = [
        ("BLEU-4 (smoothed)", "Mean BLEU Score", "SD BLEU Score"),
        ("BLEU-1 (unigram)", "Mean BLEU Unigram Score", "SD BLEU Unigram Score"),
        ("ROUGE-1 (F1)", "Mean ROUGE-1", "SD ROUGE-1"),
        ("ROUGE-2 (F1)", "Mean ROUGE-2", "SD ROUGE-2"),
        ("ROUGE-L (F1)", "Mean ROUGE-l", "SD ROUGE-l"),
        ("METEOR", "Mean Meteor Score", "SD Meteor Score"),
    ]
    if nlg_all.get("Mean BERTScore") is not None:
        metric_rows.append(("BERTScore (F1)", "Mean BERTScore", "SD BERTScore"))

    for label, m_key, sd_key in metric_rows:
        ours = nlg_all[m_key]
        sd = nlg_all[sd_key]
        ref = baseline.get(m_key)
        diff_str = f"{ours - ref:+.3f}" if ref is not None else "N/A"
        ref_str = f"{ref:.3f}" if ref is not None else "N/A"
        lines.append(f"| {label} | {ours:.3f} ± {sd:.3f} | {ref_str} | {diff_str} |")

    lines += [
        "",
        "## 3. Análisis Desagregado: Etapa 1 Correcta vs. Incorrecta",
        "",
        "| Métrica | Objeto Correcto (n="
        f"{clf_summary['Aciertos Objeto']}) | Objeto Incorrecto (n="
        f"{clf_summary['Errores Objeto']}) | Brecha |",
        "| --- | :---: | :---: | :---: |",
    ]
    for label, m_key, _ in metric_rows:
        c_val = nlg_correct[m_key]
        i_val = nlg_incorrect[m_key]
        lines.append(f"| {label} | {c_val:.3f} | {i_val:.3f} | {c_val - i_val:+.3f} |")

    lines += [
        "",
        "## 4. Top 10 Clases Mejor y Peor Clasificadas (F1-Score)",
        "",
        "### Mejores 10 clases",
        "| Clase | Precision | Recall | F1 | Soporte |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for _, r in per_class_df.head(10).iterrows():
        lines.append(
            f"| {r['Clase']} | {r['Precision']:.3f} | {r['Recall']:.3f} | {r['F1']:.3f} | {int(r['Soporte'])} |"
        )

    lines += [
        "",
        "### Peores 10 clases",
        "| Clase | Precision | Recall | F1 | Soporte |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for _, r in per_class_df.tail(10).sort_values("F1", ascending=True).iterrows():
        lines.append(
            f"| {r['Clase']} | {r['Precision']:.3f} | {r['Recall']:.3f} | {r['F1']:.3f} | {int(r['Soporte'])} |"
        )

    lines += [
        "",
        "## 5. Top 10 Confusiones Más Frecuentes",
        "",
        "| Objeto Esperado | Objeto Predicho | Cantidad de Errores |",
        "| --- | --- | ---: |",
    ]
    for item in top_confusions:
        lines.append(
            f"| {item['esperado']} | {item['predicho']} | {item['errores']} |"
        )

    lines += [
        "",
        "## 6. Gráficos Generados",
        "",
        "- `paper_comparison.png` — Comparación directa contra el artículo original.",
        "- `correct_vs_incorrect_nlg.png` — Impacto de acertar el objeto en Etapa 1 sobre la calidad del texto.",
        "- `f1_per_class.png` — F1-Score por cada una de las 40 clases.",
        "- `confusion_matrix.png` — Matriz de confusión 40×40.",
        "",
    ]

    (output_dir / "reporte_metricas.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Calcula métricas de rendimiento de Thought2Text a partir de un CSV de inferencia."
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="Ruta al CSV de resultados (ej. eval/mistral_results.csv)",
    )
    parser.add_argument(
        "--output_dir",
        default="eval/analysis_mistral",
        help="Carpeta donde se guardarán tablas, JSON, reporte y gráficos.",
    )
    parser.add_argument(
        "--baseline",
        default="Mistral-7B-v0.3_ALL",
        choices=list(PAPER_BASELINES.keys()),
        help="Fila del paper contra la cual comparar.",
    )
    parser.add_argument(
        "--with-bertscore",
        action="store_true",
        help="Calcular también BERTScore (requiere bert-score + torch).",
    )
    args = parser.parse_args()

    ensure_nltk_resources()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = read_result_csv(args.csv)
    references = df["Expected Caption"].fillna("").astype(str).tolist()
    candidates = cleanup_pred_captions(df["Generated Caption"])
    df["Clean Generated Caption"] = candidates
    df["Object Correct"] = df["Expected object"] == df["Predicted object"]

    clf_summary, per_class_df, top_confusions, cm, labels = (
        compute_classification_metrics(df["Expected object"], df["Predicted object"])
    )
    nlg_all = compute_nlg_metrics(
        references, candidates, with_bertscore=args.with_bertscore
    )

    mask_ok = df["Object Correct"].to_numpy()
    nlg_correct = compute_nlg_metrics(
        [r for r, m in zip(references, mask_ok) if m],
        [c for c, m in zip(candidates, mask_ok) if m],
        with_bertscore=args.with_bertscore,
    )
    nlg_incorrect = compute_nlg_metrics(
        [r for r, m in zip(references, mask_ok) if not m],
        [c for c, m in zip(candidates, mask_ok) if not m],
        with_bertscore=args.with_bertscore,
    )

    # Guardar archivos de salida
    summary_row = {
        "Archivo": Path(args.csv).name,
        **clf_summary,
        **nlg_all,
    }
    pd.DataFrame([summary_row]).to_csv(output_dir / "metrics_summary.csv", index=False)
    per_class_df.to_csv(output_dir / "per_class_metrics.csv", index=False)

    full_json = {
        "archivo": str(args.csv),
        "baseline_comparado": args.baseline,
        "clasificacion_etapa1": clf_summary,
        "nlg_global": nlg_all,
        "nlg_objeto_correcto": nlg_correct,
        "nlg_objeto_incorrecto": nlg_incorrect,
        "baseline_paper": PAPER_BASELINES[args.baseline],
        "top_10_confusiones": top_confusions,
    }
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(full_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    save_plots(
        output_dir,
        nlg_all,
        nlg_correct,
        nlg_incorrect,
        per_class_df,
        cm,
        labels,
        args.baseline,
    )
    write_markdown_report(
        output_dir,
        args.csv,
        clf_summary,
        nlg_all,
        nlg_correct,
        nlg_incorrect,
        per_class_df,
        top_confusions,
        args.baseline,
    )

    print("=== RESUMEN DE MÉTRICAS ===")
    print(json.dumps(full_json, indent=2, ensure_ascii=False))
    print(f"\nArchivos guardados en: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
