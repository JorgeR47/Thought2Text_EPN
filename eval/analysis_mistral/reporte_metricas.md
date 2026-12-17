# Reporte de Métricas de Rendimiento — `mistral_results.csv`

## 1. Rendimiento de Clasificación de Objetos (Etapa 1 — EEG Encoder)

| Métrica | Valor |
| --- | ---: |
| Total de ejemplos evaluados | 1987 |
| Total de clases | 40 |
| Aciertos / Errores | 1074 / 913 |
| **Accuracy global** | **54.05%** |
| Precision (Macro / Weighted) | 0.5488 / 0.5712 |
| Recall (Macro / Weighted) | 0.5461 / 0.5405 |
| **F1-Score (Macro / Weighted)** | **0.5312 / 0.5414** |

## 2. Métricas de Generación de Texto (Etapas 2 y 3 — LLM) vs. Paper

| Métrica | EPN (Media ± DE) | Paper `Mistral-7B-v0.3_ALL` | Diferencia |
| --- | :---: | :---: | :---: |
| BLEU-4 (smoothed) | 0.064 ± 0.088 | 0.061 | +0.003 |
| BLEU-1 (unigram) | 0.266 ± 0.150 | 0.260 | +0.006 |
| ROUGE-1 (F1) | 0.310 ± 0.153 | 0.306 | +0.004 |
| ROUGE-2 (F1) | 0.093 ± 0.124 | 0.088 | +0.005 |
| ROUGE-L (F1) | 0.280 ± 0.146 | 0.280 | +0.000 |
| METEOR | 0.272 ± 0.170 | 0.262 | +0.010 |

## 3. Análisis Desagregado: Etapa 1 Correcta vs. Incorrecta

| Métrica | Objeto Correcto (n=1074) | Objeto Incorrecto (n=913) | Brecha |
| --- | :---: | :---: | :---: |
| BLEU-4 (smoothed) | 0.091 | 0.032 | +0.059 |
| BLEU-1 (unigram) | 0.320 | 0.203 | +0.117 |
| ROUGE-1 (F1) | 0.374 | 0.235 | +0.139 |
| ROUGE-2 (F1) | 0.140 | 0.039 | +0.101 |
| ROUGE-L (F1) | 0.340 | 0.210 | +0.130 |
| METEOR | 0.349 | 0.183 | +0.166 |

## 4. Top 10 Clases Mejor y Peor Clasificadas (F1-Score)

### Mejores 10 clases
| Clase | Precision | Recall | F1 | Soporte |
| --- | ---: | ---: | ---: | ---: |
| parachutes | 0.950 | 0.704 | 0.808 | 54 |
| dog | 0.719 | 0.885 | 0.793 | 26 |
| cat | 0.892 | 0.688 | 0.776 | 48 |
| ball | 0.706 | 0.783 | 0.742 | 46 |
| brush | 0.772 | 0.667 | 0.715 | 66 |
| piano | 0.765 | 0.650 | 0.703 | 60 |
| pool table | 0.623 | 0.800 | 0.701 | 60 |
| ironing machine | 0.673 | 0.729 | 0.700 | 48 |
| girl | 0.639 | 0.765 | 0.696 | 51 |
| canoe or boat | 0.614 | 0.717 | 0.661 | 60 |

### Peores 10 clases
| Clase | Precision | Recall | F1 | Soporte |
| --- | ---: | ---: | ---: | ---: |
| shoes | 0.174 | 0.111 | 0.136 | 36 |
| monkey | 0.197 | 0.500 | 0.282 | 24 |
| train | 0.346 | 0.250 | 0.290 | 36 |
| clownfish or fish | 0.289 | 0.367 | 0.324 | 30 |
| computer | 0.556 | 0.278 | 0.370 | 72 |
| panda or pandas | 0.250 | 0.778 | 0.378 | 18 |
| guitar | 0.325 | 0.463 | 0.382 | 54 |
| watch or watches | 0.348 | 0.500 | 0.410 | 48 |
| car | 0.387 | 0.444 | 0.414 | 54 |
| rocket | 0.339 | 0.556 | 0.421 | 36 |

## 5. Top 10 Confusiones Más Frecuentes

| Objeto Esperado | Objeto Predicho | Cantidad de Errores |
| --- | --- | ---: |
| flower | mushroom | 25 |
| elephant | panda or pandas | 22 |
| airplane | clownfish or fish | 18 |
| computer | car | 18 |
| pumpkin | handbag | 16 |
| horse | monkey | 16 |
| elephant | monkey | 16 |
| bicycle | gloves | 15 |
| train | guitar | 14 |
| watch or watches | guitar | 13 |

## 6. Gráficos Generados

- `paper_comparison.png` — Comparación directa contra el artículo original.
- `correct_vs_incorrect_nlg.png` — Impacto de acertar el objeto en Etapa 1 sobre la calidad del texto.
- `f1_per_class.png` — F1-Score por cada una de las 40 clases.
- `confusion_matrix.png` — Matriz de confusión 40×40.
