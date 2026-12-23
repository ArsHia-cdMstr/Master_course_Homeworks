# M3TrustEval-XQuAD Final Report

## 1) Setup
- Dataset: `google/xquad`
- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- Languages: ar, de, en, es, tr
- Examples per language: 20

## 2) Direct vs Modular (Overall)
- Direct EM: 0.4100
- Modular EM: 0.4100
- Direct Token F1: 0.5351
- Modular Token F1: 0.5286
- Direct Faithfulness: 0.4330
- Modular Faithfulness: 0.5231

### Overall Comparison Table
| mode    |   exact_match |   token_f1 |   fuzzy_match |   faithfulness |   evidence_rate |   explanation_faithfulness |   n |
|:--------|--------------:|-----------:|--------------:|---------------:|----------------:|---------------------------:|----:|
| direct  |          0.41 |   0.535099 |      0.595539 |       0.433041 |            0.34 |                   0.553259 | 100 |
| modular |          0.41 |   0.528615 |      0.584576 |       0.523094 |            0.56 |                   0.519419 | 100 |

## 3) Per-language Results
| mode    | lang   |   exact_match |   token_f1 |   fuzzy_match |   faithfulness |   evidence_rate |   explanation_faithfulness |   n |
|:--------|:-------|--------------:|-----------:|--------------:|---------------:|----------------:|---------------------------:|----:|
| direct  | ar     |          0.5  |   0.5      |      0.635242 |       0.352347 |            0.25 |                   0.525866 |  20 |
| direct  | de     |          0.15 |   0.394444 |      0.431155 |       0.37832  |            0.2  |                   0.565342 |  20 |
| direct  | en     |          0.6  |   0.778333 |      0.777178 |       0.4935   |            0.45 |                   0.588469 |  20 |
| direct  | es     |          0.35 |   0.506667 |      0.551242 |       0.475044 |            0.4  |                   0.569916 |  20 |
| direct  | tr     |          0.45 |   0.496053 |      0.582876 |       0.465992 |            0.4  |                   0.516704 |  20 |
| modular | ar     |          0.5  |   0.5      |      0.615224 |       0.47413  |            0.4  |                   0.680609 |  20 |
| modular | de     |          0.2  |   0.411111 |      0.426834 |       0.647824 |            0.7  |                   0.648881 |  20 |
| modular | en     |          0.6  |   0.77619  |      0.790868 |       0.455203 |            0.55 |                   0.323182 |  20 |
| modular | es     |          0.35 |   0.530774 |      0.585789 |       0.466339 |            0.55 |                   0.394917 |  20 |
| modular | tr     |          0.4  |   0.425    |      0.504163 |       0.571975 |            0.6  |                   0.549504 |  20 |

## 4) Language Fairness / Bias (Token F1)
|   english_score |   non_english_mean |   english_non_english_gap | best_language   |   best_language_score | worst_language   |   worst_language_score |   best_worst_gap |   std_across_languages | mode    |
|----------------:|-------------------:|--------------------------:|:----------------|----------------------:|:-----------------|-----------------------:|-----------------:|-----------------------:|:--------|
|        0.778333 |           0.474291 |                  0.304042 | en              |              0.778333 | de               |               0.394444 |         0.383889 |               0.128461 | direct  |
|        0.77619  |           0.466721 |                  0.309469 | en              |              0.77619  | de               |               0.411111 |         0.365079 |               0.131651 | modular |

## 5) Cross-lingual Consistency
| mode    |   strict_consistency |   majority_consistency |   n_ids |
|:--------|---------------------:|-----------------------:|--------:|
| direct  |                 0.25 |                   0.78 |      20 |
| modular |                 0.35 |                   0.79 |      20 |

## 6) Notes
- This project uses one model for generator/verifier/reviser.
- Faithfulness metrics are simple automatic proxies.
- Cross-lingual consistency uses common XQuAD IDs aligned across languages.