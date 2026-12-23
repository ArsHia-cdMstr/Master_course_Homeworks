This project builds a modular multilingual trustworthiness evaluation pipeline on XQuAD using one small HuggingFace model (Qwen/Qwen2.5-0.5B-Instruct).
It compares a Direct baseline against a Generator-Verifier-Reviser pipeline with the same model in all roles.

HELM is relevant because it argues that single-metric evaluation is not enough. Following that idea, this notebook evaluates answer quality (EM, Token F1, Fuzzy Match),
interpretability/faithfulness proxies (evidence grounding and explanation grounding), and multilingual reliability (per-language results and consistency).

Direct vs Modular: based on the computed tables, the modular pipeline can be compared quantitatively using EM, Token F1, and faithfulness.
In this run, Direct Token F1 = 0.5351 and Modular Token F1 = 0.5286; Direct Faithfulness = 0.4330 and Modular Faithfulness = 0.5231.
This directly tests whether verification and revision improved quality.

Explanation faithfulness is evaluated with transparent lexical proxies. Evidence faithfulness checks whether provided evidence appears in context,
and explanation faithfulness checks whether the final answer is reflected in the explanation. These are simple but useful sanity checks.

Multilingual performance is evaluated per language and with fairness metrics. If there is a clear gap between English and non-English scores,
or a large best-worst language gap, this can be interpreted as language-based disparity, similar to concerns highlighted in DecodingTrust.
Cross-lingual consistency also shows whether correctness is stable for the same question ID across languages.

Language bias and ethics: if a model systematically underperforms on some languages, deployment can provide unequal service quality.
For high-impact applications, this raises fairness and accessibility concerns and requires monitoring by language.

Limitations:
1) The same model is used for generator, verifier, and reviser, so verifier errors may correlate with generator errors.
2) The model is small (0.5B), which limits reasoning and multilingual robustness.
3) Runtime constraints usually require small sample sizes, which increases uncertainty.
4) Faithfulness metrics are automatic proxies and do not replace human evaluation.

Possible extensions:
1) Increase sample size and languages for stronger statistical reliability.
2) Add human evaluation for faithfulness and error taxonomy.
3) Compare with stronger models or dedicated verifier models while keeping the same protocol.
4) Add robustness tests (noise, adversarial prompts, context truncation sensitivity).