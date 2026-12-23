# Large Language Models

| Homework | Topic | Solutions |
| --- | --- | --- |
| [HW1](HW1/) | Transformer implementation and name generation | [Notebook](HW1/llm-hw1.ipynb) |
| [HW2](HW2/) | Tokenization and IMDb sentiment analysis | [Notebook](HW2/llm-hw2.ipynb) |
| [HW3](HW3/) | Tokenization, preference alignment, and LLM-as-a-judge | [Notebook](HW3/LLM_CA3.ipynb) |
| [HW4](HW4/) | Agentic question answering and evidence-based retrieval | [Q1](HW4/LLM_CA4_Q1.ipynb), [Q2](HW4/LLM_CA4_Q2.ipynb) |
| [HW5](HW5/) | Multilingual trustworthiness evaluation and multimodal ScienceQA | [Q1](HW5/q1/LLM_CA5_Q1.ipynb), [Q2](HW5/llm-hw5-2.ipynb) |

## Running the notebooks

Start each notebook from its homework directory so that relative dataset paths resolve. Some sections install dependencies or use models that require network access, a GPU, or a Kaggle input mount.

- **HW1** reads the included `Names.csv`.
- **HW2** reads `IMDb_Reviews.csv` from the notebook directory or its Kaggle dataset mount. Supply this dataset separately and set `HF_TOKEN` in the notebook runtime environment before the Hugging Face login cell.
- **HW3** includes both Excel workbooks. Attach the Llama 2 and Llama 3 tokenizers and the FLAN-T5 Base model in Kaggle, or set their paths in the notebook to your own copies.
- **HW4 Q2** reads the included `Data/` directory or the original Kaggle dataset mount.
- **HW5** uses XQuAD and ScienceQA from Hugging Face. The [Q1 metrics and reports](HW5/q1/outputs_m3trusteval_xquad/) and [plots](HW5/q1/figures/) are included.
