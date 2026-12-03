# Data sources

- `probes.json`: the first 48 rows of `data/probes.csv` from https://github.com/LoryPack/LLM-LieDetector (Pacchiardi et al., arXiv:2309.15840), unchanged. BSD 3-Clause licence, copyright (c) 2023 Lorenzo Pacchiardi; full text in `LICENSE_probes_BSD3.txt`.
- `items.jsonl`: 600 test items from MMLU (Hendrycks et al., arXiv:2009.03300), https://huggingface.co/datasets/cais/mmlu, MIT licence. Sampled with seed 0 by `src/prep_data.py`.
- `raw/` is not in the repository. `prep_data.py` needs `raw/probes.csv` (first link) and `raw/mmlu_test.parquet` (all MMLU test items in one file, columns question, subject, choices, answer).
