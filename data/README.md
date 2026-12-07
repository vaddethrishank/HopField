# Dataset notes

`demo/tests.csv` is a small, manually prepared demonstration metadata file. The `duration_seconds` column contains illustrative ranking costs, not claimed historical or measured values.

`demo/changed_files.txt` lists the changed production files assumed for the demonstration.

`demo/outcomes_demo_only.csv` is a separate simulated evaluation oracle. The ranking algorithms must never read this file. It is used only to show how an evaluator calculates an estimated time to the first target-related failure.

For real research, replace these inputs with historical information reconstructed from a repository. Do not leak future tests or target labels into ranking features.
