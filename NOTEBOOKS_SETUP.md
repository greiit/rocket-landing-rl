# Notebooks and Stage D

Copy the `notebooks/` directory into the existing project, and copy `configs/pilot_selected.yaml` only if you do not already have it (or compare the two files). Do not replace your partner's current `default.yaml`. The supplied config contains the original deep settings, not any newer changes from B.

In the activated project virtual environment: `python -m pip install notebook ipykernel pandas matplotlib pyyaml pillow`. Open notebooks in VS Code and select the project interpreter, or run `python -m notebook` from the project root.

01: Run all; already contains results from the uploaded pilot logs. 02: set `RUN_BUDGET_PILOTS=True` in the Stage D cell to train; leave `RUN_E1` and `RUN_FINAL_TEST` False until the pilot review and configuration freeze. 03: set `RUN_DEMO=True` only with a saved model and Gymnasium Box2D renderer available.

Agreed budget: 3,000,000 environment steps per learner/seed. Pilot seed 31415; pilot validation 40000–40019. Main seeds 42, 123, 2026; main validation 30000–30019; test 10000–10099. Keep final test seeds out of tuning. The MC trainer may finish the current episode slightly beyond budget.

Commit notebooks and pilot_data, not the notebook checkpoints or virtual environment. The supplied data are copies of the uploaded files, not new experiment results. No 3M model has been trained in this bundle.
