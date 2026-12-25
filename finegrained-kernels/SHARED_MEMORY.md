# Checking shared-memory predictors

The batched BF16 and FP16 predictor counts the operand rings, the synchronous
token exchange when present, and the transfer barriers. The early filter uses
the existing `exact_memory_pruner` entry point.

Run `pytest -n auto tests/test_shared_memory.py` from the package directory.
The tests capture the public wrapper's launch, run the real Triton pre-hook,
and compare the predicted shared-memory total and fit decision with the CUDA
allocation passes. They select the CUDA target explicitly and run on CPU.
`compile_config` runs the remaining compiler stages when a change also needs
cubins checked.
