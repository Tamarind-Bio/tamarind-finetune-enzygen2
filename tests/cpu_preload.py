"""Run by enzygen2_hooks.py (ENZYGEN2_PRELOAD) before the upstream script, in the smoke test only.

Upstream hard-codes `device = torch.device("cuda")` at module level in the model and the task, and passes it to the decoder it
builds. On a CPU-only machine that fails at the first `.to(device)`; point both variables at the CPU. Nothing else is touched.
"""

import fairseq.models.geometric_protein_model as model
import fairseq.tasks.geometric_protein_design as task
import torch

model.device = torch.device("cpu")
task.device = torch.device("cpu")
