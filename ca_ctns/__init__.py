"""CA-CTNS: Censoring-Aware Continuous-Time Neural Survival.

A self-contained reference implementation of the model and baselines described
in the manuscript "Continuous-Time Neural Survival Learning for Time-to-Failure
Prediction from Irregular Operational Traces under Right Censoring".

Design goals:
  * Pure PyTorch + NumPy. No torchcde / torchdiffeq / lifelines / scikit-survival
    dependency, so it runs anywhere Python + torch install.
  * Every metric is implemented from scratch and documented.
  * Nothing here fabricates results: numbers come only from running the code.
"""

__version__ = "0.1.0"
