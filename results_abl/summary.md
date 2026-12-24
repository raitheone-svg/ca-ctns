| Scenario | Cens. | Model | Harrell C | Uno C | Antolini C | IBS | D-cal p | Cov@90 | Surv RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S2 | 40% | Cox-NN (DeepSurv-style) | 0.613 | 0.613 | 0.617 | 0.178 | 0.605 | 0.883 | 0.076 |
| S2 | 40% | ODE-Hazard (SODEN-style) | 0.624 | 0.624 | 0.622 | 0.174 | 0.773 | 0.883 | 0.083 |
| S2 | 40% | NCDE-LogLinear (Bleistein-style) | 0.581 | 0.581 | 0.602 | 0.184 | 0.737 | 0.875 | 0.107 |
| S2 | 40% | CA-CTNS (full) | 0.617 | 0.617 | 0.616 | 0.179 | 0.796 | 0.874 | 0.103 |
| S2 | 40% | A1  NCDE -> MLP encoder | 0.595 | 0.595 | 0.639 | 0.176 | 0.770 | 0.883 | 0.098 |
| S2 | 40% | A2  NCDE -> GRU encoder | 0.578 | 0.578 | 0.612 | 0.182 | 0.357 | 0.893 | 0.132 |
| S2 | 40% | A5  nonlinear -> log-linear hazard | 0.601 | 0.601 | 0.623 | 0.179 | 0.786 | 0.884 | 0.115 |
| S2 | 40% | A-  informative censoring OFF | 0.623 | 0.623 | 0.589 | 0.181 | 0.604 | 0.875 | 0.105 |
| S2 | 40% | A-  calibration term OFF | 0.612 | 0.612 | 0.616 | 0.180 | 0.805 | 0.869 | 0.103 |
