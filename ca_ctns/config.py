"""Model zoo. Baselines are mechanistic reimplementations in a shared continuous-
time harness, each configured to match the defining mechanism of the named method.
They are NOT the original authors' code; a submission should also compare against
the reference implementations (pycox, SODEN, auton-survival, the Bleistein repo).
"""

MODEL_ZOO = {
    # name -> (encoder, hazard, informative censoring, calibration weight)
    "Cox-NN (DeepSurv-style)":          dict(encoder="mlp",  hazard="loglinear", informative=False, cal_w=0.0),
    "ODE-Hazard (SODEN-style)":         dict(encoder="gru",  hazard="nonlinear", informative=False, cal_w=0.0),
    "NCDE-LogLinear (Bleistein-style)": dict(encoder="ncde", hazard="loglinear", informative=False, cal_w=0.0),
    "CA-CTNS (full)":                   dict(encoder="ncde", hazard="nonlinear", informative=True,  cal_w=0.3),
}

ABLATIONS = {
    "A1  NCDE -> MLP encoder":            dict(encoder="mlp",  hazard="nonlinear", informative=True,  cal_w=0.3),
    "A2  NCDE -> GRU encoder":            dict(encoder="gru",  hazard="nonlinear", informative=True,  cal_w=0.3),
    "A5  nonlinear -> log-linear hazard": dict(encoder="ncde", hazard="loglinear", informative=True,  cal_w=0.3),
    "A-  informative censoring OFF":      dict(encoder="ncde", hazard="nonlinear", informative=False, cal_w=0.3),
    "A-  calibration term OFF":           dict(encoder="ncde", hazard="nonlinear", informative=True,  cal_w=0.0),
}
