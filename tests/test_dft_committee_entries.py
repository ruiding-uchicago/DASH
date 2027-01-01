"""Regression tests for committee entry shapes in dash_oer.dft.

train_committee() returns {type: (model, metrics, x_scaler, y_scaler)}.
adapt() used to treat that tuple as a bare model and crash in clone_model /
get_weights. _model_of() is the extraction both adapt() and cross_domain()
now use, and it must accept the tuple entry and a bare model alike.
"""
from dash_oer.dft import _model_of


def test_model_of_unpacks_train_committee_tuple():
    model = object()
    entry = (model, {"r2": 0.9}, object(), object())
    assert _model_of(entry) is model


def test_model_of_accepts_bare_model():
    model = object()
    assert _model_of(model) is model
