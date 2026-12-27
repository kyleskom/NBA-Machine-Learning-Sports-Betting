from src.Predict import TeamRunner

_runner = TeamRunner("xgb")
predict = _runner.predict
xgb_runner = _runner.run
