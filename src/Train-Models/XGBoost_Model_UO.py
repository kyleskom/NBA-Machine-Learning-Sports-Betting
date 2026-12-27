"""Train the xgb totals model using pregame data."""
if __package__:
    from .train import main
else:
    from train import main


if __name__ == "__main__":
    main("xgb", totals=True)
