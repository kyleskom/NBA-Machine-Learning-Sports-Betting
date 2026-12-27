"""Train the xgb moneyline model using pregame data."""
if __package__:
    from .train import main
else:
    from train import main


if __name__ == "__main__":
    main("xgb", totals=False)
