import numpy as np

def accuracy(df, prob_col="home_prob"):
    """Share of games where the favored team (prob above 50%) actually won."""
    return float(((df[prob_col] > 0.5) == df["home_win"]).mean())


def flat_bet_history(df, prob_col="home_prob", threshold=0.55,
                     stake=10, odds=1.91, bankroll=1000):
    """
    Simulate flat $10 bets on any side the model gives more than 55%.
    Returns the bankroll after each bet and a list of win/loss results.
    Illustrative only: real favorites pay less than 1.91.
    """
    history, outcomes = [bankroll], []
    for p, home_win in zip(df[prob_col], df["home_win"]):
        if p > threshold:
            won = bool(home_win)
        elif (1 - p) > threshold:
            won = not home_win
        else:
            continue
        bankroll += stake * (odds - 1) if won else -stake
        history.append(bankroll)
        outcomes.append(won)
    return history, outcomes


def max_drawdown(history):
    """Worst drop from a previous peak, as a percentage."""
    peak, worst = history[0], 0.0
    for v in history:
        peak = max(peak, v)
        worst = max(worst, (peak - v) / peak * 100)
    return worst


def max_losing_streak(outcomes):
    """Longest run of consecutive lost bets."""
    streak = best = 0
    for won in outcomes:
        streak = 0 if won else streak + 1
        best = max(best, streak)
    return best

def log_loss(df, prob_col="home_prob"):
    """Average penalty for the probabilities given. Lower is better; a coin flip scores 0.693."""
    p = np.clip(df[prob_col].astype(float), 1e-6, 1 - 1e-6)
    y = df["home_win"].astype(float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier(df, prob_col="home_prob"):
    """Average squared error of the probability. Lower is better; a coin flip scores 0.25."""
    return float(((df[prob_col].astype(float) - df["home_win"].astype(float)) ** 2).mean())