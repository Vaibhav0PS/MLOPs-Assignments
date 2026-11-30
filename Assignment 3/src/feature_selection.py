from sklearn.feature_selection import SelectKBest, f_classif


def make_selector():
    """Select the five strongest class-associated training features."""
    return SelectKBest(score_func=f_classif, k=5)
