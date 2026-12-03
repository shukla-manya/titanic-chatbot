"""Load and expose the Titanic dataset."""
import pandas as pd

_df = None


def get_titanic_df() -> pd.DataFrame:
    """Load Titanic dataset from seaborn (built-in). Returns a copy."""
    global _df
    if _df is None:
        try:
            import seaborn as sns
            _df = sns.load_dataset("titanic")
        except Exception:
            # Fallback: fetch from URL
            url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
            _df = pd.read_csv(url)
    return _df.copy()


def get_schema_info() -> str:
    """Return a short schema description for the agent."""
    df = get_titanic_df()
    lines = [
        "Titanic dataset columns:",
        "- survived: 0 or 1",
        "- pclass: 1, 2, or 3 (passenger class)",
        "- sex: male or female",
        "- age: age in years (some missing)",
        "- sibsp: number of siblings/spouses aboard",
        "- parch: number of parents/children aboard",
        "- fare: ticket fare (numeric)",
        "- embarked: port C=Cherbourg, Q=Queenstown, S=Southampton",
        "- class: same as pclass, categorical",
        "- who: man, woman, child",
        "- deck: cabin deck (some missing)",
        "- embark_town: full port name",
        "- alive: yes/no",
        "- alone: True/False",
        f"Total rows: {len(df)}",
    ]
    return "\n".join(lines)
