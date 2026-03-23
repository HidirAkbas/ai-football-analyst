import pandas as pd


class FeatureStore:
    def __init__(self, features_csv: str = "data/processed/features_for_model.csv"):
        self.features_csv = features_csv
        self.df = pd.read_csv(features_csv)

        self.col_league = self._pick_col([
            "league", "League", "Div", "competition", "Competition"
        ])

        self.col_home = self._pick_col([
            "home_team", "HomeTeam", "home", "Home", "team_home", "homeTeam",
            "Home_Team", "homeTeamName", "HomeTeamName", "home_team_name",
            "HTeam", "team1", "Team1", "club_home"
        ])

        self.col_away = self._pick_col([
            "away_team", "AwayTeam", "away", "Away", "team_away", "awayTeam",
            "Away_Team", "awayTeamName", "AwayTeamName", "away_team_name",
            "ATeam", "team2", "Team2", "club_away"
        ])

        # Normalise strings
        for c in [self.col_league, self.col_home, self.col_away]:
            if c and c in self.df.columns:
                self.df[c] = self.df[c].astype(str).str.strip()

    def _pick_col(self, candidates):
        for c in candidates:
            if c in self.df.columns:
                return c
        return None

    def available_columns(self):
        return list(self.df.columns)

    def find_match_row(self, league: str, home_team: str, away_team: str):
        if not (self.col_home and self.col_away):
            raise ValueError(
                "Could not find home/away columns in CSV. "
                f"Found columns: {self.available_columns()}"
            )

        league = league.strip()
        home_team = home_team.strip()
        away_team = away_team.strip()

        df = self.df

        candidates = df[
            (df[self.col_home].astype(str).str.strip() == home_team) &
            (df[self.col_away].astype(str).str.strip() == away_team)
        ]

        if self.col_league:
            candidates_league = candidates[
                candidates[self.col_league].astype(str).str.strip() == league
            ]
            if len(candidates_league) > 0:
                candidates = candidates_league

        if len(candidates) == 0:
            return None

        for date_col in ["date", "Date", "match_date", "fixture_date"]:
            if date_col in candidates.columns:
                tmp = candidates.copy()
                tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
                tmp = tmp.sort_values(date_col)
                return tmp.iloc[-1]

        return candidates.iloc[-1]