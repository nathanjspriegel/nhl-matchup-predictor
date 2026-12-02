import requests
import pandas as pd
import time

SEASONS = [20252026, 20262027]

standings_url = "https://api-web.nhle.com/v1/standings/now"
schedule_url = "https://api-web.nhle.com/v1/club-schedule-season/{team}/{year}"
slate_url = "https://api-web.nhle.com/v1/schedule/now"


def get_json(url):
    response = requests.get(url, timeout=10)  # send request
    response.raise_for_status()  # check it worked
    return response.json()  # turn response into python data


def get_all():
    standings_data = get_json(standings_url)
    slate_data = get_json(slate_url)

    rows = []
    for team in standings_data["standings"]:
        rows.append({
            "team": team["teamCommonName"]["default"],
            "team_abv": team["teamAbbrev"]["default"],
            "gp": team["gamesPlayed"],
            "points": team["points"],
            "division": team["divisionName"],
            "div_rank": team["divisionSequence"],
        })

    standings_df = pd.DataFrame(rows)
    standings_df.to_csv("data/standings.csv", index=False)

    games = []
    for season in SEASONS:
        for team in standings_df["team_abv"].tolist():
            schedule_data = get_json(schedule_url.format(team=team, year=season))
            for game in schedule_data["games"]:
                if game["gameType"] == 2 and game["gameState"] in ["FINAL", "OFF"]:
                    games.append({
                        "id": game["id"],
                        "season": season,
                        "date": game["gameDate"],
                        "home": game["homeTeam"]["abbrev"],
                        "away": game["awayTeam"]["abbrev"],
                        "home_score": game["homeTeam"]["score"],
                        "away_score": game["awayTeam"]["score"],
                    })
            time.sleep(0.2)

    games_df = pd.DataFrame(games).drop_duplicates(subset="id").reset_index(drop=True)
    games_df.to_csv("data/game_history.csv", index=False)

    slate = []
    for day in slate_data["gameWeek"]:
        for game in day["games"]:
            if game["gameType"] == 2 and game["gameState"] in ["FUT", "PRE"]:
                slate.append({
                    "id": game["id"],
                    "date": day["date"],
                    "time": game["startTimeUTC"],
                    "home": game["homeTeam"]["abbrev"],
                    "away": game["awayTeam"]["abbrev"],
                })

    slate_df = pd.DataFrame(slate)
    slate_df.to_csv("data/slate.csv", index=False)


if __name__ == "__main__":
    get_all()