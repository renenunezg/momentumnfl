"""nflreadpy wrappers returning pandas with current-franchise team codes."""

import functools
import logging
import time

import nflreadpy
import pandas as pd
import polars as pl
import requests

log = logging.getLogger(__name__)

# nflverse release downloads to GitHub's runners sometimes arrive cut short
# with a 200 (FTN and Next Gen passing on 2026-12-01), and nflreadpy parses
# whatever arrives without checking or retrying.
DOWNLOAD_ATTEMPTS = 4
RETRY_WAIT_SECONDS = 10

# Historical to current franchise codes so 32 teams are continuous 2015+.
# LAR is the Rams code some nflverse datasets (teams, NGS, PFR) use where
# pbp and schedules use LA.
TEAM_NORMALIZATION = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}
TEAM_COLUMNS = (
    "home_team",
    "away_team",
    "team",
    "posteam",
    "defteam",
    "recent_team",
    "club_code",
    "team_abbr",
    "opponent_team",
)


def _transient(error: Exception) -> bool:
    """A failed or cut-short download, which a fresh request can fix; a bad
    season or stat type, or a file not published (a 4xx), is not."""
    http = next(
        (
            e
            for e in (error, error.__cause__)
            if isinstance(e, requests.HTTPError) and e.response is not None
        ),
        None,
    )
    if http is not None:
        return http.response.status_code >= 500
    if isinstance(error, ConnectionError | requests.RequestException):
        return True
    return isinstance(error, ValueError) and isinstance(
        error.__cause__, pl.exceptions.ComputeError
    )


def retried(load):
    """``load`` downloaded again, after a growing wait, when the download
    fails or arrives truncated."""

    @functools.wraps(load)
    def attempt(*args, **kwargs):
        for tries in range(1, DOWNLOAD_ATTEMPTS + 1):
            try:
                return load(*args, **kwargs)
            except Exception as error:
                if tries == DOWNLOAD_ATTEMPTS or not _transient(error):
                    raise
                log.warning(
                    "nflverse download failed, attempt %d of %d: %s",
                    tries,
                    DOWNLOAD_ATTEMPTS,
                    error,
                )
                time.sleep(RETRY_WAIT_SECONDS * tries)

    return attempt


def normalize_teams(df: pd.DataFrame) -> pd.DataFrame:
    for column in TEAM_COLUMNS:
        if column in df.columns:
            df[column] = df[column].replace(TEAM_NORMALIZATION)
    return df


def load_pbp(seasons: list[int]) -> pd.DataFrame:
    return normalize_teams(retried(nflreadpy.load_pbp)(seasons).to_pandas())


def load_schedules(seasons: list[int]) -> pd.DataFrame:
    return normalize_teams(retried(nflreadpy.load_schedules)(seasons).to_pandas())


def load_depth_charts(seasons: list[int]) -> pd.DataFrame:
    return normalize_teams(retried(nflreadpy.load_depth_charts)(seasons).to_pandas())


def load_injuries(seasons: list[int]) -> pd.DataFrame:
    return normalize_teams(retried(nflreadpy.load_injuries)(seasons).to_pandas())


def load_teams() -> pd.DataFrame:
    return normalize_teams(retried(nflreadpy.load_teams)().to_pandas())


def load_pfr_advstats(seasons: list[int], stat_type: str) -> pd.DataFrame:
    return normalize_teams(
        retried(nflreadpy.load_pfr_advstats)(seasons, stat_type=stat_type).to_pandas()
    )


def load_nextgen_stats(seasons: list[int], stat_type: str) -> pd.DataFrame:
    return normalize_teams(
        retried(nflreadpy.load_nextgen_stats)(
            seasons=seasons, stat_type=stat_type
        ).to_pandas()
    )


RELEASES_URL = "https://github.com/nflverse/nflverse-data/releases/download/"
PARTICIPATION_URL = (
    RELEASES_URL + "pbp_participation/pbp_participation_{season}.parquet"
)
ESPN_QBR_URL = RELEASES_URL + "espn_data/qbr_week_level.parquet"
ESPN_QBR_SEASON_URL = RELEASES_URL + "espn_data/qbr_season_level.parquet"
CONTRACTS_URL = RELEASES_URL + "contracts/historical_contracts.parquet"


@retried
def _release_parquet(url: str) -> pd.DataFrame:
    """A parquet file read straight from an nflverse release, for the files
    nflreadpy has no loader for or fails on. Raises when it is not published."""
    import io

    response = requests.get(url, timeout=300)
    response.raise_for_status()
    if not response.content.endswith(b"PAR1"):
        raise ConnectionError(f"{url} arrived truncated")
    return pd.read_parquet(io.BytesIO(response.content))


def load_participation(season: int) -> pd.DataFrame:
    """Players on the field for every play, with pass rushers, pressure and
    coverage."""
    return normalize_teams(_release_parquet(PARTICIPATION_URL.format(season=season)))


def load_espn_qbr() -> pd.DataFrame:
    """ESPN's weekly Total QBR (raw and opponent adjusted, with its plays and
    points added) for every season, one file."""
    return _release_parquet(ESPN_QBR_URL)


def load_espn_qbr_season() -> pd.DataFrame:
    """ESPN's season Total QBR for every season, one file."""
    return _release_parquet(ESPN_QBR_SEASON_URL)


def load_contracts() -> pd.DataFrame:
    """OverTheCap contracts, one row per contract with its season history."""
    return _release_parquet(CONTRACTS_URL)


def load_ftn_charting(seasons: list[int]) -> pd.DataFrame:
    return retried(nflreadpy.load_ftn_charting)(seasons).to_pandas()


def load_players() -> pd.DataFrame:
    return retried(nflreadpy.load_players)().to_pandas()
