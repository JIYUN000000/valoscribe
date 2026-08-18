"""Tests for the current VLR.gg overview page structure."""

from bs4 import BeautifulSoup

from valoscribe.scraper.vlr_scraper import VLRScraper


def _soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "html.parser")


def test_extract_map_navigation_skips_all_and_unplayed_maps() -> None:
    soup = _soup(
        """
        <div class="vm-stats-gamesnav">
          <div class="vm-stats-gamesnav-item" data-game-id="all">All Maps</div>
          <div class="vm-stats-gamesnav-item"
               data-game-id="276149" data-disabled="0">1 Split</div>
          <div class="vm-stats-gamesnav-item"
               data-game-id="276150" data-disabled="0">2 Lotus</div>
          <div class="vm-stats-gamesnav-item mod-disabled"
               data-game-id="276151" data-disabled="1">3 Haven</div>
        </div>
        """
    )

    assert VLRScraper()._extract_map_navigation(soup) == [
        ("276149", "Split"),
        ("276150", "Lotus"),
    ]


def test_extract_players_uses_game_id_and_current_overview_rows() -> None:
    first_team = [
        ("FullMoon", "Deadlock"),
        ("Quest", "Vyse"),
        ("EveR", "Fade"),
        ("ReZet", "Raze"),
        ("kaoru", "Omen"),
    ]
    second_team = [
        ("YamzzI", "Skye"),
        ("h4ste", "Omen"),
        ("miNt", "Raze"),
        ("DaNa", "Waylay"),
        ("332", "Viper"),
    ]
    rows = "".join(
        f"""
        <div class="ovw-row">
          <div class="ovw-player-name">{name}</div>
          <div class="ovw-agents"><img title="{agent}"></div>
        </div>
        """
        for name, agent in first_team + second_team
    )
    soup = _soup(
        f"""
        <div class="vm-stats-game" data-game-id="all"></div>
        <div class="vm-stats-game" data-game-id="276149">
          <div class="vm-stats-game-header">
            <div class="team-name">Ninetails</div>
            <div class="team-name">Gen.G GC</div>
          </div>
          <div class="ovw-row mod-head"></div>
          {rows}
        </div>
        """
    )

    players = VLRScraper()._extract_players(soup, "276149")

    assert len(players) == 10
    assert players[0] == {
        "name": "FullMoon",
        "agent": "deadlock",
        "team": "Ninetails",
    }
    assert players[5] == {
        "name": "YamzzI",
        "agent": "skye",
        "team": "Gen.G GC",
    }


def test_calculate_vod_durations_uses_next_map_with_one_minute_guard() -> None:
    urls = [
        "https://youtu.be/TNMTbdXsIK8?t=1972",
        "https://youtu.be/TNMTbdXsIK8?t=5749",
        "https://youtu.be/TNMTbdXsIK8?t=10179",
    ]

    assert VLRScraper()._calculate_vod_durations(urls) == [
        3717.0,
        4370.0,
        5400.0,
    ]


def test_calculate_vod_durations_falls_back_for_different_source_video() -> None:
    urls = [
        "https://www.youtube.com/watch?v=first&t=100",
        "https://www.youtube.com/watch?v=second&t=1000",
    ]

    assert VLRScraper()._calculate_vod_durations(urls) == [5400.0, 5400.0]
