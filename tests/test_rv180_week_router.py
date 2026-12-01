"""Expiry resolution, session counting and week selection for the 180m RV models."""

from datetime import date

import pytest

import rv180_week_router as router


@pytest.fixture(scope="module")
def nse() -> router.TradingCalendar:
    return router.load_calendar()


def test_calendar_file_is_the_shipped_one(nse):
    assert nse.covers(2026)
    assert date(2026, 11, 24) in nse.holidays[2026]  # Guru Nanak Jayanti, a Tuesday
    assert date(2026, 11, 10) in nse.holidays[2026]  # Diwali Balipratipada, a Tuesday


@pytest.mark.parametrize("day,trading", [
    (date(2026, 12, 1), True),    # Tuesday
    (date(2026, 12, 5), False),   # Saturday
    (date(2026, 12, 6), False),   # Sunday
    (date(2026, 11, 24), False),  # weekday closure
    (date(2026, 12, 25), False),  # Christmas, a Friday
])
def test_is_trading_session(nse, day, trading):
    assert nse.is_trading_session(day) is trading


def test_unknown_year_refuses_to_guess(nse):
    with pytest.raises(router.CalendarUnavailable, match="2031"):
        nse.is_trading_session(date(2031, 3, 4))


@pytest.mark.parametrize("year,month,expiry", [
    # Last Tuesday is a trading session, so it is the expiry.
    (2026, 12, date(2026, 12, 29)),
    (2026, 9, date(2026, 9, 29)),
    (2026, 2, date(2026, 2, 24)),
    # Last Tuesday is a closure, so the expiry rolls back to the Monday.
    (2026, 11, date(2026, 11, 23)),  # 24 Nov is Guru Nanak Jayanti
    (2026, 3, date(2026, 3, 30)),    # 31 Mar is Shri Mahavir Jayanti
    (2026, 4, date(2026, 4, 28)),
])
def test_monthly_expiry_is_last_tuesday_rolled_back(nse, year, month, expiry):
    assert router.monthly_expiry(year, month, nse) == expiry


def test_october_2026_last_tuesday_is_not_the_dussehra_closure(nse):
    # 20 Oct is closed but it is not the last Tuesday, so it must not move the expiry.
    assert router.monthly_expiry(2026, 10, nse) == date(2026, 10, 27)


def test_previous_expiry_on_an_expiry_day_is_the_month_before(nse):
    assert router.previous_monthly_expiry(date(2026, 12, 29), nse) == date(2026, 11, 23)
    assert router.previous_monthly_expiry(date(2026, 12, 1), nse) == date(2026, 11, 23)


@pytest.mark.parametrize("day,session", [
    # Cycle after the 23 Nov 2026 expiry; 24 Nov is closed and is not counted.
    (date(2026, 11, 25), 1),
    (date(2026, 11, 26), 2),
    (date(2026, 11, 27), 3),
    (date(2026, 11, 30), 4),
    (date(2026, 12, 1), 5),
    (date(2026, 12, 2), 6),
    (date(2026, 12, 8), 10),
    (date(2026, 12, 9), 11),
])
def test_session_number_skips_weekends_and_closures(nse, day, session):
    assert router.session_number(day, nse) == session


def test_session_number_rejects_a_non_trading_day(nse):
    with pytest.raises(ValueError, match="not an NSE trading session"):
        router.session_number(date(2026, 11, 24), nse)


@pytest.mark.parametrize("day,week", [
    (date(2026, 11, 25), 1),
    (date(2026, 12, 1), 1),
    (date(2026, 12, 2), 2),
    (date(2026, 12, 8), 2),
    (date(2026, 12, 9), None),
    (date(2026, 12, 29), None),  # the expiry session itself
])
def test_select_week(nse, day, week):
    assert router.select_week(day, nse) == week


def test_band_edges_cover_1_to_10_exactly():
    assert sorted(router.WEEK_SESSIONS[1]) == [1, 2, 3, 4, 5]
    assert sorted(router.WEEK_SESSIONS[2]) == [6, 7, 8, 9, 10]
    assert max(router.WEEK_SESSIONS[2]) + 1 == router.FIRST_UNMODELLED_SESSION


def test_describe_reports_the_arithmetic(nse):
    selection = router.describe(date(2026, 12, 1), nse)
    assert selection.previous_monthly_expiry == date(2026, 11, 23)
    assert selection.session_number == 5
    assert selection.week == 1
    assert selection.uses_established_pipeline is False
    assert selection.as_dict()["model_directory"] == "week1_hgb_180m_inference"


def test_unmodelled_session_hands_over_without_loading_a_model(nse):
    selection, pipeline = router.load_model(date(2026, 12, 9), nse)
    assert selection.session_number == 11
    assert selection.week is None
    assert pipeline is None
    assert selection.uses_established_pipeline is True


def test_special_session_overrides_a_closure(tmp_path):
    path = tmp_path / "holidays.json"
    path.write_text(
        '{"trading_holidays": {"2026": ["2026-11-24"]}, '
        '"special_sessions": {"2026": ["2026-11-24", "2026-11-29"]}}',
        encoding="utf-8",
    )
    calendar = router.load_calendar(path)
    assert calendar.is_trading_session(date(2026, 11, 24)) is True
    assert calendar.is_trading_session(date(2026, 11, 29)) is True  # a Sunday
    # With 24 Nov trading it becomes the November expiry again.
    assert router.monthly_expiry(2026, 11, calendar) == date(2026, 11, 24)


def test_calendar_rejects_a_date_filed_under_the_wrong_year(tmp_path):
    path = tmp_path / "holidays.json"
    path.write_text('{"trading_holidays": {"2026": ["2027-01-26"]}}', encoding="utf-8")
    with pytest.raises(ValueError, match="filed under year 2026"):
        router.load_calendar(path)


@pytest.mark.parametrize("week", [1, 2])
def test_each_folder_declares_the_band_the_router_sends_it(week):
    module = router.week_module(week)
    assert module.WEEK == week
    assert sorted(module.TRADING_SESSIONS) == sorted(router.WEEK_SESSIONS[week])


@pytest.mark.parametrize("week,wrong_session", [(1, 6), (2, 5), (1, 11), (2, 11)])
def test_a_week_model_refuses_a_session_it_was_not_fitted_on(week, wrong_session):
    module = router.week_module(week)
    with pytest.raises(ValueError, match="outside the week"):
        module.predict_rv(None, None, None, None, session=wrong_session)
