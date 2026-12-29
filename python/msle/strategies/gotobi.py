"""Tokyo business-day calendar and Gotobi dates: one table for the research screen and the live co-pilot.

Tokyo business days = Mon-Fri minus Japanese public holidays (static Cabinet Office table JP_HOLIDAYS, weekday dates
only, substitute and citizens' holidays included) and the bank holidays Dec 31, Jan 2, Jan 3 (Jan 1 is a public
holiday). Gotobi days = the 5th, 10th, 15th, 20th, 25th, 30th and the last calendar day of each month, each rolled
back to the preceding Tokyo business day (duplicates merged).

COVERED: the years the table holds. Outside them gotobi_day() raises, so the co-pilot never guesses a holiday.
2027 added 2026-12-30 (16 holidays + the Mar 22 substitute for the Sunday Mar 21 vernal equinox, as announced
Feb 2026). ponytail: a static table, extend it each year when the Cabinet Office publishes the next one.
"""
import calendar
from datetime import date, timedelta

_H = """
2020-01-01 2020-01-13 2020-02-11 2020-02-24 2020-03-20 2020-04-29 2020-05-04 2020-05-05 2020-05-06 2020-07-23
2020-07-24 2020-08-10 2020-09-21 2020-09-22 2020-11-03 2020-11-23
2021-01-01 2021-01-11 2021-02-11 2021-02-23 2021-04-29 2021-05-03 2021-05-04 2021-05-05 2021-07-22 2021-07-23
2021-08-09 2021-09-20 2021-09-23 2021-11-03 2021-11-23
2022-01-10 2022-02-11 2022-02-23 2022-03-21 2022-04-29 2022-05-03 2022-05-04 2022-05-05 2022-07-18 2022-08-11
2022-09-19 2022-09-23 2022-10-10 2022-11-03 2022-11-23
2023-01-02 2023-01-09 2023-02-23 2023-03-21 2023-05-03 2023-05-04 2023-05-05 2023-07-17 2023-08-11 2023-09-18
2023-10-09 2023-11-03 2023-11-23
2024-01-01 2024-01-08 2024-02-12 2024-02-23 2024-03-20 2024-04-29 2024-05-03 2024-05-06 2024-07-15 2024-08-12
2024-09-16 2024-09-23 2024-10-14 2024-11-04
2025-01-01 2025-01-13 2025-02-11 2025-02-24 2025-03-20 2025-04-29 2025-05-05 2025-05-06 2025-07-21 2025-08-11
2025-09-15 2025-09-23 2025-10-13 2025-11-03 2025-11-24
2026-01-01 2026-01-12 2026-02-11 2026-02-23 2026-03-20 2026-04-29 2026-05-04 2026-05-05 2026-05-06 2026-07-20
2026-08-11 2026-09-21 2026-09-22 2026-09-23 2026-10-12 2026-11-03 2026-11-23
2027-01-01 2027-01-11 2027-02-11 2027-02-23 2027-03-22 2027-04-29 2027-05-03 2027-05-04 2027-05-05 2027-07-19
2027-08-11 2027-09-20 2027-09-23 2027-10-11 2027-11-03 2027-11-23
"""
JP_HOLIDAYS = frozenset(date.fromisoformat(s) for s in _H.split())
COVERED = range(2020, 2028)
BANK = frozenset(date(y, m, d) for y in COVERED for m, d in ((1, 2), (1, 3), (12, 31)))


def tokyo_business(d: date) -> bool:
    return d.weekday() < 5 and d not in JP_HOLIDAYS and d not in BANK


def gotobi_dates(y0: int, y1: int) -> list[date]:
    out = set()
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            last = calendar.monthrange(y, m)[1]
            for day in {5, 10, 15, 20, 25, last} | ({30} if last >= 30 else set()):
                d = date(y, m, day)
                while not tokyo_business(d):
                    d -= timedelta(days=1)
                out.add(d)
    return sorted(out)


def gotobi_day(d: date) -> bool:
    """Is d (a Tokyo calendar date) a Gotobi day? Raises outside the holiday table's years."""
    if d.year not in COVERED or (d + timedelta(days=10)).year not in COVERED:   # a Gotobi roll can cross the year
        raise ValueError(f"{d}: Japanese holiday table covers {COVERED.start}-{COVERED.stop - 1} only: extend "
                         "msle/strategies/gotobi.py JP_HOLIDAYS")
    return d in set(gotobi_dates(d.year, d.year + (d.month == 12)))
