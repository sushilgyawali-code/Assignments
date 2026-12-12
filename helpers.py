# helpers.py
# Small shared code used by step1_clean_data.py and app.py

import pandas as pd

# Dashain (Vijaya Dashami) dates in AD. Please check these with a Nepali calendar.
DASHAIN_DATES = [
    "2013-10-14", "2014-10-03", "2015-10-22", "2016-10-11", "2017-09-30",
    "2018-10-19", "2019-10-08", "2020-10-26", "2021-10-15", "2022-10-05",
    "2023-10-24", "2024-10-12", "2025-10-02", "2026-10-21", "2027-10-10",
]


def festival_flag(date_value):
    # returns 1 if the date is within 15 days BEFORE Dashain, otherwise 0
    date_value = pd.Timestamp(date_value)
    for d in DASHAIN_DATES:
        days_to_festival = (pd.Timestamp(d) - date_value).days
        if days_to_festival >= 0 and days_to_festival <= 15:
            return 1
    return 0
