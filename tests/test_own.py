# Your own tests (at least 2, besides the example). They must test real code.
from activity.windows import make_windows
from tests.test_pipeline import rec


def test_example_one_short_recording_gives_no_window():
    assert len(make_windows(rec("R1", "S01", "walking", 99))) == 0


import pandas as pd
from activity.data import prepare


def test_prepare_maps_stair_and_stand():
    raw = pd.concat([rec("R1", "S01", " Stair ", 2), rec("R2", "S01", "STAND", 2)])
    assert set(prepare(raw)["activity"]) == {"stairs", "standing"}


def test_window_start_is_position_not_time():
    df = rec("R1", "S01", "walking", 200)
    df["t_ms"] += 5000
    assert list(make_windows(df)["start"]) == [0, 100]