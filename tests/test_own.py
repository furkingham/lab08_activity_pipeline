# Your own tests (at least 2, besides the example). They must test real code.
from activity.windows import make_windows
from tests.test_pipeline import rec


def test_example_one_short_recording_gives_no_window():
    assert len(make_windows(rec("R1", "S01", "walking", 99))) == 0


# TODO: your tests
