from observability import run_config, summarise


def test_runs_of_one_chat_share_a_thread_and_get_their_own_id():
    first, second = run_config("u", "c"), run_config("u", "c")
    assert first["metadata"]["thread_id"] == second["metadata"]["thread_id"] == "u:c"
    assert first["run_id"] != second["run_id"]
    assert first["metadata"]["turn_id"] == str(first["run_id"])


def test_summary_of_runs():
    rows = [
        {"status": "success", "seconds": 1.0, "tokens": 10, "thumbs": 1},
        {"status": "error", "seconds": 3.0, "tokens": 5, "thumbs": None},
    ]
    summary = summarise(rows)
    assert (summary["runs"], summary["error_rate"], summary["tokens"]) == (2, 0.5, 15)
    assert summary["median_seconds"] == 2.0 and summary["thumbs_up_rate"] == 1


def test_summary_of_nothing():
    assert summarise([])["runs"] == 0
