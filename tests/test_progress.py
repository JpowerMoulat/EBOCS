from ebocs import FixedEstimate, Settings, search
from ebocs import toy


def test_progress_reports_every_query_of_every_phase_and_changes_nothing():
    t = toy.toy4(17)
    est = lambda: toy.SimulatedBlameEstimator(toy.P4, t.culprit, seed=17)
    events = []
    plain = search(t.pipeline, t.queries, est(), Settings(order_seed=1017))
    r = search(t.pipeline, t.queries, est(), Settings(order_seed=1017), progress=events.append)
    assert [p.config for p in r.staircase] == [p.config for p in plain.staircase] and r.calls == plain.calls
    assert events[0].label == "start" and events[0].done == 0 and events[0].total == 100
    assert events[-1].label.startswith(f"test {len(r.tests)}: ") and "->" in events[-1].label
    assert {e.label for e in events if e.done == e.total} == {e.label for e in events}
    assert events[-1].calls == r.calls and events[-1].price == r.price


def test_progress_with_threads_counts_every_query_once():
    t = toy.toy4(3)
    events = []
    search(t.pipeline, t.queries, FixedEstimate(toy.P4), Settings(max_workers=4, dynamic=False), progress=events.append)
    assert [e.done for e in events if e.label == "start"] == list(range(101))


def test_progress_bar_redraws_in_a_terminal_and_prints_phases_once_in_a_file(monkeypatch):
    import io
    monkeypatch.setenv("COLUMNS", "200")                    # the bar cuts its line to the terminal's width
    from ebocs import Progress, ProgressBar

    class Terminal(io.StringIO):
        def isatty(self):
            return True
    term = Terminal()
    bar = ProgressBar(max_price=3.0, stream=term)
    bar.update(Progress("test 1", 5, 10, 7, 0.25, 2))
    bar.log("a line")
    bar.close()
    out = term.getvalue()
    assert "[##########..........] 5/10 | $0.25/$3.00" in out and "test 1" in out and "a line\n" in out
    plain = io.StringIO()
    bar = ProgressBar(stream=plain)
    for done in range(3):
        bar.update(Progress("start", done, 2, 0, 0.0, 0))
    assert plain.getvalue() == "start ...\n"
