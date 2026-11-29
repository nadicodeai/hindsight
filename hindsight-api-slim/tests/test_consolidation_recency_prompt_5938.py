"""#5938: what the consolidation prompt gives the model to decide recency.

The model is told the time comparisons instead of making them. The behaviour is graded by the
system evals ``recency-same-day-amendment-arrives-first`` and ``noisy-service-catalogue``.
"""


def test_prompt_times_share_one_format() -> None:
    # A fact's time arrives as a datetime with sub-second offsets, an observation's as an ISO string:
    # the model compares them, so both must read the same (#5938).
    from datetime import datetime, timezone

    from hindsight_api.engine.consolidation.consolidator import _prompt_time

    fact = datetime(2026, 10, 21, 9, 48, 0, 10000, tzinfo=timezone.utc)
    assert _prompt_time(fact) == "2026-10-21T09:48Z"
    assert _prompt_time("2026-10-21T10:48:00+00:00") == "2026-10-21T10:48Z"
    assert _prompt_time(None) is None


def test_observation_newer_than_every_input_fact_is_marked() -> None:
    # The model is told the comparison instead of making it (#5938). A message's own time can live
    # only in occurred_* when its session started earlier (#2550), so the latest time counts.
    from datetime import datetime, timezone

    from hindsight_api.engine.consolidation.consolidator import _build_observations_for_llm, _latest_time
    from hindsight_api.engine.response_models import MemoryFact

    amendment = MemoryFact(
        id="new", text="25 free units", fact_type="observation", mentioned_at="2026-10-21T10:48:00+00:00"
    )
    older = MemoryFact(
        id="old", text="no free units", fact_type="observation", mentioned_at="2026-10-21T08:00:00+00:00"
    )
    batch = _latest_time(datetime(2026, 10, 21, 9, 48, tzinfo=timezone.utc), "2026-10-21T00:00:00+00:00")

    marked, unmarked = _build_observations_for_llm([amendment, older], {}, batch)
    assert marked["newer_than_input_facts"] is True
    assert "newer_than_input_facts" not in unmarked
    # A fact stated in an older session but sent later is newer than an observation in between.
    assert _latest_time("2026-07-01T09:00:00+00:00", "2026-07-10T18:30:00+00:00").day == 10


def test_future_deadline_does_not_mark_earlier_observation_newer() -> None:
    from datetime import datetime, timezone

    from hindsight_api.engine.consolidation.consolidator import _build_observations_for_llm, _stated_time
    from hindsight_api.engine.response_models import MemoryFact

    # Stated Sept 1 about a delivery due Nov 27: occurred_end is in the future,
    # but a Sept 29 or Nov 16 update is still newer than the Sept 1 statement.
    scheduled = MemoryFact(
        id="sched",
        text="Order due Nov 27",
        fact_type="observation",
        mentioned_at="2026-09-01T08:00:00+00:00",
        occurred_start="2026-09-01T08:00:00+00:00",
        occurred_end="2026-11-27T00:00:00+00:00",
    )
    later_statement = MemoryFact(
        id="later",
        text="Stated Nov 20",
        fact_type="observation",
        mentioned_at="2026-11-20T08:00:00+00:00",
    )
    update_fact_time = _stated_time(
        datetime(2026, 9, 29, 8, 0, tzinfo=timezone.utc),
        datetime(2026, 9, 29, 8, 0, tzinfo=timezone.utc),
        datetime(2026, 9, 29, 8, 0, tzinfo=timezone.utc),
    )

    built_sched, built_later = _build_observations_for_llm([scheduled, later_statement], {}, update_fact_time)
    assert "newer_than_input_facts" not in built_sched
    assert built_later["newer_than_input_facts"] is True
    # When mentioned_at is absent, occurred_* still serves as fallback.
    assert _stated_time(None, "2026-07-01T09:00:00+00:00", "2026-07-10T18:30:00+00:00").day == 10
