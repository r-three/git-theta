from git_theta.merges.average import Average, AverageOursOriginal, AverageTheirsOriginal
from git_theta.merges.take import TakeOriginal, TakeThem, TakeUs
from git_theta.scripts.git_theta_merge import (
    filter_actions,
    make_short_cuts,
    with_short_cut_aliases,
)
from git_theta.utils import DiffState


def test_merge_menu_shortcuts_use_the_same_branch_letters():
    handlers = {
        handler.NAME: handler
        for handler in (
            Average,
            AverageOursOriginal,
            AverageTheirsOriginal,
            TakeUs,
            TakeThem,
            TakeOriginal,
        )
    }
    assert make_short_cuts(handlers) == {
        "avg-ab": Average,
        "avg-ao": AverageOursOriginal,
        "avg-bo": AverageTheirsOriginal,
        "ta": TakeUs,
        "tb": TakeThem,
        "to": TakeOriginal,
    }


def test_only_active_handlers_accept_legacy_shortcuts():
    handlers = {handler.NAME: handler for handler in (TakeUs, TakeThem, TakeOriginal)}
    actions = filter_actions(DiffState.CHANGED_A, make_short_cuts(handlers))
    accepted = with_short_cut_aliases(actions)

    assert accepted["ta"] is accepted["tu"] is TakeUs
    assert "tu" not in actions
    assert "tb" not in accepted
    assert "tt" not in accepted


def test_plugin_shortcut_takes_priority_over_a_legacy_alias():
    class Plugin(TakeOriginal):
        NAME = "plugin"
        SHORT_CUT = "avg-to"

    handlers = {handler.NAME: handler for handler in (AverageTheirsOriginal, Plugin)}
    actions = make_short_cuts(handlers)
    assert with_short_cut_aliases(actions)["avg-to"] is Plugin
    assert actions["avg-bo"] is AverageTheirsOriginal
    assert (
        with_short_cut_aliases({"avg-bo": AverageTheirsOriginal})["avg-to"]
        is AverageTheirsOriginal
    )


def test_a_plugin_collision_still_gets_an_available_string_shortcut():
    class Plugin(TakeOriginal):
        NAME = "z-plugin"
        SHORT_CUT = "ta"

    handlers = {handler.NAME: handler for handler in (TakeUs, Plugin)}
    actions = make_short_cuts(handlers, reserved=frozenset({"1", "q"}))
    assert actions == {"ta": TakeUs, "2": Plugin}
