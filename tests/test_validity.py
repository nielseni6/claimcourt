"""Research-validity properties: anonymization, position shuffling, panel size."""
from conftest import invoke

import pcj.nodes as nodes


def judge_prompts(scripted):
    return [c["human"] for c in scripted.calls if c["system"] == nodes.JUDGE_SYS]


def test_judges_never_see_author_names(cfg, scripted):
    invoke(cfg)
    for human in judge_prompts(scripted):
        assert "(by " not in human  # old header format leaked model names


def test_judges_never_see_critic_names(cfg, scripted):
    scripted.verdict = "revise"
    invoke(cfg)
    for human in judge_prompts(scripted):
        assert '"critic_model"' not in human


def test_critics_never_see_author_names(cfg, scripted):
    invoke(cfg)
    for c in scripted.calls:
        if c["system"] == nodes.CRITIC_SYS:
            header = next(ln for ln in c["human"].splitlines()
                          if ln.startswith("CANDIDATE ANSWER"))
            assert ", by " not in header  # old format: (id=0, by model/name)


def test_revising_author_never_sees_critic_name(cfg, scripted):
    scripted.verdict = "revise"
    invoke(cfg)
    for c in scripted.calls:
        if c["system"] == nodes.REVISE_SYS:
            assert '"critic_model"' not in c["human"]


def test_presentation_order_recorded_and_valid(cfg, scripted):
    s = invoke(cfg)
    ids = {c["id"] for c in s["candidates"]}
    for entry in s["decision"]["panel"]:
        assert sorted(entry["presentation_order"]) == sorted(ids)


def test_presentation_order_deterministic_per_judge(cfg, scripted):
    s1 = invoke(cfg)
    s2 = invoke(cfg)
    orders1 = {p["judge_model"]: p["presentation_order"] for p in s1["decision"]["panel"]}
    orders2 = {p["judge_model"]: p["presentation_order"] for p in s2["decision"]["panel"]}
    assert orders1 == orders2  # reproducible across runs


def test_panel_orders_differ_across_judges(cfg, scripted):
    s = invoke(cfg)
    orders = [tuple(p["presentation_order"]) for p in s["decision"]["panel"]]
    assert len(set(orders)) > 1  # 5 judges, 6 permutations: shuffle is doing work


def test_panel_size_full(cfg, scripted):
    s = invoke(cfg)
    assert s["decision"]["panel_size"] == {"intended": len(cfg.judges), "actual": len(cfg.judges)}


def test_panel_size_records_dropout(cfg, scripted):
    scripted.fail_json_always = {"c-grok"}
    s = invoke(cfg)
    assert s["decision"]["panel_size"] == {"intended": 5, "actual": 4}
