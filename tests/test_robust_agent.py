"""Robust agent loop (policy/commander/robust_agent.py) with a fake episode and a scripted model: no simulator."""
import json

from policy.commander.phrasebook import canonical_sentence
from policy.commander.robust_agent import Agent


class FakeEp:
    def __init__(self, horizon=2000, succeed_after=None):
        self.lang, self.horizon, self.steps, self.success, self.log = "do the job", horizon, 0, False, []
        self.succeed_after = succeed_after

    def images(self):
        return {}

    def run_skill(self, skill, sentence, max_seconds, extra=None):
        self.steps += int(max_seconds * 20)
        self.log.append({"skill": skill, "sentence": sentence, "progress": "", **(extra or {})})
        if self.succeed_after and len(self.log) >= self.succeed_after:
            self.success = True
        return {"robot_seconds": max_seconds, "robot_seconds_left": (self.horizon - self.steps) / 20}


class FakeChat:
    def __init__(self, replies):
        self.replies, self.n, self.prompt_tokens, self.completion_tokens, self.seconds = list(replies), 0, 0, 0, 0.0
        self.seen = []

    def __call__(self, messages):
        self.n += 1
        self.seen.append(messages[-1])
        return json.dumps(self.replies.pop(0))


def step(skill="OpenDrawer", sentence="open the drawer", sec=10):
    return {"skill": skill, "sentence": sentence, "max_seconds": sec, "done_when": "drawer open"}


def agent(replies, ep=None, **kw):
    ep = ep or FakeEp()
    return Agent(ep, FakeChat(replies), image_fn=lambda: [], **kw), ep


def test_base_done_and_done_check():
    a, ep = agent([{"action": "run_skill", **step()}, {"action": "done"}])
    assert a.go() == "done" and len(ep.log) == 1 and a.chat.n == 2
    a, ep = agent([{"action": "done"}, {"action": "run_skill", **step()}, {"action": "done"}, {"action": "done"}],
                  done_check=True)
    assert a.go() == "done" and len(ep.log) == 1 and a.c["n_done_check"] == 1 and a.chat.n == 3


def test_plan_runs_all_steps_with_one_call():
    a, ep = agent([{"plan": [step(), step("TurnOnSinkFaucet", "turn on the water")]}], plan=True)
    assert a.go() == "plan_complete" and a.chat.n == 1 and len(ep.log) == 2 and a.c["n_steps_unverified"] == 2


def test_verify_without_retry_moves_on():
    a, ep = agent([{"plan": [step(), step()]}, {"done": "no"}, {"done": "yes"}], plan=True, verify=True)
    assert a.go() == "plan_complete" and len(ep.log) == 2 and a.c["n_no"] == 1 and a.c["n_yes"] == 1


def test_retry_uses_corrected_sentence_then_moves_on():
    replies = [{"plan": [step(), step("TurnOnSinkFaucet", "turn on the water")]},
               {"done": "no", "skill": "OpenDrawer", "sentence": "open the left drawer"},
               {"done": "yes"}, {"done": "yes"}]
    a, ep = agent(replies, plan=True, verify=True, retries=2)
    assert a.go() == "plan_complete"
    assert [l["sentence"] for l in ep.log] == ["open the drawer", "open the left drawer", "turn on the water"]
    assert [l["attempt"] for l in ep.log] == [1, 2, 1] and a.c["n_retry"] == 1


def test_retries_capped():
    replies = [{"plan": [step()]}] + [{"done": "no", **step()}] * 2 + [{"done": "no"}]
    a, ep = agent(replies, plan=True, verify=True, retries=2)
    assert a.go() == "plan_complete" and len(ep.log) == 3 and a.c["n_no"] == 3


def test_recover_refuses_a_repeat_once():
    replies = [{"plan": [step()]}, {"done": "no", **step()}, {"done": "no", **step()},
               {"skill": "OpenCabinet", "sentence": "open the cabinet door"}, {"done": "yes"}]
    a, ep = agent(replies, plan=True, verify=True, retries=2, recover=True)
    assert a.go() == "plan_complete"
    assert [l["skill"] for l in ep.log] == ["OpenDrawer", "OpenDrawer", "OpenCabinet"] and a.c["n_recover"] == 1
    assert "failed 2 times" in json.dumps(a.chat.seen[2])


def test_final_check_adds_missing_steps():
    replies = [{"plan": [step()]}, {"done": "yes"}, {"done": "no", "plan": [step("TurnOnSinkFaucet", "turn on water")]},
               {"done": "yes"}, {"done": "yes"}]
    a, ep = agent(replies, plan=True, verify=True, final_check=True)
    assert a.go() == "plan_complete_checked" and len(ep.log) == 2 and a.c["n_final"] == 2


def test_stops_on_task_success_and_time():
    a, ep = agent([{"plan": [step(), step(), step()]}], ep=FakeEp(succeed_after=2), plan=True)
    assert a.go() == "task_success" and len(ep.log) == 2
    a, ep = agent([{"plan": [step(sec=40)] * 5}], ep=FakeEp(horizon=1000), plan=True)
    assert a.go() == "out_of_time" and len(ep.log) == 2


def test_canon_applied_to_sentence():
    a, ep = agent([{"plan": [step("TurnOnSinkFaucet", "run the water by turning the faucet handle on")]}],
                  plan=True, canon=True)
    a.go()
    assert ep.log[0]["sentence"] == "Turn on the sink faucet." and "faucet handle" in ep.log[0]["agent_sentence"]


def test_phrasebook():
    assert canonical_sentence("TurnOffStove", "turn on the front-left burner") == "Turn on the front left burner of the stove."
    assert canonical_sentence("PickPlaceCounterToCabinet", "pick up the smaller bowl and put it in the cabinet",
                              categories=["bowl"]) == "Pick the smaller bowl from the counter and place it in the cabinet."
    assert canonical_sentence("PickPlaceSinkToCounter", "x", obj="lettuce", tgt="sink") == \
        "Pick the lettuce from the counter and place it in the sink."
    assert canonical_sentence("TurnOnMicrowave", "press start on the coffee machine") == \
        "Press the start button on the coffee machine."
    assert canonical_sentence("TurnOnElectricKettle", "switch the kettle on") == \
        "Press down the lever to turn on the electric kettle."
