from copy import deepcopy
import json
from pathlib import Path

import pytest

from minisweagent.agents.context import ContextConfig, ContextManager
from minisweagent.agents.default import DefaultAgent
from minisweagent.models.test_models import DeterministicModel, make_output


def history(kind="text", command="cat file", code=0):
    messages = [{"role": "system", "content": "constraints"}, {"role": "user", "content": "task approval"}]
    for i in range(4):
        messages.append({"role": "assistant", "content": "reasoning", "extra": {"actions": [{"command": command, "tool_call_id": str(i)}]}})
        message = {"role": "user", "content": "A" * 5000, "extra": {"returncode": code, "raw_output": "A" * 5000}}
        if kind == "tool":
            message.update(role="tool", tool_call_id=str(i))
        elif kind == "response":
            message = {"type": "function_call_output", "call_id": str(i), "output": message["content"], "extra": message["extra"]}
        messages.append(message)
    return messages


@pytest.mark.parametrize(("kind",), [("text",), ("tool",), ("response",)])
def test_views_keep_pairs_history_and_evidence(tmp_path, kind):
    manager = ContextManager(ContextConfig(enabled=True, budget_tokens=1, recent_observations=1), tmp_path / "trace.json")
    messages = history(kind)
    original = deepcopy(messages)
    view = manager.build(messages)
    assert messages == original and len(view) == len(messages)
    assert view[:3] == messages[:3] and view[-2:] == messages[-2:]
    for i in range(3, len(messages), 2):
        assert json.loads(Path(manager.records[i]["evidence"]).read_text(encoding="utf-8")) == messages[i]
        assert view[i].get("call_id") == messages[i].get("call_id")
        assert view[i].get("tool_call_id") == messages[i].get("tool_call_id")
    assert json.loads((manager.directory / "history.json").read_text(encoding="utf-8")) == messages
    assert manager.stats[-1]["after_estimated_tokens"] < manager.stats[-1]["before_estimated_tokens"]
    assert manager.stats[-1]["policies"]["ARCHIVE"] == 3
    assert manager.stats[-1]["budget_exceeded"]


@pytest.mark.parametrize(("command", "code"), [("cat file", 1), ("python modify.py", 0), ("cat file; rm file", 0), ("cat $(python modify.py)", 0), ("rg --pre helper pattern", 0)])
def test_failures_and_unknown_operations_stay_complete(tmp_path, command, code):
    manager = ContextManager(ContextConfig(enabled=True, budget_tokens=1), tmp_path / "trace")
    messages = history(command=command, code=code)
    assert manager.build(messages) == messages


def test_pin_and_multimodal_and_under_budget(tmp_path):
    messages = history()
    manager = ContextManager(ContextConfig(enabled=True), tmp_path / "trace")
    assert manager.build(messages) == messages
    manager.config.budget_tokens = 1
    manager.config.recent_observations = 0
    messages[3]["extra"]["context_policy"] = "PIN"
    messages[5]["content"] = [{"type": "image_url", "image_url": "image"}]
    view = manager.build(messages)
    assert view[3] == messages[3] and view[5] == messages[5]


class Environment:
    def execute(self, action):
        return {"returncode": 0, "output": "A" * 5000, "exception_info": ""}

    def get_template_vars(self):
        return {}

    def serialize(self):
        return {}


class RecordingModel(DeterministicModel):
    def query(self, messages, **kwargs):
        self.received = deepcopy(messages)
        return super().query(messages, **kwargs)


def test_loop_integration_switch_and_task_isolation(tmp_path):
    for enabled in (False, True):
        model = RecordingModel(outputs=[make_output("inspect", [{"command": "cat file"}])] * 2)
        agent = DefaultAgent(model, Environment(), system_template="system", instance_template="{{task}}",
                             cost_limit=0, output_path=tmp_path / "trace.json",
                             context_manager=dict(enabled=enabled, budget_tokens=1, recent_observations=0))
        agent.add_messages(*history())
        agent.step()
        assert len(agent.messages) == 12
        assert (model.received == agent.messages[:10]) is (not enabled)
        data = agent.serialize()
        assert ("context_manager" in data) is enabled
        if enabled:
            assert list(agent.context.directory.glob("execution-*.json"))
        old_directory = agent.context.directory
        agent.config.step_limit = agent.n_calls
        agent.run("new task")
        assert agent.context.directory != old_directory
        assert len(agent.messages) == 3
        assert not agent.context.records


def test_enabled_run_saves_final_history_and_raw_outputs(tmp_path):
    from minisweagent.exceptions import Submitted

    class CompletingEnvironment(Environment):
        def execute(self, action):
            if action["command"] == "finish":
                raise Submitted({"role": "exit", "content": "done", "extra": {"exit_status": "Submitted"}})
            return super().execute(action)

    model = RecordingModel(outputs=[make_output("inspect", [{"command": "cat file"}]),
                                    make_output("complete", [{"command": "finish"}])])
    agent = DefaultAgent(model, CompletingEnvironment(), system_template="constraints", instance_template="{{task}}",
                         cost_limit=0, output_path=tmp_path / "trajectory.json",
                         context_manager=dict(enabled=True, budget_tokens=1, recent_observations=0))
    assert agent.run("approved task")["exit_status"] == "Submitted"
    assert json.loads((agent.context.directory / "history.json").read_text(encoding="utf-8")) == agent.messages
    assert json.loads((tmp_path / "trajectory.json").read_text())["messages"] == agent.messages
    batch = json.loads(next(agent.context.directory.glob("execution-*.json")).read_text(encoding="utf-8"))
    assert batch["actions"][0]["command"] == "cat file"
    assert batch["outputs"][0]["output"] == "A" * 5000
    assert model.received[-1]["content"] == agent.messages[3]["content"]


def test_multiple_calls_and_archive_failure_are_conservative(tmp_path):
    messages = history()
    messages[2]["extra"]["actions"].append({"command": "modify file", "tool_call_id": "other"})
    manager = ContextManager(ContextConfig(enabled=True, budget_tokens=1, recent_observations=0), tmp_path / "trace")
    assert "Duplicate output archived" in manager.build(messages)[3]["content"]
    assert manager.records[3]["command"] == "cat file"
    blocked = tmp_path / "not-directory"
    blocked.write_text("existing evidence")
    manager = ContextManager(ContextConfig(enabled=True, evidence_root=str(blocked)))
    original = deepcopy(messages)
    with pytest.raises(OSError):
        manager.build(messages)
    assert messages == original and blocked.read_text() == "existing evidence"


def test_metadata_does_not_trigger_and_unique_code_stays(tmp_path):
    manager = ContextManager(ContextConfig(enabled=True, budget_tokens=16000, recent_observations=0), tmp_path/"trace")
    messages = history()
    messages[0]["extra"] = {"response": "metadata" * 100000}
    assert manager.build(messages) == messages
    manager.config.budget_tokens = 1
    for i in range(3,len(messages),2):
        messages[i]["extra"]["raw_output"] = str(i) + "X" * 5000
        messages[i]["content"] = str(i) + "X" * 5000
    fresh = ContextManager(manager.config, tmp_path/"another")
    assert fresh.build(messages) == messages
