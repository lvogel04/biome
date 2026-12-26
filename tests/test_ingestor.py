import unittest
from unittest.mock import Mock, patch

from inspect_ai.model import ChatMessageTool
from inspect_ai.tool import ToolCallError

from berth.extraction.ingestor import Ingestor


class IngestorTests(unittest.TestCase):
    @patch("berth.extraction.ingestor.select_timeline")
    @patch("berth.extraction.ingestor.transcript_branches")
    def test_preserves_separate_tool_errors(self, branches, _timeline):
        error = ToolCallError(type="unknown", message="Error 503")
        branches.return_value = [
            [
                ChatMessageTool(
                    id=str(i), content=text, error=error, tool_call_id="call"
                )
                for i, text in enumerate(["", "Partial", "Error 503"])
            ]
        ]
        log = Mock()
        log.eval.model_roles = {"target": Mock(model="model")}
        (trajectory,) = Ingestor().extract_trajectories(log, Mock(uuid="audit"))
        self.assertEqual(
            [m.content for m in trajectory.messages],
            ["Error 503", "Partial\nError 503", "Error 503"],
        )
