# SPDX-License-Identifier: Apache-2.0
"""design/build.py says what is wrong: unknown design name, bad graph. --dry needs no toolchain."""
import json, os, sys
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from design import build, graph   # noqa: E402


def test_unknown_name_lists_valid_names(capsys):
    assert build.main(["--dry", "nope", "res3_block"]) == 1
    out = capsys.readouterr().out
    assert "unknown design 'nope'" in out and "Valid names: " in out and " res3_block " in out
    assert "DRY res3_block ok" in out                              # one bad name does not stop the others


def test_bad_graph_names_the_cause(tmp_path, monkeypatch, capsys):
    layer = dict(name="c", k=1, s=1, pad=0, cin=64, cout=64, out="y", **{"in": "nothere"})
    os.mkdir(tmp_path / "graphs")
    (tmp_path / "graphs" / "bad.json").write_text(json.dumps(dict(inputs={"x": [8, 8, 64]}, output="y", layers=[layer])))
    monkeypatch.setattr(graph, "ROOT", str(tmp_path))
    monkeypatch.setitem(build.DESIGNS, "bad", lambda: graph.design("bad"))
    assert build.main(["--dry", "bad"]) == 1
    out = capsys.readouterr().out
    assert "BUILD bad FAILED: KeyError: 'nothere'" in out and "Traceback" in out
