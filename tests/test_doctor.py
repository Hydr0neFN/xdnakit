# SPDX-License-Identifier: Apache-2.0
"""tools/doctor.py without an NPU: every check reports, failures carry a fix line, the exit code is non-zero."""
import importlib.util
import pathlib

spec = importlib.util.spec_from_file_location("doctor", pathlib.Path(__file__).resolve().parent.parent / "tools" / "doctor.py")
doctor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(doctor)


def test_no_npu_fails_with_a_fix_per_failure(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(doctor, "SYSFS", str(tmp_path))
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)          # no xrt-smi
    assert doctor.main() == 1
    out = capsys.readouterr().out.splitlines()
    results = [l for l in out if l.startswith(("PASS", "FAIL"))]
    assert len(results) == len(doctor.CHECKS)
    assert results[0].startswith("FAIL  device")
    for i, line in enumerate(out):
        if line.startswith("FAIL"):
            assert out[i + 1].lstrip().startswith("fix: ")


def test_count_contexts():
    def report(partitions):
        return {"devices": [{"aie_partitions": {"partitions": partitions}}]}
    assert doctor.count_contexts(report("")) == 0                           # xrt-smi's form for no contexts
    assert doctor.count_contexts(report([{"hw_contexts": [{}, {}]}, {"hw_contexts": [{}]}])) == 3
    assert doctor.count_contexts(None) is None
