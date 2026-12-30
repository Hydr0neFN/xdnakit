#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""doctor.py: check that this machine (or container) can run the NPU. Read-only, standard library only.

One PASS or FAIL line per check, with a fix line under each FAIL. Exit 0 when all pass, 1 otherwise.
Run it where the NPU code runs: in the container, `tools/dk.sh --npu python3 tools/doctor.py`."""
import glob
import importlib
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile

SYSFS = "/sys/class/accel"
DEVDIR = "/dev/accel"
CPUINFO = "/proc/cpuinfo"
XDNA1, XDNA2 = "0x1502", "0x17f0"
MAX_CONTEXTS = 6                      # amdxdna's hardware context limit on XDNA1
MEMLOCK_MIN = 1 << 30
CONTAINER = "run it in the toolchain container: tools/dk.sh --npu python3 tools/doctor.py (docs/toolchain.md)"


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def find_npu():
    """(name, sysfs device dir) of the first AMD accel device, or (None, None)."""
    for d in sorted(glob.glob(SYSFS + "/accel*")):
        if read(d + "/device/vendor") == "0x1022":
            return os.path.basename(d), d + "/device"
    return None, None


def xrt_report(report):
    """The JSON of `xrt-smi examine -r <report>`, or None."""
    if not shutil.which("xrt-smi"):
        return None
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "r.json")
        try:
            subprocess.run(["xrt-smi", "examine", "-r", report, "-f", "JSON", "-o", out], capture_output=True, timeout=60)
            with open(out) as f:
                return json.load(f)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None


def check_device():
    name, sys_dev = find_npu()
    if name is None:
        return False, "no AMD NPU in " + SYSFS, "needs a Ryzen 7040 or 8040 with the amdxdna driver loaded (sudo modprobe amdxdna)"
    dev = read(sys_dev + "/device")
    node = f"{DEVDIR}/{name}"
    if dev == XDNA2:
        return False, f"{node} is XDNA2 (device {dev})", "not supported: this engine targets XDNA1 only"
    if dev != XDNA1:
        return False, f"{node} has unknown device id {dev!r}", "this engine targets XDNA1 (device 0x1502) only"
    if not os.path.exists(node):
        return False, f"{node} is missing", "in Docker pass --device " + node + " (tools/dk.sh --npu does)"
    return True, f"XDNA1 at {node}", ""


def check_driver():
    name, sys_dev = find_npu()
    drv = os.path.basename(os.path.realpath(sys_dev + "/driver")) if name and os.path.exists(sys_dev + "/driver") else ""
    return drv == "amdxdna", f"kernel {os.uname().release}, driver {drv or 'none'}", \
        "the amdxdna kernel module must be bound to the NPU (Linux 6.14 or newer: sudo modprobe amdxdna)"


def check_firmware():
    name, sys_dev = find_npu()
    fw = read(sys_dev + "/fw_version") if name else ""
    return bool(fw), f"NPU firmware {fw or 'not reported'}", "install the NPU firmware (linux-firmware, amdnpu/), then reboot"


def xrt_version():
    """The XRT version in the text of `xrt-smi examine` (it works without a device, unlike the JSON reports), or ""."""
    if not shutil.which("xrt-smi"):
        return ""
    try:
        out = subprocess.run(["xrt-smi", "examine"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    m = re.search(r"^XRT\s*\n\s*Version\s*:\s*([\d.]+)", out, re.M)
    return m.group(1) if m else ""


def check_xrt():
    ver = xrt_version()
    return bool(ver), f"XRT {ver} (verified with 2.25)" if ver else "xrt-smi not found or not working", CONTAINER


def check_pyxrt():
    try:
        m = importlib.import_module("pyxrt")
    except Exception as e:                                                  # ImportError, or a broken native library
        return False, f"cannot import pyxrt: {e}", CONTAINER + "; in a venv use --system-site-packages with python3-xrt"
    return True, f"pyxrt from {getattr(m, '__file__', '?')}", ""


def check_memlock():
    soft = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    ok = soft == resource.RLIM_INFINITY or soft >= MEMLOCK_MIN
    shown = "unlimited" if soft == resource.RLIM_INFINITY else f"{soft // 1024} kB"
    return ok, f"memlock limit {shown}", \
        "Docker: --ulimit memlock=-1; host: set memlock unlimited in /etc/security/limits.d/ and log in again"


def check_group():
    name, _ = find_npu()
    if name is None:
        return False, "no NPU device node to open", "see the device check"
    node = f"{DEVDIR}/{name}"
    ok = os.access(node, os.R_OK | os.W_OK)
    return ok, f"{node} {'is' if ok else 'is not'} readable and writable by this user", \
        "host: sudo usermod -aG render $USER, log in again; Docker: --group-add $(getent group render | cut -d: -f3)"


def count_contexts(report):
    """Running hardware contexts in an `aie-partitions` report, or None when it has no such section."""
    parts = [d["aie_partitions"].get("partitions") for d in (report or {}).get("devices", []) if "aie_partitions" in d]
    if not parts:
        return None
    return sum(len(p.get("hw_contexts") or []) for ps in parts for p in (ps or []))


def check_contexts():
    n = count_contexts(xrt_report("aie-partitions"))
    if n is None:
        return False, "cannot query the hardware contexts", "needs xrt-smi and access to the NPU (see the checks above)"
    return n < MAX_CONTEXTS, f"{max(MAX_CONTEXTS - n, 0)} of {MAX_CONTEXTS} hardware contexts free", \
        "stop other NPU programs (xrt-smi examine -r aie-partitions lists their pids)"


def check_avx512():
    flags = set(re.findall(r"\bavx512\w+", read(CPUINFO)))
    ok = {"avx512f", "avx512bw", "avx512vl"} <= flags
    return ok, f"AVX-512 (f, bw, vl) {'present' if ok else 'missing'}", \
        "only NPU OCR recognition needs it (runtime/ocr_pack.c); layout and your own graphs run without"


CHECKS = [("device", check_device), ("driver", check_driver), ("firmware", check_firmware), ("XRT", check_xrt),
          ("pyxrt", check_pyxrt), ("memlock", check_memlock), ("access", check_group), ("contexts", check_contexts),
          ("AVX-512", check_avx512)]


def main():
    failed = 0
    for name, check in CHECKS:
        ok, what, fix = check()
        print(f"{'PASS' if ok else 'FAIL'}  {name:9} {what}")
        if not ok:
            failed += 1
            print(f"      fix: {fix}")
    print(f"{len(CHECKS) - failed} of {len(CHECKS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
