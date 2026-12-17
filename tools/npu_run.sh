#!/bin/bash
# npu_run.sh <cmd...>: run one NPU command in the container with a hang check before and after.
# Exit 3 = hang or driver error: stop all NPU work, do not reset or reload the device.
# NPU_LOCK: a lock file that must exist (the caller owns it), so two jobs never share the device.
cd "$(dirname "$0")/.."
bad() { { sudo -n dmesg 2>/dev/null || journalctl -k -b --no-pager -o short-monotonic; } | grep -ciE "amdxdna.*(err|fail|timeout|bad)|smu cmd|mailbox|aie2_tdr|Channel in bad"; }
[ -z "$NPU_LOCK" ] || [ -e "$NPU_LOCK" ] || { echo "no lock file $NPU_LOCK"; exit 4; }
# Ph1g: a device that failed the core check after a hang gets no further run (hw_seq.sh writes HUNG into the lock).
[ -z "$NPU_LOCK" ] || [ ! -e "$NPU_LOCK" ] || ! grep -q HUNG "$NPU_LOCK" || { echo "lock says HUNG: no NPU run until reboot"; exit 4; }
a=$(bad)
timeout --kill-after=30 "${LIMIT:-120}" tools/dk.sh --npu "$@"; rc=$?
b=$(bad)
[ "$a" = "$b" ] || { echo "HANG: new driver messages ($a -> $b)"; exit 3; }
[ $rc = 124 ] && { echo "HANG: time limit"; exit 3; }
exit $rc
