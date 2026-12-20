#!/bin/bash
# mkart.sh: whisper-int8e3b-npu-c26a = c25a (cp -al) + t3b_x.xclbin (X5: c25a X + F5_rb col-0 core tiles) + c2a_fc2_insts.bin (m5: prelude X5->F5_rb + F5_rb fc2 on 20 cores) + new manifest
set -eu
MD=${MODELS:-$HOME/models}; C7=$(cd "$(dirname "$0")" && pwd); N=$MD/whisper-int8e3b-npu-c26a
[ -e $N ] && { echo "exists"; exit 3; }
cp -al $MD/whisper-int8e3b-npu-c25a $N
rm $N/manifest.json $N/t3b_x.xclbin $N/c2a_fc2_insts.bin
cp $C7/x5/t3b_x5.xclbin $N/t3b_x.xclbin
cp $C7/m5e/m_fc2.bin $N/c2a_fc2_insts.bin
python3 - $MD/whisper-int8e3b-npu-c25a/manifest.json $N <<'PY'
import json, sys, hashlib
m = json.load(open(sys.argv[1])); n = sys.argv[2]
for f in ("t3b_x.xclbin", "c2a_fc2_insts.bin"):
    m["sha256"][f] = hashlib.sha256(open(n + "/" + f, "rb").read()).hexdigest()
m["c26a"] = {"base": "c25a", "build": "examples/whisper-encoder/c26a (f5_prog.py/f5_build.py -> build/f5a; x5b.py + bootgen + x5make.py -> x5/t3b_x5.xclbin; mkmerge5.py -> m5e/m_fc2.bin)",
             "note": "Phase F: fc2 on 20 GEMM cores (phys cols 0-4; col 0 fed via shims 1/2): X context = c25a X + col-0 core tiles (same ELF/BDs/locks), fc2 prelude X5 -> F5_rb, 4 j-rounds x 6 waves (was 5 x 6)"}
m["attn_kernel"] += "; c26a: fc2 on 20 cores inside the X context (F5_rb, col 0 compute)"
json.dump(m, open(n + "/manifest.json", "w"), indent=1)
PY
ls -la $N | head -30
