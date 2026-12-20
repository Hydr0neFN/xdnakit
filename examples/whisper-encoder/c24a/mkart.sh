#!/bin/bash
# mkart.sh FEDIR: artifact whisper-int8e3b-npu-c24a = c23b (cp -al) + fe_insts.bin (FEDIR/fe_insts.bin, c5 NPU frontend in the X context) + own manifest
set -eu
MD=${MODELS:-$HOME/models}; N=$MD/whisper-int8e3b-npu-c24a; FE=$1
[ -e $N ] && { echo "exists"; exit 3; }
cp -al $MD/whisper-int8e3b-npu-c23b $N
rm $N/manifest.json
cp $FE/fe_insts.bin $N/fe_insts.bin
python3 - $MD/whisper-int8e3b-npu-c23b/manifest.json $N <<'EOF'
import json, sys, hashlib
m = json.load(open(sys.argv[1])); n = sys.argv[2]
m["files"]["fe_insts"] = "fe_insts.bin"
m["sha256"]["fe_insts.bin"] = hashlib.sha256(open(n + "/fe_insts.bin", "rb").read()).hexdigest()
m["fe"] = "npu"
m["c24a"] = {"base": "c23b", "build": "examples/whisper-encoder/c24a (fe_build.py -> build/fe1, c3/mkmerge.py -> build/m_fe1/fe_insts.bin)",
             "note": "Phase D: Whisper frontend (conv1 k3 + GELU, conv2 k3 s2 + GELU) on the NPU as bf16 GEMM rounds inside the X context "
                     "(F_rb prelude as c2a; 16 cores, no new hw context); host: bf16 mel in, bf16 x0 out + positional embedding (npu_enc_i8f._frontend_npu); "
                     "W tiles packed at init from the conv weights"}
m["attn_kernel"] += "; c24a: NPU frontend in the X context (manifest fe=npu, npu_enc_i8f._frontend_npu)"
json.dump(m, open(n + "/manifest.json", "w"), indent=1)
EOF
ls -la $N | head -30
