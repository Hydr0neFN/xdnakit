# Run your own CNN

`tools/run_graph.py` takes a list of convolution layers and your weights, builds an NPU design for them in the toolchain container, and runs it on one input. You do not write NPU code.

Before you start: the two images from the [README quick start](../README.md#quick-start), and an XDNA1 NPU for the run step. Read [safety.md](safety.md) once: a hung NPU needs a reboot.

## Worked example

[examples/custom-graph](../examples/custom-graph) has a three layer PyTorch CNN (conv + BatchNorm + ReLU, conv + ReLU, 1x1 conv) and its [graph.json](../examples/custom-graph/graph.json). The weights are random: the example checks that the NPU computes what PyTorch computes. Run the four commands from the repository root; all files stay inside the repository, because only that directory is visible in the containers.

```bash
IMG=xdnakit:server tools/dk.sh python3 examples/custom-graph/export.py work/tiny        # weights, input, PyTorch's output
tools/dk.sh python3 tools/run_graph.py build examples/custom-graph/graph.json           # NPU design -> build/user_graph/
tools/npu_run.sh python3 tools/run_graph.py run examples/custom-graph/graph.json \
    --weights work/tiny/w.npz --input work/tiny/x.npy --out work/tiny/y.npy --check     # the NPU step
IMG=xdnakit:server tools/dk.sh python3 examples/custom-graph/export.py work/tiny --compare work/tiny/y.npy
```

Expected: the run step ends with `CHECK PASS` (the NPU against a CPU implementation of the same bf16 arithmetic), and the last step prints a cosine of 0.999 or more, the same class as PyTorch, and `COMPARE PASS`.

## Your own model

Three inputs: the layer list, the weights, the input tensor.

### GRAPH.json

```json
{"inputs": {"x": [64, 64, 1]},
 "output": "y",
 "layers": [
  {"name": "a", "k": 3, "s": 2, "pad": 1, "cin": 1, "cout": 16, "in": "x", "out": "y", "relu": true, "dtype": "bf16"}]}
```

- `inputs`: one tensor, `[height, width, channels]`.
- `output`: the `out` of the last layer.
- `layers`, in run order: `name`, kernel size `k`, stride `s`, `pad`, `cin`, `cout`, the tensor read (`in`) and written (`out`), `relu` (default false), `dtype` (`"int8"`, the default, or `"bf16"`, the same in every layer).
- `res`: the name of an earlier tensor with the shape of this layer's output; it is added before the ReLU.
- `"op": "maxpool"`: bf16 only, `k` 2, `s` 2, `pad` 0, `cin` equal to `cout`.

### Weights (`--weights W.npz`)

| key | shape | int8 | bf16 |
|---|---|---|---|
| `<layer>.w` | `[cout, cin, k, k]` (PyTorch's order) | int8 | float |
| `<layer>.bias` | `[cout]`, optional | integers, added to the int32 sum | float |
| `<layer>.scale` | scalar or `[cout]` | required | not used |
| `<layer>.res_scale` | scalar or `[cout]` | required with `res` | not used |

An int8 layer computes `clip(round((conv(x, w) + bias) * scale + res * res_scale), lo, 127)`, with `lo` 0 with `relu` and -128 without, round half to even. The hardware multiplies by an integer below 2^15 and shifts, with one shift per block of 8 channels, so a scale keeps at most 15 significant bits, and fewer when it is much smaller than the largest scale in its block; `--check` compares against that exact arithmetic. Quantizing a float model to int8 (choosing the scales) is your job; this tool runs the result.

A bf16 layer uses your float weights and input rounded to bf16, and `relu(conv + bias + res)` rounded to bf16.

### Input and output (`--input X.npy`, `--out Y.npy`)

`[height, width, channels]`, channels last (from a PyTorch tensor: `x[0].permute(1, 2, 0)`). The type is int8 for an int8 graph and float for a bf16 graph. The output uses the same layout.

### What goes where

- BatchNorm: fold it into the convolution before you export (`torch.nn.utils.fuse_conv_bn_eval`, as in the example).
- Global pooling, linear layers, softmax, argmax, box decoding: run them on the CPU on `Y.npy`, as `compare` in the example does.
- Other activations than ReLU, grouped or depthwise convolution, upsampling, concatenation: not supported.

## Limits

- Channels 1 to 256. The engine works on blocks of 128, so the runner pads with zeros: 3 channels cost as much as 128.
- `(k, s, pad)`: (1,1,0), (1,2,0), (2,2,0), (3,1,0), (3,1,1), (3,2,0), (3,2,1).
- Height and width of every layer output: multiples of 16, and `(h/16) * (w/16)` at most 126 (176 x 176 is the largest square).
- With at most 128 channels, every shape above builds, except a bf16 `res` with `k` 3.
- With 129 to 256 channels, 1x1 layers and some 3x3 layers build. `build` refuses the others with `cannot schedule layer NAME` (a DMA or memory limit of the engine). Nothing has run on the NPU at that point.

## Exit codes

0: done (and `CHECK PASS` with `--check`). 1: a bad argument, graph or file; the message says which. 2: `CHECK FAIL`; the output differs from the CPU reference, please report it with the graph and weights. 3: hang. Stop all NPU work, do not retry, do not reset or reload the device, reboot.

Run `build` again after you change the graph. New weights or a new input need no new build.
