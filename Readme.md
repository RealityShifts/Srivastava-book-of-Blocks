# Srivastava Book of Blocks

Neural-network building blocks in PyTorch and Flax, with two tools for looking
inside a model built from them: an interactive architecture graph, and a live
monitor for a training run.

| Package | What it is |
| --- | --- |
| [`pytorch_blocks/`](pytorch_blocks) | The blocks in PyTorch, one file per family |
| [`flax_blocks/`](flax_blocks) | The same families in Flax NNX |
| [`visualized/`](visualized) | Trace a model and write its graph as one self-contained HTML file |
| [`monitor/`](monitor) | A web page beside a training loop: statistics and timings of chosen modules, on request |

## Install

The library is used as a git submodule:

```bash
git submodule add https://github.com/RealityShifts/Srivastava-book-of-Blocks.git Blocks
git submodule update --init --recursive
pip install -r Blocks/requirements.txt
```

The examples below assume the folder is named `Blocks` and sits at the root of
your repository. Inside the library every import is relative, so another name
or location works; adjust the import paths.

`requirements.txt` covers both frameworks. For PyTorch alone you need `torch`,
plus `jaxtyping` and `beartype` for the runtime shape checks (see
[Type checks](#type-checks)); `einops` is used by a few blocks.

## The blocks

One file per architectural family, the same names in both frameworks:

| File | Contents |
| --- | --- |
| `core_blocks` | Linear, Conv, Norm, Activation, Residual |
| `attention_blocks` | Self, Cross, Causal, Sparse, Linear, RoPE |
| `transformer_blocks` | Encoder, Decoder, feed-forward variants, MoE |
| `cnn_vision_blocks` | Inception, Dense, SE, CBAM, FPN, ASPP |
| `unet_diffusion_blocks` | UNet, time embedding, CFG, ControlNet, LoRA, IP-Adapter |
| `gan_blocks` | Generator, Discriminator, AdaIN, ModulatedConv |
| `vit_blocks` | PatchEmbed, CLS, Window, ShiftedWindow, MAE |
| `sequence_blocks` | RNN, LSTM, GRU, SSM, SelectiveScan |
| `gnn_blocks` | MessagePassing, GraphConv, GAT |
| `generative_blocks` | VAE, Reparam, autoregressive, Flow, EBM, schedulers |
| `rl_blocks` | Policy, Value, ActorCritic, Replay, target network |
| `memory_retrieval_blocks` | ExternalMemory, RAG, KV cache |
| `embedding_blocks` | Token, Positional, Contrastive, ProjectionHead |
| `optimization_blocks` | Lion, Sophia, schedulers, EMA, mixed precision |
| `multimodal_blocks` | CLIP, PerceiverResampler, Q-Former |
| `efficient_blocks` | Quantization, Pruning, LowRank, parallelism |
| `specialized_blocks` | Neural ODE, FNO, KAN, Capsule, SlotAttention |
| `filters` | Anti-alias blur, alias-free activation |

```python
import torch
from Blocks.pytorch_blocks.core_blocks import ConvBlock

block = ConvBlock(3, 32, 3)
y = block(torch.randn(1, 3, 64, 64))
```

PyTorch blocks are NCHW; Flax blocks are NHWC.

### Type checks

Block `forward` methods carry `jaxtyping` shape annotations, enforced at
runtime by `beartype`. A wrong shape fails at the call with the expected and
actual shapes. Set `CHECK_TYPES=0` in the environment to turn the checks into
no-ops, for speed or for `torch.compile`.

The same decorator also warns about large values (`MagnitudeWarning`), every
time any number goes beyond `|x| > 16` or is NaN. It is independent of
`CHECK_TYPES`.

- **PyTorch** checks every float input and output of every checked call, and
  every parameter of the outermost checked module. It also checks the output
  of **every torch op run inside it** (`MAGNITUDE_INTERMEDIATES=0` to skip
  these). For every `scaled_dot_product_attention` call, whoever makes it, it
  checks the **attention scores** `q k^T * scale`, which fused kernels never
  materialise. One warning per outermost forward lists each place by module
  path, e.g. `blocks.13.attn (Rope3DSelfAttention.forward) > sdpa scores: max
  |x| = 83`. Cost: one device sync per outermost forward, one `amax` per op,
  one extra `q k^T` per attention call (about 1.75x slower forward on CPU in a
  test). Nothing is checked while `torch.compile` traces.
- **Flax** checks block inputs, outputs and parameters (not intermediates or
  attention scores), also inside `jit`.

`MAGNITUDE_LIMIT` sets the threshold (`0` turns it all off).
`MAGNITUDE_IGNORE` is a regex on place names to leave out values that are big
by design, such as RoPE or timestep angles before sin/cos, pixel coordinates,
int8 ranges and masking sentinels. NaN is never left out.

## visualized: the architecture graph

Runs one real forward pass and writes the module graph, with shapes, parameter
counts and FLOPs, as a single HTML file. No server, no CDN.

```python
import torch
from Blocks.visualized.visualize_torch import visualize

visualize(model, torch.randn(1, 3, 224, 224), path="model.html")
```

Flax models use `Blocks.visualized.visualize.visualize` the same way. Details, the command line
and what the page shows: [visualized/README.md](visualized/README.md).

## monitor: look inside a run while it trains

```python
from Blocks.monitor import Monitor

monitor = Monitor(model, port=8891, out_dir="runs/monitor")

for step, (x, y) in enumerate(loader):
    ...                                   # your training step, untouched
    monitor.step(step, probe=lambda: model(x))
```

Open `http://127.0.0.1:8891/`, pick modules on the graph, ask for N
iterations. For those iterations the monitor runs one extra forward with hooks
on the picked modules and reports, per module, the mean, median, mode, min and
max of every input, output and parameter, and the time its forward takes.
Values that are too big, too small or non-finite are colour-marked.
When nothing is requested it does nothing.

![The monitor page](monitor/docs/monitor-overview.png)

On the page:

- **Pick modules** on the graph at any depth, every module at one depth, or
  all of them, then **Collect** for N iterations.
- **Per module**: time (self, inclusive, share of the whole forward), every
  input and output, and every parameter inside it with its gradient. Each
  tensor has mean, median, mode, min, max, a preview of its values and a
  histogram.
- **Colour marks** for problem values, with a legend: blue for too small (all
  zero, constant, vanishing gradient), orange for large, red for dangerous or
  NaN / Inf. The limits are yours to set.
- **Download** any result as a CSV table or as full JSON.
- **Scalars and alerts**: a second page that reads a TensorBoard log
  directory you type in, draws every scalar, and flags NaN / Inf, growing
  activations and weights, vanishing gradients, spikes and a loss turning
  upward. Filter by name or by alert level; new alerts are also printed to
  the training log or sent to a function of yours.

The same from code, without touching the page:

```python
# one pass on an input of your own, every module, right now
result = monitor.measure(lambda: model(my_input))

# chosen modules, three passes
result = monitor.measure(lambda: model(my_input), ["encoder", "decoder.1"], n=3)

# ask for the next 5 training iterations, e.g. every 1,000 steps
if step % 1000 == 0:
    monitor.request(["encoder", "decoder"], n=5)

# keep a result as a file
monitor.export(result["header"]["id"], "runs/monitor/check.csv")
```

Alerts on any TensorBoard log directory, with no model and no training loop:

```bash
python -m Blocks.monitor.scalars runs/exp1/logs            # print the alerts
python -m Blocks.monitor.scalars runs/exp1/logs --serve    # and serve the charts
```

`monitor.step(step, probe)` takes a new `probe` on every call, so what is
measured (this batch, a fixed input, part of the model) is decided where you
call it. `Monitor(model, start=False)` gives all of this with no server.

Try it with `python -m Blocks.monitor.demo`. Everything else (how a request
runs, what each number means, the colour limits, the HTTP endpoints, and the
limits of the tool): [monitor/README.md](monitor/README.md).

## Checks

Each package has a smoke test that runs on CPU:

```bash
python -m Blocks.pytorch_blocks._smoke_test    # every PyTorch block, one forward
python -m Blocks.flax_blocks._smoke_test       # every Flax block (needs jax, flax)
python -m Blocks.visualized._smoke_test        # the torch tracer on a small model
python -m Blocks.monitor._smoke_test           # the monitor, 87 checks
```

## Diagrams

Architecture diagrams, one Mermaid `flowchart TD` per public block (122 across
17 categories), live in a sibling repository so the model code here stays
clean:
[RealityShifts/Srivastava-book-of-Blocks-diagrams](https://github.com/RealityShifts/Srivastava-book-of-Blocks-diagrams).
Its specs are in
[`_generate.py`](https://github.com/RealityShifts/Srivastava-book-of-Blocks-diagrams/blob/main/_generate.py);
regenerate everything with `python _generate.py`.
