# PyTorch Version Compatibility

This page documents known issues with specific PyTorch versions when using NequIP framework models.

```{warning}
We recommend testing your workflow with your target PyTorch version before deploying to production, especially when using compilation features.
```

## Known Issues by PyTorch Version

### PyTorch 2.10.0 and 2.11.0

#### Issue 1: CPU + AOTInductor compilation failure

**Affected Feature:** `nequip-compile --mode aotinductor --device cpu`

**Error:**
```text
torch._inductor.exc.InductorError: CppCompileError: C++ compile error
```

Inductor's vectorized CPU codegen emits a `blendv` call on a scalar type, which no C++ compiler will accept. Larger models are more susceptible -- in our testing the `L` and `XL` [NequIP-OAM](../getting-started/foundation_potentials.md) architectures fail while `S` and `M` compile fine. Allegro models are unaffected.

**Status:** Fixed in NequIP `>0.19.1` (uses scalar codegen by default (typically fastest for CPU inference), avoiding this broken path), and fixed in PyTorch 2.12 (see [pytorch#174648](https://github.com/pytorch/pytorch/pull/174648), the fix for [pytorch#173626](https://github.com/pytorch/pytorch/issues/173626)).

**Workaround:** Force scalar codegen for compilation by setting the env var: `ATEN_CPU_CAPABILITY=default`.

#### Issue 2: AOTInductor runtime load failure in Python scripts

**Affected Versions:** PyTorch >= 2.10

**Affected Feature:** Running AOTInductor-compiled models from Python, including [ASE](../../integrations/ase.md) and [torch-sim](../../integrations/torchsim.md) integrations

**Error:**
```text
AttributeError: module 'torch._inductor' has no attribute 'codecache'
```

**Status:** Fixed in NequIP `>=0.17.0`

**Workaround:** Upgrade to NequIP `>=0.17.0`. If this error appears in your Python script, initialize NequIP global state near the top of the script:
```python
from nequip.utils.global_state import set_global_state
set_global_state()
```

---

### PyTorch 2.9.1

**Issue:** AOTInductor compilation accuracy failure on A100 and H200 GPUs

**Affected Feature:** `nequip-compile --mode aotinductor --device cuda` (with or without OpenEquivariance)

**Reproducer:** ([#574](https://github.com/mir-group/nequip/issues/574))
```bash
nequip-compile \
  nequip.net:mir-group/NequIP-OAM-L:0.1 \
  mir-group__NequIP-OAM-L__0.1.nequip.pt2 \
  --mode aotinductor \
  --device cuda \
  --target ase \
  --modifiers enable_OpenEquivariance
```

**Status:** Known bug in PyTorch 2.9.1, compilation check fails with MaxAbsError exceeding tolerance

**Workaround:** Use PyTorch 2.9.0, 2.10.0, or 2.15.0. To stay on PyTorch 2.9.1, run `nequip-compile` with `TRITON_PTXAS_PATH` set to the `ptxas` of CUDA 13.3.

---

### PyTorch 2.6.0+

**Issue:** CPU train-time compilation issues

**Affected Feature:** `compile_mode: compile` on CPU

**Status:** Known limitation

**Workaround:** Avoid CPU train-time compilation; use GPU or eager mode

## General CPU Compilation Advisory

```{warning}
**CPU + Compilation has known problems across multiple PyTorch versions.**

Be aware that there are known issues when using PyTorch compilation features on CPU devices:
- `nequip-compile` with `--mode aotinductor`
- Train-time compilation with `compile_mode: compile`

If you plan to use compilation on CPU, carefully test your specific workflow and PyTorch version before deployment.

`nequip-compile --mode aotinductor --device cpu` now defaults to scalar C++ codegen, which avoids the worst of these and is typically significantly faster -- see the [compilation docs](../getting-started/workflow.md#compilation).
```

You may want to test different CPU compilation settings (e.g. via the `ATEN_CPU_CAPABILITY` env var), to optimise inference speed.

## Reporting Issues

If you encounter PyTorch version-specific issues not listed here, please open a [GitHub issue](https://github.com/mir-group/nequip/issues) with your PyTorch version, workflow details, and error messages.
