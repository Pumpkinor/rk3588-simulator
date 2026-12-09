# Testing

## Minimal model test

```bash
MODEL="$PWD/models/model.rknn" INPUT="$PWD/models/input.bin" \
bash npu/scripts/build-rknn-initrd.sh
bash npu/scripts/run-vendor-test.sh
```

Success criteria:

- `rknn_init` returns 0;
- `run ret=0`;
- `outputs_get ret=0`;
- output values are finite and match the model supplier's reference for the
  same input and preprocessing.

The runner prints dimensions and summary statistics; it does not embed
application-specific decoding.

## Per-task debugging

Set `QEMU_NPU_PROFILE=1` when running QEMU to log host-time per task. Set
`QEMU_NPU_DBG_TASK=lo:hi` to enable device-model debug output for a task range.
These switches are intentionally off by default because their logs dominate
runtime under TCG.

## QEMU unit tests

The NPU test sources are under `npu/qemu/tests/`. They are development aids,
not a substitute for running a real `.rknn` model. Build them with the QEMU
tree's test harness or use the runner above as the integration test.

## Regression policy

A model/operator change should include:

1. a raw input tensor;
2. an independently generated reference output;
3. the final output comparison (shape, finite values, correlation, and
   application-level text or class decisions where applicable);
4. a repeated run to check determinism.

Do not commit proprietary model files or real document images as test
fixtures. Use synthetic models and generated fixtures.
