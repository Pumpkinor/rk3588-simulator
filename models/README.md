# Models

This repository contains no models. Supply your own `.rknn` file under this
directory:

```text
models/model.rknn
models/input.bin        # optional raw input tensor
```

Use a model and input format that match the model's declared RKNN input
attributes. The minimal runner accepts a raw byte file; if no input is
provided, it uses a zero-filled input buffer.

## Rights and redistribution

Confirm that you have the right to use the model and any training data used to
produce it. Do not commit model files to this repository. Do not use real
driver licenses, identity documents, or other personal images as fixtures.

## Compatibility

The emulator is validated for the FP16 task path. A model must target RK3588
and use operators supported by the current device model. INT8 quantized
lowerings are not fully implemented. Unsupported models may fail during
`rknn_init` or produce invalid output; see `docs/testing.md`.
