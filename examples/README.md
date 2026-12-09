# Minimal example

The public example is the CLI runner, not a proprietary web application.

1. Put a model you are allowed to use at `models/model.rknn`.
2. Build QEMU and fetch a vendor kernel as described in the main README.
3. Build the initrd and run the model:

```bash
MODEL="$PWD/models/model.rknn" \
INPUT="$PWD/models/input.bin" \
bash npu/scripts/build-rknn-initrd.sh

bash npu/scripts/run-vendor-test.sh
```

The resulting serial log contains model initialization, task execution, and
output statistics. The runner does not include application-specific
preprocessing or postprocessing.

For a custom application, integrate your own code with the RKNNLite wrapper in
`npu/guest/rknnlite/api.py` and the QEMU guest scripts. Keep private adapters
outside this repository.
