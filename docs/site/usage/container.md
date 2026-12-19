# Migrating a serving container

Use an upstream vLLM image pinned to your tested version. The [migration guide](vllm.md) uses vLLM 0.35.0. An image built for CUSTOM can retain its plugin even after a service command changes.

1. Rebuild from a clean base. Remove the install layer for `turboquant-vllm`, any copied plugin wheel, and registration hooks in startup scripts. Check bind mounts and inherited Python paths.
2. In the replacement image, run the [metadata probe](vllm.md#check-an-existing-installation) with the server interpreter. Expect no `tq4_backend`. Confirm the native preset appears in the CLI.
3. Update the container arguments and any systemd or Quadlet overrides. Replace `--attention-backend CUSTOM` with the chosen native `--kv-cache-dtype` and remove legacy `TQ4_*` overrides.
4. Test startup and a representative request in isolation before switching traffic. Check the selected backend and measure memory with your workload. Keep the old image and matching configuration together for rollback.

The [historical Containerfile](https://github.com/Alberto-Codes/turboquant-vllm/blob/v1.5.0/infra/Containerfile.vllm) installed a legacy plugin. Its build check only verified entry-point metadata. The current reference ships no serving image. Container startup and GPU inference are outside the CPU validation in this guide.
