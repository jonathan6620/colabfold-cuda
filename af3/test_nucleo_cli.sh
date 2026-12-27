#!/usr/bin/env bash
# Fail before loading inputs or allocating device memory.
set -euo pipefail
bin=${1:?usage: bash test_nucleo_cli.sh /path/to/cf-af3}
test -x "$bin"
export CUDA_VISIBLE_DEVICES=-1
count=0
rejected() {
  local expected="$1" message result
  shift
  result=0
  message=$("$bin" - "$@" 2>&1) || result=$?
  if [[ $result != 1 || "$message" != *"$expected"* ]]; then
    printf 'Unexpected result for %s (exit %s)\n%s\n' "$*" "$result" "$message" >&2
    exit 1
  fi
  count=$((count + 1))
}
mode=(--family=nucleo1 --nucleo-bf16)
replay=(--nucleo-rng-blocks=1024)
rejected "Duplicate BF16 flag" "${mode[@]}" --nucleo-bf16 "${replay[@]}"
rejected "requires --nucleo-rng-blocks=1024" "${mode[@]}"
rejected "requires --nucleo-rng-blocks=1024" "${mode[@]}" --nucleo-rng-blocks=120
rejected "requires --nucleo-rng-blocks=1024" "${mode[@]}" "${replay[@]}" --f32
rejected "requires --nucleo-rng-blocks=1024" "${mode[@]}" "${replay[@]}" --recycle-tolerance=0.1
rejected "requires --nucleo-rng-blocks=1024" "${mode[@]}" "${replay[@]}" --serve=unused
rejected "single-GPU Nucleo" --family=af3 --nucleo-bf16 "${replay[@]}"
rejected "single-GPU Nucleo" "${mode[@]}" "${replay[@]}" --embeddings-only
rejected "unknown flag" "${mode[@]}" --nucleo-test-f32-heads
rejected "unknown flag" "${mode[@]}" --nucleo-direct-distance
rejected "unknown flag" "${mode[@]}" --nucleo-probe=snapshot
rejected "requires --nucleo-bf16" --family=nucleo1 --nucleo-diffusion=window "${replay[@]}"
rejected "Unknown Nucleo diffusion mode" "${mode[@]}" "${replay[@]}" --nucleo-diffusion=unknown
rejected "Unknown Nucleo diffusion mode" "${mode[@]}" "${replay[@]}" --nucleo-diffusion=
rejected "Duplicate Nucleo diffusion mode" "${mode[@]}" "${replay[@]}" --nucleo-diffusion=window --nucleo-diffusion=window
rejected "requires --nucleo-bf16" --family=nucleo1 "${replay[@]}"
rejected "requires --nucleo-rng-blocks=1024" "${mode[@]}" "${replay[@]}" --update=multistep
for flag in --approx --approx=2 --sigma-max=100 --motif=unused --chai-second-order; do
  rejected "requires --nucleo-rng-blocks=1024" "${mode[@]}" "${replay[@]}" "$flag"
done
echo "$count precision option checks passed"
