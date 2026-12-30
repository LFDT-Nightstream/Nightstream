#!/usr/bin/env bash
set -euo pipefail

src=$(cd "$(dirname "$0")" && pwd)
nightstream=$(cd "$src/../.." && pwd)
upstream=$(cd "${1:?Pass the Starstream repository and a new output directory}" && pwd)
rev=21c5004e847970f729d5f6a7e5ed2aeddb4bf2c9
mkdir "${2:?Pass a new output directory}"
out=$(cd "$2" && pwd)
starstream="$out/Starstream"
prover="$starstream/starstream-interleaving-prover"
mkdir "$starstream" "$out/case16" "$out/case8" "$out/proofs"
git -C "$upstream" archive "$rev" | tar -xf - -C "$starstream"
mkdir "$starstream/.deps"
ln -s "$nightstream" "$starstream/.deps/nightstream"
runtime="$starstream/starstream-proving-runtime"
mkdir -p "$runtime/tests/native"
python3 "$src/wasm.py" "$runtime/src/prover/prove.rs" > "$runtime/tests/native/wasm.rs"
cp "$src/capture_create.rs" "$runtime/tests/"
printf 'Nightstream %s\nStarstream %s\n' "$(git -C "$nightstream" rev-parse HEAD)" "$rev" | tee "$out/revisions"
cmp "$nightstream/formal/lean-toolchain" "$prover/lean/lean-toolchain"

cd "$starstream"
export CARGO_INCREMENTAL=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_DEV_DEBUG=0
for n in 16 8; do
    CAPTURE_BATCH=$n CAPTURE_OUTPUT="$out/case$n" cargo test --locked \
        -p starstream-proving-runtime --test capture_create
done
cargo run --locked -p starstream-interleaving-prover --example export_lean -- "$prover/lean"
python3 "$src/template.py" "$out/case16"
python3 "$src/extract.py" "$out/case16/template.txt" > "$out/proofs/Native.lean"
python3 -B "$src/initial_data.py" "$out/case16" "$prover/lean" "$out/case8" > "$out/proofs/Fixture.lean"
python3 "$src/event_params.py" > "$out/proofs/EventParams.lean"

cd "$nightstream/formal"
lake build --wfail ProtogaLattice.Proofs.Nebula.Memory.Batch \
    ProtogaLattice.Implementation.Circuits.Gadgets.Poseidon2 \
    scripts.Create.StarstreamSource scripts.Create.JointAssignment scripts.Create.RegisteredReplay
for phase in lean refinement; do
    cd "$prover/$phase"
    mkdir -p .lake
    ln -s "$nightstream/formal/.lake/packages" .lake/packages
done
(cd "$prover/lean" && lake build --wfail)
cd "$prover/refinement"
lake build
deps=$(lake env printenv LEAN_PATH)
lean=$(elan which lean)
python3 -B "$src/../joint/compare.py" "$out/probe"
"$src/wasm_check.sh" "$out"
cd "$out/proofs"
cp "$src/"*.lean .
export LEAN_PATH="$PWD:$deps" CAPTURE_OUTPUT="$out/case16" PROBE_OUTPUT="$out/probe/generated" GUEST_DIR="$out/guest"
for mod in Native Fixture Normalizer Certificate Batch Mapped Registered Preload \
    EventParams EventCompression Compression Commitment \
    BindingModel Headers Payload Inversions BindingPlan Binding HonestBinding PortEncoding \
    BindingEquations RegisteredBinding Bridge Boundaries CertifiedTrace \
    WasmProjection WasmExecution WasmEvents WasmTemplate WasmGates WasmReplay \
    WasmOpening WasmEndpoints WasmAgreement WasmControls \
    NativeCheck BindingControls CommitmentControls BoundaryControls TypedCheck Replay; do
    "$lean" -DautoImplicit=false -DwarningAsError=true -o "$mod.olean" "$mod.lean" | tee "$mod.log"
done
python3 "$src/controls.py" "$out" "$lean"
