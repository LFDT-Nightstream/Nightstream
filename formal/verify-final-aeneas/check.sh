#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
bundle=$(cd "${1:?usage: check.sh AENEAS_BUNDLE}" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export PATH="$bundle:$PATH"
export LEAN_PATH="$bundle/backends/lean/.lake/build/lib/lean:$work${LEAN_PATH:+:$LEAN_PATH}"
cd "$root"
extract() {
    local crate=$1 settings=$2 ir=$work/$3.llbc
    local flags=()
    while read -r flag pattern; do flags+=("$flag" "$pattern"); done < "$here/$settings.args"
    charon cargo --sysroot default --preset=aeneas "${flags[@]}" --dest-file "$ir" -- \
        -Zprofile-rustflags --config 'profile.release.package.neo-math.rustflags=["-Zmir-enable-passes=+Inline,+RemoveStorageMarkers,+SimplifyCfg-final,+SimplifyLocals-final"]' \
        --release --locked -p "$crate" --lib --target-dir "$root/target/verify-final-aeneas"
    python3 - "$ir" <<'CHECK'
import json
import sys

with open(sys.argv[1]) as source:
    if json.load(source)["has_errors"]:
        sys.exit(f"Charon reported errors in {sys.argv[1]}")
CHECK
    local backend=()
    if [[ $# == 4 ]]; then backend=(-namespace "$4"); fi
    aeneas -backend lean -abort-on-error -no-progress-bar "${backend[@]}" -dest "$work" "$ir"
}
extract nightstream public-trace verify_final
extract nightstream-fprime compiler-template compile_template compiler_template
extract nightstream compiler-delivery delivery_source compiler_delivery

validate=formal/nightstream-fprime/scripts/validate.sh
bash "$validate" build NightstreamFPrime.Spec.Compression.Production \
    NightstreamFPrime.Spec.Compression.Verifier.OpeningRequests NightstreamFPrime.Spec.Compression.Verifier.LookupWeights \
    NightstreamFPrime.Export.BoundedDepth.CompressionSponge \
    NightstreamFPrime.Export.BoundedDepth.FinalHistory NightstreamFPrime.Export.BoundedDepth.SlotRuns \
    NightstreamFPrime.Export.BoundedDepth.ReferenceRows \
    NightstreamFPrime.Spec.Compression.Verifier.Honest
compile() {
    local module_name=$1 module_root=$2
    shift 2
    bash "$validate" lean-executable lake env lean -DautoImplicit=false -DrelaxedAutoImplicit=false \
        -DwarningAsError=true "$@" -R "$module_root" -o "$work/$module_name.olean" "$module_root/$module_name.lean"
}
compile VerifyFinal "$work"
compile CompileTemplate "$work"
compile DeliverySource "$work" --setup="$here/compiler-delivery.setup.json"
for module_name in SourceResult PublicForward NativeLayout ReferencePackageSelection SlotDecoding FieldWordArithmetic PieceDecoding PieceArithmetic PieceLanes LaneInputs PackagePieceInputs AtomRender AtomFrames AtomStack AtomReader EmittedPackageBytes TerminalProfile AkitaOpeningRequests TerminalGuards TerminalPrefixModel TerminalPrefix \
    TerminalPublicWeight SumcheckPolynomial PermutationReplay SortPort CompilerStorage HeapOrder PortRows CanonicalPort CompilerPush CompilerRow CompilerOrdinaryRows CompilerRingWeights CompilerRingForms CompilerSubstitution DecodedPort TemplateSubstitution CompilerRingEquation CompilerRingRows CompilerRingModel CompilerTraversal CompilerLoadedRows CompilerDelivery EmittedCompilerRows PriorDigest FreshDigest CanonicalLane CompressionDraws \
    AkitaOpeningAdapter TranscriptEvents ClaimRows TerminalFactors TerminalCountEquality TerminalUseClaims \
    MatrixGroups TerminalPadding MatrixKernelCall MatrixDispatch TerminalInverse TerminalTables TerminalWeight \
    TerminalLaneModel TerminalLaneForm LaneCanonical LaneConjugate TerminalKey TerminalClosed StatementEvents \
    SpongeAbsorb InitialReplay FreshReplay FreshEvents FreshWords FreshClaimBinding CompressionEvents MatrixWidth \
    LayoutWidth TypedReplay PublicTrace IdealOpeningValues SumcheckGame PerClaimTarget OuterClaimedSum \
    ClaimedSumModel ClaimedSumReplay FinalClaimDimensions TerminalStatements StartingShape TerminalLayout \
    TerminalLookup TerminalCountModel TerminalCountFraction TerminalCounts TerminalBounds TerminalReplay \
    TerminalClosedIdeal TerminalAcceptance TerminalMatrix MatrixRowIdentity MatrixGroupBounds MatrixGroupIdeal \
    SelectedStorage GroupBlocks PhysicalEntries CompilerPortRead PhysicalAccumulator PhysicalDotProduct PhysicalWeightedRow \
    MatrixPackageRows MatrixPowers SlotCells SlotEvaluation SlotWindow SlotTables SlotIdeal SlotDispatch \
    RowWeightBits RowWeightTable RowWeights PackageRowWeights MatrixChunks PackageChunks MatrixDelivery \
    PackageWorkers PackageTotal PackageMain PublicReplay EqualityBits BlockTableModel BlockSplit BlockExtend \
    BlockEquality PackageInputs PublicTerminals FalseHistoryReplay AdmissionClaims AdmissionChecks AdmissionSource \
    AdmissionKey AdmissionWidths FreshStateFields FreshSlotEncoding \
    FreshSlotReads FreshStateSlots FreshStateInput FreshStateHash FreshSelected FreshBinding AdmissionGate AdmissionBounds AdmissionTerms AdmissionPublic FreshPublic \
    OutputStateModel OutputLane OutputSelection ResolvedRead ResolvedInit ResolvedBlock ResolvedStorage ResolvedOutputs ReferenceCompilerRows; do
    compile "$module_name" "$here"
done
compile SlotCollector "$here/tests"
