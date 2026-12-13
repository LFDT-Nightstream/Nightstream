import Fresh24Setup
import Fresh24Replay
import NightstreamFPrime.Spec.Compression.Akita.Replay.Prefix
import NightstreamFPrime.Spec.Compression.Akita.Replay.Causal

/-! Registry serialization in Akita d50f700, `akita-params/src/layout/setup_prefix_slots.rs`
and `setup_prefix_commit_matrix.rs`. The registry is the artifact included by the Rust verifier. -/

set_option autoImplicit false
set_option maxRecDepth 16384

namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay

def verifierRegistry : ByteArray := by
  run_tac
    let some dir := (System.FilePath.mk (← Lean.getFileName)).parent | throwError "missing source directory"
    let bytes ← IO.FS.readBinFile (dir / "../../crates/protogalattice/artifacts/key30_fresh.prefixes")
    Lean.Elab.Tactic.closeMainGoalUsing `verifierRegistry fun _ _ =>
      pure (Lean.mkApp (Lean.mkConst ``ByteArray.mk) (Lean.toExpr bytes.data))

private def registryMatrix (m : MatrixProfile) : ByteArray :=
  ByteArray.mk #[1, 2, m.role.toUInt8] ++ tableDigest ++ littleEndian 8 m.degree ++
    littleEndian 8 m.rank ++ littleEndian 8 m.width ++ littleEndian 16 m.bound

def offloadSlot : ByteArray :=
  let p := Profile.ofShape prefixShape (offload.fold 0)
  "SPF4".toUTF8 ++ littleEndian 8 (2 ^ prefixVars) ++ ByteArray.mk #[4] ++
    littleEndian 8 p.vars ++ littleEndian 8 1 ++ littleEndian 8 p.live ++
    littleEndian 8 p.positions ++ littleEndian 8 p.blocks ++ littleEndian 8 p.slices ++
    littleEndian 4 p.sourceLog ++ littleEndian 8 p.sourceDigits ++ registryMatrix p.inner ++
    littleEndian 4 p.openingLog ++ littleEndian 8 p.openingDigits ++ registryMatrix p.outer

def verifierRows : Array Fq := (recordRows verifierRegistry 1).getD #[]

private theorem getByte (bytes : ByteArray) (at_ : ℕ) :
    bytes.get! at_ = bytes.data.toList[at_]?.getD 0 := by
  cases bytes with
  | mk data =>
    change data[at_]! = _
    rw [← Array.getElem!_toList, List.getElem!_eq_getElem?_getD]
    rfl

theorem offloadSlot_rows : selectedRows verifierRegistry offloadSlot = some verifierRows ∧
    verifierRows.size = 32 := by
  simp only [selectedRows, slotHeader, ByteArray.data_extract, ← Array.beq_toList,
    Array.toList_extract, verifierRows, recordRows, Wire.word, getByte]
  decide +kernel

private def appendPage (seed : ByteArray) (out : Array Fq) (j : ℕ) : Option (Array Fq) := do
  return out ++ (← Setup.page seed j Setup.pageSize)

private theorem expandAligned (seed : ByteArray) (n : ℕ) :
    Setup.expand seed (n * Setup.pageSize) =
      (List.range n).foldlM (appendPage seed) #[] := by
  unfold NightstreamFPrime.Spec.Compression.Akita.Replay.Setup.expand
  rw [show (n * Setup.pageSize + Setup.pageSize - 1) / Setup.pageSize = n by
    unfold Setup.pageSize; omega]
  apply foldlM_congr_mem
  intro j inside acc
  have lt := List.mem_range.mp inside
  rw [Nat.min_eq_left (show Setup.pageSize ≤ n * Setup.pageSize - j * Setup.pageSize by
    unfold Setup.pageSize; omega)]
  rfl

private theorem appendedPages (seed : ByteArray) (pages : List ℕ) (before after : Array Fq)
    (ran : pages.foldlM (appendPage seed) before = some after) :
    ∃ suffix : List Fq, after.toList = before.toList ++ suffix ∧
      suffix.length = pages.length * Setup.pageSize := by
  induction pages generalizing before with
  | nil =>
    simp at ran
    exact ⟨[], by simp [ran], rfl⟩
  | cons j js ih =>
    cases found : Setup.page seed j Setup.pageSize with
    | none => simp [List.foldlM_cons, appendPage, found] at ran
    | some values =>
      simp [List.foldlM_cons, appendPage, found] at ran
      obtain ⟨tail, joined, len⟩ := ih _ ran
      obtain ⟨_, size⟩ := page_toList seed j _ found
      refine ⟨values.toList ++ tail, ?_, ?_⟩
      · simpa only [Array.toList_append, List.append_assoc] using joined
      · simp [len, size, Nat.succ_mul, Nat.add_comm]

private theorem firstPages (seed : ByteArray) (n m : ℕ) {whole : Array Fq}
    (expanded : Setup.expand seed ((n + m) * Setup.pageSize) = some whole) :
    ∃ matrix : Array Fq, Setup.expand seed (n * Setup.pageSize) = some matrix ∧
      matrix.size = n * Setup.pageSize ∧ matrix.toList = whole.toList.take (n * Setup.pageSize) := by
  rw [expandAligned, List.range_add, List.foldlM_append] at expanded
  rw [expandAligned]
  cases small : (List.range n).foldlM (appendPage seed) #[] with
  | none => simp [small] at expanded
  | some matrix =>
    simp [small] at expanded
    obtain ⟨_, h, len⟩ := appendedPages seed _ _ _ small
    simp at h
    have size : matrix.size = n * Setup.pageSize := by
      have count := congrArg List.length h
      simpa [len] using count
    obtain ⟨tail, joined, _⟩ := appendedPages seed _ _ _ expanded
    refine ⟨matrix, rfl, size, ?_⟩
    rw [joined, ← size, ← Array.length_toList]
    simp

theorem foldSetupPrefix {seed : ByteArray} {whole : Array Fq}
    (expanded : Setup.expand seed (2 ^ prefixVars) = some whole) :
    ∃ matrix : Array Fq, Setup.expand seed (fold24 1).setupCount = some matrix ∧
      matrix.size = 524288 ∧ matrix.toList = whole.toList.take 524288 := by
  rw [show (fold24 1).setupCount = 128 * Setup.pageSize by decide +kernel]
  exact firstPages seed 128 128 expanded

theorem offloadInput (pub : Public) {whole : Array Fq} (expanded : seededPrefix = some whole) :
    ∃ pinned matrix, withPinnedPrefix pub verifierRegistry offloadSlot = some pinned ∧
      pinned.setupRows = verifierRows ∧
      pinned.sealed.setupFor (fold24 1).setupCount = some matrix ∧
      matrix.toList = whole.toList.take 524288 := by
  let pinned := { pub with seed := Setup.sampleSeed, slot := offloadSlot, setupRows := verifierRows }
  obtain ⟨matrix, found, _, front⟩ := foldSetupPrefix expanded
  refine ⟨pinned, matrix, ?_, rfl, ?_, front⟩
  · simp [withPinnedPrefix, offloadSlot_rows.1, pinned]
  · rwa [sealedSetup pinned rfl _ (by decide +kernel)]

#audit_axioms ProtogaLattice.Akita.Fresh24.offloadSlot_rows
#audit_axioms ProtogaLattice.Akita.Fresh24.foldSetupPrefix
#audit_axioms ProtogaLattice.Akita.Fresh24.offloadInput

end ProtogaLattice.Akita.Fresh24
