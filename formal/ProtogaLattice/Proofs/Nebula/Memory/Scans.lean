import ProtogaLattice.Proofs.Nebula.Memory.Binding
import ProtogaLattice.Proofs.Nebula.Memory.Consistency

/-!
# Sequential consistency of the scans

Decision record: `paper/decisions/DR-029-starstream-prover.md`, unit S3. Ported from Nightstream at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Spec/Nebula/Soundness.lean` (Apache-2.0; see
`NOTICE`). Only the names and the imports differ.

The scan lemmas of SuperNeo's deterministic memory soundness, which DR-037's whole-run soundness
(`WholeRun.soundness`) applies to the run's one IS and FS scan: operations with consecutive write
stamps, each fresh and valid, that balance the scans replay from the IS memory to the FS memory
(`scans_replay`), and a memory's root is the root of its chunks' chain (`memoryRoot_scanMemory`). -/

namespace ProtogaLattice.Protocols.Memory

variable {E Digest σ : Type} [CommRing E]

/-! ### One segment -/

theorem port_valid {p : Geometry} {s : OpSlot} {a : PortAccess} (rows : s.Rows p)
    (fits : s.Fits p) (port : s.port = some a) : a.Valid p := by
  unfold OpSlot.port at port
  split_ifs at port
  cases port
  obtain ⟨addr, vr, vw, -⟩ := fits
  unfold PortAccess.Valid
  refine ⟨?_, vr, vw, rows.readKeeps, rows.noRomWrite⟩
  cases ram : s.isRam
  · simpa [ram] using rows.romRange ram
  · simpa [ram] using rows.ramRange ram

theorem snapshot_scanMemory {p : Geometry} (valid : p.Valid) {scans : List (List ScanSlot)}
    (length : scans.length = p.n) (shaped : ScansShaped p scans) :
    snapshot p (scanMemory p scans) = chunkTuples p 0 scans := by
  rw [← chunkTuples_scansOf valid, scansOf_scanMemory valid length shaped fun _ _ => rfl]

/-- Sequential consistency between IS and FS chunks of the plan's shape: operations with
consecutive write stamps from `ts`, each fresh and valid, that balance the chunks replay from a
machine at `ts` that holds the IS chunks, and end at the FS chunks. -/
theorem scans_replay {p : Geometry} (valid : p.Valid) {initial final : List (List ScanSlot)}
    (initialLength : initial.length = p.n) (initialShaped : ScansShaped p initial)
    (finalLength : final.length = p.n) (finalShaped : ScansShaped p final) {ts : ℕ}
    {ops : List MemOp} (stamps : ∀ k (hk : k < ops.length), (ops.get ⟨k, hk⟩).wt = ts + k + 1)
    (fresh : ∀ o ∈ ops, o.rt < o.wt) (opsValid : ∀ o ∈ ops, o.access.Valid p)
    (balanced : chunkTuples p 0 initial + ((ops.map (MemOp.write p) : List Tuple) : Multiset Tuple) =
      ((ops.map (MemOp.read p) : List Tuple) : Multiset Tuple) + chunkTuples p 0 final)
    {m : Machine} (start : Set.EqOn m.memory (scanMemory p initial) (Set.Iio p.cells))
    (hts : m.ts = ts) :
    ∃ m', accessAll p m (ops.map MemOp.access) = some m' ∧
      Set.EqOn m'.memory (scanMemory p final) (Set.Iio p.cells) ∧ m'.ts = ts + ops.length := by
  have snapshots : snapshot p (scanMemory p initial) +
      ((ops.map (MemOp.write p) : List Tuple) : Multiset Tuple) =
      ((ops.map (MemOp.read p) : List Tuple) : Multiset Tuple) + snapshot p (scanMemory p final) := by
    rw [snapshot_scanMemory valid initialLength initialShaped,
      snapshot_scanMemory valid finalLength finalShaped]
    exact balanced
  obtain ⟨mem, replay, agree⟩ := run_sequential p (start := ⟨scanMemory p initial, ts⟩)
    (final := scanMemory p final) stamps fresh opsValid snapshots
  obtain ⟨sameTs, sameMem⟩ := accessAll_congr (p := p) (m₁ := m)
    (m₂ := ⟨scanMemory p initial, ts⟩) hts start (ops.map MemOp.access)
  have tsEq : (accessAll p m (ops.map MemOp.access)).map Machine.ts = some (ts + ops.length) := by
    rw [sameTs, replay]
    rfl
  obtain ⟨m', replay', ts'⟩ := Option.map_eq_some_iff.1 tsEq
  exact ⟨m', replay', (sameMem m' _ replay' replay).trans agree, ts'⟩

/-! ### The run -/

omit [CommRing E] in
/-- The memory root of a memory that holds chunks of the plan's shape is the root of their
chain. -/
theorem memoryRoot_scanMemory (H : HashInput Digest → Digest) {p : Geometry} (valid : p.Valid)
    (pd : Digest) {scans : List (List ScanSlot)} (length : scans.length = p.n)
    (shaped : ScansShaped p scans) {mem : Mem}
    (agree : Set.EqOn mem (scanMemory p scans) (Set.Iio p.cells)) :
    memoryRoot H p pd mem = chainRoot H .mem pd (scans.map fun c => pack (scanLane p c)) := by
  rw [memoryRoot_congr H valid pd agree, memoryRoot, memoryLanes_eq,
    scansOf_scanMemory valid length shaped fun _ _ => rfl]

end ProtogaLattice.Protocols.Memory
