import ProtogaLattice.Proofs.IVC.Scheme.Key28Compression

/-! # Witnesses for the first fitting rank-16 row -/

namespace ProtogaLattice.Exec.IVC.Lane.Key28File

open Circuit CompressedArgument

attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey
set_option maxRecDepth 20000

variable {k e : ℕ} (st : Fin k → Statement) (commitment prefixes : Bytes)
  (h8 : 4 + 4 < 2^e) (B : Block Params.v1Modulus 4) (spans : List Span)
  (verifyOpening : VerifyOpening) (raw : List Bool)

local notation "ns" => (CompressedPrefix.Statement.steps ∘ st)
local notation "seed" => ScheduledFile.pinnedSeed
local notation "X" => v2Key28LaneIVC h8 seed B spans
local notation "setupFor" => stockSetup st commitment prefixes h8 B spans

theorem verifyStockRegisteredBits_eq {row : ℕ × ℕ}
    (selected : Key28Schedule.pick (List.ofFn ns) = some row) :
    verifyStockRegisteredBits st commitment prefixes h8 B spans verifyOpening raw =
      verifyRegisteredBits st ⟨commitment, prefixes, 471, row.1⟩ Key28Transcript.key28Bytes
        (fun _ => 16) h8 seed B spans (setupFor row raw) rfl rfl verifyOpening raw := by
  rw [verifyStockRegisteredBits, selected]
  rfl

set_option maxHeartbeats 1000000 in
theorem verifyStockRegisteredBits_witnesses {runs : Runs (Key28.lanes X k)}
    (ok : verifyStockRegisteredBits st commitment prefixes h8 B spans verifyOpening raw = some runs) :
    ∃ rf : ReplayedFile st,
      let key : Key := ⟨commitment, prefixes, 471, rf.row.1⟩
      let S := setupFor rf.row raw
      let path := rf.path st h8 seed B spans S rfl rfl
      let requests := rf.requests st key h8 seed B spans S rfl rfl
      Key28Schedule.pick (List.ofFn ns) = some rf.row ∧ rf.runs st h8 seed B spans = runs ∧ S.gate runs ∧
      checked st key Key28Transcript.key28Bytes (fun _ => 16) h8 seed B spans S rfl rfl
        verifyOpening ((AdaptiveFoldGame.readOctets raw).getD []) = some rf ∧
      ∀ W V : Table,
        (verifyOpening key rf.row rf.draws.sessionBytes requests rf.file.opening.2.val = true →
          ∀ i, (requests i).value = Compression.Lib.mle (requests i).point
            (openingTable (P := S.argParams ns) W V i)) →
        Outside h8 seed B spans S rf.file path rfl W V →
        S.Clear ⟨rf.runs st h8 seed B spans, path.freshOutput h8 seed B spans S rf.file,
          path.statement h8 seed B spans S rf.file, W⟩ := by
  obtain ⟨row, selected, accepted⟩ := Option.bind_eq_some_iff.mp ok
  let cfg := stockConfig st commitment prefixes h8 B spans row
  have gate := Key28.verifyRegisteredBits_gate cfg h8 seed B spans (setupFor row raw)
    rfl rfl verifyOpening raw runs accepted
  obtain ⟨bs, octets, parsed⟩ := Option.bind_eq_some_iff.mp accepted
  obtain ⟨rf, checkedFile, result⟩ := Option.bind_eq_some_iff.mp parsed
  have replayed := (Option.filter_eq_some_iff.mp checkedFile).1
  obtain ⟨_, wf, pick, _⟩ := (replayRead_canonical _ _ _ _ _ _ _).mp replayed
  have same := Option.some.inj (selected.symm.trans pick)
  subst row
  have ready := Key28.readyLayout_stock X ((AdaptiveFoldGame.readOctets raw).getD []) rfl rfl
    wf.1 wf.2.1 st rf.row commitment prefixes 471 Key28Transcript.key28Bytes (fun _ => 16)
    (fun _ => (X).ppElems) wf.2.2.1 (Key28.pick_stockFits pick)
  cases result
  refine ⟨rf, pick, rfl, gate, ?_, ?_⟩
  · simpa only [octets, Option.getD_some] using checkedFile
  · intro W V sound outside
    exact witnesses st _ _ _ h8 seed B spans (setupFor rf.row raw) rfl rfl rfl verifyOpening bs rf
      checkedFile ready.fits.wf
      (fun i => lt_of_le_of_lt (Nat.pow_le_pow_right (by decide) (ready.fits.cells i)) (by decide))
      ready.fits.key W V sound outside

end ProtogaLattice.Exec.IVC.Lane.Key28File
