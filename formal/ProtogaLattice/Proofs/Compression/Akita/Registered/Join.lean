import ProtogaLattice.Implementation.Compression.Akita.Setup.Key30Bytes
import ProtogaLattice.Implementation.Compression.Akita.Registered.Cubic
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Files.Evidence
import ProtogaLattice.Proofs.Compression.Transfer.SeededCheckpoint

/-!
# Join of six-row Akita registered verification, terminal break witnesses, and checkpoint transfer

The registered verifier uses the pinned v1 seed and verification-key bytes from `compress/key.rs::VerificationKey::new`.
The transfer bounds the real false-history event given a checkpoint coupling and bounds for
its miss, digest, capacity and Module-SIS events.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRegisteredJoin

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Verifier ProtogaLattice.Exec.Compress
  ProtogaLattice.Exec.Compress.Lane ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  CompressedArgument CompressedTranscript CompressedVerifiedFile
  SeededCheckpointTransfer
open scoped BigOperators

attribute [local instance] fact_nonSquare_v1

/-- Bitstring wrapper around the pinned-seed Lean compressed verifier with all six registered
`key30` Akita opening schedules (`AkitaRegisteredCubic.verify`). -/
noncomputable def verifyRegisteredBits {e k : ℕ} (st : Fin k → CompressedPrefix.Statement)
    (h8 : 4 + 4 < 2 ^ e) (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
    (spans : Fin k → List Exec.Span) (S : CompressSetup (v1Runs h8 seed B spans))
    (four : S.lookups = 4)
    (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
    (key : CompressedTranscript.Key)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ)
    (raw : List Bool) : Option (Runs (v1Runs h8 seed B spans)) :=
  if key.bytes = key30Bytes then
    (readOctets raw).bind fun bs =>
      (CompressedVerifiedFile.checked st h8 seed B spans S four span key
        (AkitaRegisteredCubic.verify invalid plan offset budget) bs).map
          (File.runs st h8 seed B spans)
  else none

theorem registered_key_bytes {e k : ℕ} (st : Fin k → CompressedPrefix.Statement)
    (h8 : 4 + 4 < 2 ^ e) (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
    (spans : Fin k → List Exec.Span) (S : CompressSetup (v1Runs h8 seed B spans))
    (four : S.lookups = 4)
    (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
    (key : CompressedTranscript.Key)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ)
    (raw : List Bool) (runs : Runs (v1Runs h8 seed B spans))
    (accepted : verifyRegisteredBits st h8 seed B spans S four span key invalid plan offset budget raw = some runs) :
    key.bytes = key30Bytes := by
  by_contra different
  simp [verifyRegisteredBits, different] at accepted

/-- Any accepting `AkitaRegisteredCubic.verify` opening (for any setup seed and key) replays
all seven Akita levels on one of the six registered `key30` rows in `CompressedSchedule.rows`,
ending with empty remaining bytes, `invalid = false`, `offset = 0`, and `terminalPlan 16`. -/
theorem registered_opening_replay (key : CompressedTranscript.Key) (row : ℕ × ℕ)
    (session : Bytes) (requests : Fin 3 → OpeningRequest) (proof : Bytes)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ)
    (ok : AkitaRegisteredCubic.verify invalid plan offset budget key row session requests proof = true) :
    ∃ signed sw r d matrix out result,
      AkitaRecursiveSecondSwitch.read row signed = some sw ∧
      AkitaRecursiveSecondRange.readThrough row sw = some (r, d) ∧
      AkitaRecursiveMatrixSetup.derive 4096 = some matrix ∧
      AkitaRecursiveSecondCubic.FileReplay
        (AkitaRegisteredCubic.afterSecond invalid plan offset budget)
        (fun k => AkitaRegisteredCubic.afterSecond invalid plan offset budget k (30, 30))
        key row session requests proof signed sw r d matrix out ∧
      AkitaRegisteredCubic.terminal row sw out.2.1 invalid plan offset budget = some result ∧
      row ∈ CompressedSchedule.rows ∧ result.remaining = [] ∧ invalid = false ∧ offset = 0 ∧
      plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity - 1) := by
  classical
  let regular := AkitaRegisteredCubic.afterSecond invalid plan offset budget
  let trace := fun k => AkitaRegisteredCubic.afterSecond invalid plan offset budget k (30, 30)
  have ok' : AkitaRecursiveExtension.verify
      (AkitaRecursiveSecondSwitch.ordinary (AkitaRecursiveSecondRange.ordinary (AkitaRecursiveSecondCubic.ordinary regular)))
      (AkitaRecursiveSecondSwitch.extension (AkitaRecursiveSecondRange.extension (AkitaRecursiveSecondCubic.extension trace)))
      key row session requests proof = true := ok
  obtain ⟨signed, reached⟩ := AkitaRecursiveFile.opening _ _ key row session requests proof ok'
  obtain ⟨request, root, draw, decoded, succ, points, rootRange, rootInput, two, three, first,
    response, firstSw, one, base, mix, c, b, l, hroot, hdraw, hdecoded, hsucc, hpoints, hrootRange,
    hrootInput, htwo, hthree, hfirst, hresponse, hfirstSw, hone, hbase, hmix, hc, hb, hl,
    terminalEq, handoff⟩ := reached
  have linked {sw r d matrix out}
      (h : AkitaRecursiveFile.Handoff
        (fun k rw batch resp => by
          classical
          exact decide (AkitaRecursiveSecondCubic.checkedPacked matrix rw batch resp sw r d = some out ∧
            regular k rw sw out.2.1 = true))
        (fun k batch resp => by
          classical
          exact decide (AkitaRecursiveSecondCubic.checkedTrace matrix batch resp sw r d = some out ∧
            trace k sw out.2.1 = true)) key row firstSw.2 c signed) :
      AkitaRecursiveSecondCubic.FileReplay regular trace key row session requests proof signed sw r d matrix out :=
    ⟨request, root, draw, decoded, succ, points, rootRange, rootInput, two, three, first,
      response, firstSw, one, base, mix, c, b, l, hroot, hdraw, hdecoded, hsucc, hpoints, hrootRange,
      hrootInput, htwo, hthree, hfirst, hresponse, hfirstSw, hone, hbase, hmix, hc, hb, hl,
      terminalEq, h⟩
  rcases handoff with ⟨selected, batch, prepared, signedOk, pass⟩ | ⟨selected, batch, prepared, signedOk, pass⟩
  · obtain ⟨sw, switched, next⟩ := (AkitaRecursiveSecondSwitch.ordinary_iff ..).mp pass
    obtain ⟨r, d, parsed, next⟩ := (AkitaRecursiveSecondRange.ordinary_iff ..).mp next
    obtain ⟨matrix, out, setup, check, accept⟩ := (AkitaRecursiveSecondCubic.ordinary_iff ..).mp next
    obtain ⟨result, termOk⟩ := Option.isSome_iff_exists.mp accept
    exact ⟨signed, sw, r, d, matrix, out, result, switched, parsed, setup,
      linked (Or.inl ⟨selected, batch, prepared, signedOk, by simp [check, accept]⟩),
      termOk, AkitaRegisteredCubic.finish termOk⟩
  · obtain ⟨sw, switched, next⟩ := (AkitaRecursiveSecondSwitch.extension_iff ..).mp pass
    obtain ⟨r, d, parsed, next⟩ := (AkitaRecursiveSecondRange.extension_iff ..).mp next
    obtain ⟨matrix, out, setup, check, accept⟩ := (AkitaRecursiveSecondCubic.extension_iff ..).mp next
    obtain ⟨result, termOk⟩ := Option.isSome_iff_exists.mp accept
    have termRow : AkitaRegisteredCubic.terminal row sw out.2.1 invalid plan offset budget = some result := by
      rw [selected]; exact termOk
    exact ⟨signed, sw, r, d, matrix, out, result, selected ▸ switched, selected ▸ parsed, setup,
      linked (Or.inr ⟨selected, batch, prepared, signedOk, by simp [check, accept]⟩),
      termRow, AkitaRegisteredCubic.finish termRow⟩

/-- Every accepted bitstring of the pinned-seed six-row byte verifier `verifyRegisteredBits`
decodes to a `File st` with `f.runs = runs` and full 7-level `AkitaRegisteredCubic` replay. -/
theorem registered_runs_verified {e k : ℕ} (st : Fin k → CompressedPrefix.Statement)
    (h8 : 4 + 4 < 2 ^ e) (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
    (spans : Fin k → List Exec.Span) (S : CompressSetup (v1Runs h8 seed B spans))
    (four : S.lookups = 4)
    (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
    (key : CompressedTranscript.Key)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ)
    (raw : List Bool) (runs : Runs (v1Runs h8 seed B spans))
    (accepted : verifyRegisteredBits st h8 seed B spans S four span key invalid plan offset budget raw = some runs) :
    seed = ScheduledFile.pinnedSeed ∧ ∃ bs f signed sw r d matrix out result,
      readOctets raw = some bs ∧
      CompressedVerifiedFile.checked st h8 seed B spans S four span key
        (AkitaRegisteredCubic.verify invalid plan offset budget) bs = some f ∧
      f.runs st h8 seed B spans = runs ∧
      AkitaRecursiveSecondSwitch.read f.row signed = some sw ∧
      AkitaRecursiveSecondRange.readThrough f.row sw = some (r, d) ∧
      AkitaRecursiveMatrixSetup.derive 4096 = some matrix ∧
      AkitaRecursiveSecondCubic.FileReplay
        (AkitaRegisteredCubic.afterSecond invalid plan offset budget)
        (fun k => AkitaRegisteredCubic.afterSecond invalid plan offset budget k (30, 30))
        key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key)
        f.arg.opening.2.val signed sw r d matrix out ∧
      AkitaRegisteredCubic.terminal f.row sw out.2.1 invalid plan offset budget = some result ∧
      f.row ∈ CompressedSchedule.rows ∧ result.remaining = [] ∧ invalid = false ∧ offset = 0 ∧
      plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity - 1) := by
  have pinnedKey := registered_key_bytes st h8 seed B spans S four span key invalid plan offset budget raw runs accepted
  rw [verifyRegisteredBits, ite_eq_left pinnedKey] at accepted
  obtain ⟨bs, hbs, hmap⟩ := Option.bind_eq_some_iff.mp accepted
  obtain ⟨f, hf, hruns⟩ := Option.map_eq_some_iff.mp hmap
  obtain ⟨signed, sw, r, d, matrix, out, result, hreplay⟩ :=
    AkitaRegisteredCubic.file st h8 seed B spans S four span key invalid plan offset budget bs f hf
  have good := (Option.filter_eq_some_iff.mp hf).2
  simp only [CompressedVerifiedFile.accepted, Bool.and_eq_true, beq_iff_eq] at good
  exact ⟨good.1.1.1.1, bs, f, signed, sw, r, d, matrix, out, result, hbs, hf, hruns, hreplay⟩

/-- Terminal sibling comparison (`AkitaRegisteredRadius.verified`) maps directly into
`AkitaKey30Break`: either the two extracted blocks agree (`f.block k = g.block k`), or
we obtain a concrete `AkitaKey30Break` that is either a Keccak digest collision (`IsDigest`)
or a concrete terminal L2 Module-SIS kernel vector (`terminalMsis`, energy `≤ 61,877,599,001,600`)
dominated by `AkitaKey30Instances.terminalPareto ∈ AkitaKey30Instances.paretoInstances`. -/
theorem terminal_comparison_to_akita_break (f g : AkitaTerminalComparison.Siblings)
    (budget : ℕ) (k : Fin 5)
    (first : f.Checked budget k) (second : g.Checked budget k)
    (sameT : f.left.pre.tPrefix = g.left.pre.tPrefix)
    (tagT : f.left.pre.tDigest = g.left.pre.tDigest) :
    f.block k = g.block k ∨
      ∃ b : AkitaKey30Break,
        b.IsDigest ∨
        (b.IsMsis ∧
          b.msisInstance = some ⟨64, 8, 256, true, 61877599001600⟩ ∧
          (⟨64, 8, 256, true, 61877599001600⟩ : AkitaKey30Instances.Instance).Below
            AkitaKey30Instances.terminalPareto ∧
          AkitaKey30Instances.terminalPareto ∈ AkitaKey30Instances.paretoInstances) := by
  obtain ⟨A, hA, h⟩ := AkitaRegisteredRadius.verified f g budget k first second sameT tagT
  rcases h with hf | hg | hfg | heq | ⟨hnz, hker, hen, _⟩
  · rcases hf with ht | he
    · exact Or.inr ⟨.digestCollision _ _ ht, Or.inl trivial⟩
    · exact Or.inr ⟨.digestCollision _ _ he, Or.inl trivial⟩
  · rcases hg with ht | he
    · exact Or.inr ⟨.digestCollision _ _ ht, Or.inl trivial⟩
    · exact Or.inr ⟨.digestCollision _ _ he, Or.inl trivial⟩
  · exact Or.inr ⟨.digestCollision _ _ hfg, Or.inl trivial⟩
  · exact Or.inl heq
  · exact Or.inr ⟨.terminalMsis ⟨budget, A, f.cleared g k, hA, hnz, hker, hen⟩,
      Or.inr ⟨trivial, rfl,
        AkitaKey30Instances.key30_instances.2.2.2.2.2.2.1,
        AkitaKey30Instances.key30_instances.2.2.2.2.2.2.2⟩⟩

/-- Any sound finding of `AkitaTerminalFileEvidence.diagnose` yields either a valid terminal
matrix/evaluation opening `z` or a concrete `AkitaKey30Break` (`IsCapacity ∨ IsDigest`). -/
theorem terminal_finding_to_akita_break (pre : AkitaTerminalCheck.Predecessor)
    (A : AkitaTerminalCheck.Matrix) (r s : AkitaTerminalCheck.Response)
    (u v : AkitaTerminalFileEvidence.Data) (k : Fin 5)
    (finding : AkitaTerminalFileEvidence.Finding)
    (sound : AkitaTerminalFileEvidence.Sound pre A r s u v k finding) :
    (∃ z : AkitaTerminalCheck.Z,
      (∀ i, AkitaTerminalCheck.matVec A z i =
        AkitaTerminalFork.fullT pre A r (AkitaTerminalCheck.ringZ u.zs) i k) ∧
      AkitaTerminalCheck.eTarget u.record.prepared z =
        AkitaTerminalCheck.fullE u.record.prepared r (AkitaTerminalCheck.ringZ u.zs) k) ∨
    (∃ b : AkitaKey30Break, b.IsCapacity ∨ b.IsDigest) := by
  cases finding with
  | capacity l h =>
      obtain ⟨_, _, hl, hr, hne, hcap⟩ := sound
      exact Or.inr ⟨.capacityCollision l h hl hr hne hcap, Or.inl trivial⟩
  | digest l h =>
      exact Or.inr ⟨.digestCollision l h sound.1, Or.inr trivial⟩
  | opening z =>
      exact Or.inl ⟨z, sound⟩

/-- Any verified terminal recovery (`AkitaTerminalFileEvidence.Verified`, the postcondition
bounded by `AkitaTerminalFileEvidence.recovery_loss`) produces for every coordinate `k : Fin 5`
either a valid terminal matrix/evaluation opening `z` or a concrete `AkitaKey30Break`
(`IsCapacity ∨ IsDigest`). -/
theorem terminal_recovery_verified_to_openings_or_break
    (b : AkitaTerminalFileFork.Boundary) (a : AkitaTerminalCheckpointSearch.OracleRun Bytes)
    (p : AkitaTerminalPoolGrinding.World) (out : Option AkitaTerminalFileEvidence.Recovery)
    (ver : AkitaTerminalFileEvidence.Verified b a p out) :
    ∃ res A u, out = some res ∧ AkitaTerminalCheck.loadMatrix b.budget = some A ∧
      AkitaTerminalFileEvidence.parse b res.files.original = some u ∧
      ∀ k : Fin 5,
        (∃ z : AkitaTerminalCheck.Z,
          (∀ i, AkitaTerminalCheck.matVec A z i =
            AkitaTerminalFork.fullT b.entry.predecessor A res.files.original.receipt
              (AkitaTerminalCheck.ringZ u.zs) i k) ∧
          AkitaTerminalCheck.eTarget u.record.prepared z =
            AkitaTerminalCheck.fullE u.record.prepared res.files.original.receipt
              (AkitaTerminalCheck.ringZ u.zs) k) ∨
        (∃ brk : AkitaKey30Break, brk.IsCapacity ∨ brk.IsDigest) := by
  obtain ⟨res, A, u, hout, _, hA, hu, hcoord⟩ := ver
  refine ⟨res, A, u, hout, hA, hu, fun k => ?_⟩
  obtain ⟨_, _, v, finding, _, _, _, _, _, hsound⟩ := hcoord k
  exact terminal_finding_to_akita_break b.entry.predecessor A res.files.original.receipt _ u v k finding hsound

/-- Fixed-seed `CompressedOpeningTransfer` specialized to the pinned-seed six-row byte
verifier `verifyRegisteredBits`. -/
theorem registered_fixed_transfer {e k : ℕ} (st : Fin k → CompressedPrefix.Statement)
    (h8 : 4 + 4 < 2 ^ e)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : CompressSetup (v1Runs h8 ScheduledFile.pinnedSeed B spans))
    (four : S.lookups = 4)
    (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
    (key : CompressedTranscript.Key)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ)
    (c : Fin k) (attackCost : MachineProfile) (queries : ℕ)
    {Cert : Type} (εMiss εDigest εCap εMsis : ℝ)
    (couple : ∀ (bits : ℕ → ℕ) (A : Run bits), attackCost.Admits bits A →
      ∃ cp : CheckpointOpening S.game queries Cert AkitaKey30Break,
        chance (fun r => verifiedFalseHistory h8 ScheduledFile.pinnedSeed B spans
          (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans S four span key invalid plan offset budget)
          c (A (seedBits ScheduledFile.pinnedSeed) r)) =
          @chance _ cp.finite (fun ω => FalseHistory c (cp.actual ω)) ∧
        @chance _ cp.finite cp.Miss ≤ εMiss ∧
        @chance _ cp.finite (DigestBreak cp) ≤ εDigest ∧
        @chance _ cp.finite (CapacityBreak cp) ≤ εCap ∧
        @chance _ cp.finite (MsisBreak cp) ≤ εMsis) :
    CompressedOpeningTransfer h8 ScheduledFile.pinnedSeedByte B spans S
      (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans S four span key invalid plan offset budget)
      c attackCost queries (εMiss + εDigest + εCap + εMsis) :=
  fixed_transfer_of_checkpoint h8 ScheduledFile.pinnedSeedByte B spans S
    (verifyRegisteredBits st h8 ScheduledFile.pinnedSeed B spans S four span key invalid plan offset budget)
    c attackCost queries εMiss εDigest εCap εMsis couple

end ProtogaLattice.Exec.IVC.Lane.AkitaRegisteredJoin
