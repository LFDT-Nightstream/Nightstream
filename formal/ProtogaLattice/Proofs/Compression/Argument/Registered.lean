import ProtogaLattice.Proofs.Compression.Argument.RegisteredFresh
import ProtogaLattice.Proofs.Compression.Argument.RegisteredNamed

/-! # Passing the kind-15 sum-checks on honest registered lane runs -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered

open Circuit Compression.Verifier Compression.Lib Compression.Algebra
open Compress Compress.Lane CompressSetup CompressedVerifiedFile CompressedTranscript
attribute [local instance] fact_nonSquare_v1
local notation "q" => ProtogaLattice.Params.v1Modulus

variable {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8) (B : Fin k → Block q 4)
  (spans : Fin k → List Span)
local notation "X" => v1Runs h8 seed B spans
variable (S : CompressSetup (v1Runs h8 seed B spans)) (runs : Runs (v1Runs h8 seed B spans))
  (wr wf : Fin k → Fin (2^19) → RqC q 64)
local notation "ns" => stepsOf runs
local notation "P" => S.argParams ns
local notation "L" => S.layout ns

variable {valid : Bytes → Bool} (a : Argument (stepsOf runs) valid) (four : S.lookups = 4)
  (fits : (S.layout (stepsOf runs)).witnessVars < q) (width : 6 + (S.layout (stepsOf runs)).keyBlockVars < q)
  (d : Draws k (claimCount (stepsOf runs)) (S.layout (stepsOf runs)).spanVars
    (S.layout (stepsOf runs)).witnessVars (6 + (S.layout (stepsOf runs)).keyBlockVars))
local notation "b" => batch h8 seed B spans S runs wr wf d.fresh
local notation "arg" => produce h8 seed B spans S runs wr wf a four fits width d
local notation "rpl" => path h8 seed B spans S runs wr wf a four fits width d
local notation "f" => outputs h8 seed B spans runs wf d.fresh
local notation "st" => Replay.statement h8 seed B spans S runs arg rpl

theorem witnesses (draws : Fin k → FreshDraws) (run : ∀ c, laneDecide (X c).lay (X c).idx (X c).bits (X c).dk.cs
    (X c).key (runBound X ns c) (runs c).running (wr c) = true)
    (fresh : ∀ c, FreshOK (X c) (runs c).fresh (wf c)) :
    let z := batch h8 seed B spans S runs wr wf draws
    z.statement = honestClaims runs wr wf (outputs h8 seed B spans runs wf draws) ∧
    ∀ i, z.table i = true → (Math.negaNorm q (2^6)).vecNorm (z.witness i) ≤ z.bound i := by
  dsimp only
  have rel := fun c => (laneDecide_iff _ _ _ _ _ _ _ _).mp (run c)
  have commit (i : Fin (claimCount ns)) :
      (S.A.map RqC.toRq).mulVec (claimWit wr wf (claimAt ns i)) = claimCm runs (claimAt ns i) := by
    generalize claimAt ns i = member
    rcases member with ⟨c, _ | _⟩
    · rw [← S.key c]
      exact (freshOK_spec (fresh c)).1
    · have h := (rel c).1
      rw [S.key c, S.idx c] at h
      exact h
  constructor
  · funext i
    change Fin (claimCount ns) at i
    change honestValues _ _ ((S.A.map RqC.toRq).mulVec (claimWit wr wf (claimAt ns i))) _ _ _ = _
    rw [commit]
    rfl
  · intro i
    change (claimAt ns i).2 = true →
      (Math.negaNorm q (2^6)).vecNorm (claimWit wr wf (claimAt ns i)) ≤ runBound X ns (claimAt ns i).1
    generalize claimAt ns i = member
    rcases member with ⟨c, _ | _⟩
    · intro h
      cases h
    · exact fun _ => (rel c).2.1

theorem statement_eq (cm : (b).statement = honestClaims runs wr wf f) :
    st = fun i => project ((b).statement i) := by
  funext i
  let v := (b).statement i
  have h := congrFun cm i
  have pair := decode_named v
  change ClaimValues.mk _ _ _ (fun h => if hh : h < 64 then encodeNamed v 0 ⟨h, hh⟩ else 0)
    (fun m h => if hm : m < 4 ∧ h < 64 then encodeNamed v ⟨m + 1, by omega⟩ ⟨h, hm.2⟩ else 0) =
      project v
  rw [pair.1, pair.2]
  have commitment : v.commitment = (honestClaims runs wr wf f i).commitment :=
    congrArg ClaimValues.commitment h
  conv_rhs => rw [show project v = ClaimValues.mk v.commitment v.publicInput v.point (project v).evalK (project v).evalA from rfl, commitment]
  rfl

/-- A valid lookup challenge rules out a table covering the whole field. -/
theorem table_small {params : Compression.Verifier.Params Base E} (count : params.lookups = 4)
    {τ : Fin params.lookups → Base} (regular : ∀ c, (params.shape c).lookup = true →
      ∀ j, ∀ v < 2 * (params.shape c).bound + 1, τ j ≠ tableValue (params.shape c).bound v) :
    ∀ c, (params.shape c).lookup = true → 2 * (params.shape c).bound < q := by
  intro c tab
  by_contra! bad
  let j : Fin params.lookups := ⟨0, by rw [count]; decide⟩
  let v := τ j + ↑(params.shape c).bound
  apply regular c tab j v.val (lt_of_lt_of_le v.val_lt (Nat.le_succ_of_le bad))
  rw [tableValue, ZMod.natCast_zmod_val, show v = _ from rfl, add_sub_cancel_right]

theorem outputs_eq : Replay.freshOutput h8 seed B spans S runs arg rpl = f := by
  funext c
  exact congrArg (d.fresh c).output (congrArg (fun m => lastRound m (d.fresh c).rho)
    (show (arg).fresh c = freshMessages h8 seed B spans runs wf d.fresh c from rfl))

theorem passing
    (run : ∀ c, laneDecide (X c).lay (X c).idx (X c).bits (X c).dk.cs
      (X c).key (runBound X ns c) (runs c).running (wr c) = true)
    (fresh : ∀ c, FreshOK (X c) (runs c).fresh (wf c))
    (packed : MainLane.Packed L 25 (fun i => runBound X ns (claimAt ns i).1)
      (fun i => (claimAt ns i).2))
    (positive : 0 < (L).witnessVars)
    (rows : 17 ≤ 2 ^ S.rowVars) (keyFits : 19 ≤ (L).keyBlockVars)
    (regular : ∀ c, ((P).shape c).lookup = true → ∀ j, ∀ v < 2 * ((P).shape c).bound + 1,
      tau P four d j ≠ tableValue ((P).shape c).bound v)
    (rowPointOK : ∀ i < S.rowVars, 1 + d.omega ^ 2 ^ i ≠ 0) :
    Passing h8 seed B spans S runs arg rpl four := by
  obtain ⟨cm, norm⟩ := witnesses h8 seed B spans S runs wr wf d.fresh run fresh
  have pass := S.complete runs wr wf (b).W f (fun _ => by change 1 ≤ 2; decide) run fresh
    ((b).wellFormed packed).blocks_fit ((b).witness_cell packed)
    (fun c => ⟨List.length_ofFn, fresh_final h8 seed B spans runs wf d.fresh c (fresh c)⟩)
  have stmt := statement_eq h8 seed B spans S runs wr wf a four fits width d cm
  refine ⟨fun c => fresh_checked h8 seed B spans runs wf d.fresh c (fresh c), ?_, ?_⟩
  · have namedOk : Checks runs f st := by
      exact stmt.symm ▸ (checks_project (show Checks runs f (b).statement from cm.symm ▸ pass.2.2))
    rw [outputs_eq h8 seed B spans S runs wr wf a four fits width d]
    exact namedOk
  · let fields := {a with
      fresh := freshMessages h8 seed B spans runs wf d.fresh
      named := named h8 seed B spans S runs wr wf d.fresh}
    obtain ⟨main, key, checked⟩ := (b).aggregate (tau P four d) (challenges P four d) fields four
      fits d.rho width d.zeta packed norm (table_small (params := P) four regular) regular
      rows rowPointOK keyFits (S.zeros ns) d.column
    have check : CheckedAggregate arg (rpl).aggregate (S.vf ns) four (b).statement main key :=
      ⟨rfl, rfl, checked.witnessRounds, checked.keyRounds, checked.terminal⟩
    have lastMain : (rpl).mainValue = main := checked_last positive check.witnessRounds
    have lastKey : (rpl).keyFinal = key :=
      checked_last (show 0 < 6 + (L).keyBlockVars by omega) check.keyRounds
    change CheckedAggregate arg (rpl).aggregate (S.vf ns) four st (rpl).mainValue (rpl).keyFinal
    rw [lastMain, lastKey, stmt]
    exact checked_project rfl rfl (matrixSpec_laneVerifier _ _ _ _ _ _ _ _ _ _) check

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered
