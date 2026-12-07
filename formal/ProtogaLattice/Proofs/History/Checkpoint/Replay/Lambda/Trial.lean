import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Block
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Pair
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Uniform
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Full.Trial

/-! # Finite-bit lambda retries with the alternative report's comparison -/

namespace ProtogaLattice.Exec.IVC.CheckpointLambdaTrial
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointFullOutput
  CheckpointBlockChosen CheckpointEightProgram CheckpointLambdaPair CheckpointLambdaUniform CheckpointLambdaPoly
  CheckpointFullRetry CheckpointValueMix Finset Fintype
open CheckpointNestedBlock (win)
open scoped BigOperators
local notation "Q" => Params.v1Modulus
abbrev Coin := CheckpointFullTrial.Coin
abbrev Log := CheckpointFullTrial.Log
abbrev padding := CheckpointFullTrial.padding
abbrev width := CheckpointFullTrial.width
abbrev coins := CheckpointFullTrial.coins
abbrev bias := CheckpointFullTrial.bias

variable (a : Application) (seed : List UInt8)

noncomputable def address (out : Eight a seed) (p : World) : Block :=
  CheckpointLambdaBlock.rawInput a seed out.1.1.1.1 p

private theorem address_eq : address a seed = fun out p =>
    CheckpointLambdaBlock.rawInput a seed out.1.1.1.1 p := rfl

noncomputable abbrev readAt := CheckpointFullTrial.readAt (address a seed)

theorem accepted (x : Block) (child : World → Option (Eight a seed)) (p : World) (out : Eight a seed) :
    readAt a seed x child p = some out ↔ child p = some out ∧ CheckpointLambdaBlock.rawInput a seed out.1.1.1.1 p = x :=
  by rw [readAt,CheckpointFullTrial.accepted,address_eq]

open scoped Classical in
noncomputable def bad (q : World) (out : Eight a seed) (old : Block) :=
  let cmp := comparison a seed q out
  decide (cmp.advertised ≠ cmp.recovered ∧ mix a seed (triples old) cmp.advertised = mix a seed (triples old) cmp.recovered)

theorem neg_bad (q : World) (out : Eight a seed) (old : Block) :
    bad a seed q out old = false ↔
      let cmp := comparison a seed q out
      cmp.advertised = cmp.recovered ∨ MvPolynomial.eval (triples old) (cmp.polynomial a seed) ≠ 0 := by
  classical
  let cmp := comparison a seed q out
  change decide (cmp.advertised ≠ cmp.recovered ∧ _) = false ↔ _
  change _ ↔ cmp.advertised = cmp.recovered ∨ MvPolynomial.eval (triples old) (polynomial a seed cmp.advertised cmp.recovered) ≠ 0
  rw [decide_eq_false_iff_not,eval_eq,sub_ne_zero]
  by_cases same : cmp.advertised = cmp.recovered
  · exact ⟨fun _ => Or.inl same,fun _ h => h.1 same⟩
  · exact ⟨fun no => Or.inr (fun eq => no ⟨same,eq⟩),fun alt h => alt.elim same (fun ne => ne h.2)⟩

variable {x : Block} {h : Log} (fresh : x ∉ h.map Prod.fst) (child : World → Option (Eight a seed))
include fresh in
theorem unused (p : Completion h) : Nonempty (Unused h) := CheckpointFullTrial.unused fresh p

noncomputable abbrev attempts := CheckpointFullTrial.attempts (address a seed) fresh child
noncomputable abbrev run := CheckpointFullTrial.run (address a seed) (bad a seed) fresh child
noncomputable abbrev calls := CheckpointFullTrial.calls (address a seed) fresh child

theorem run_result (p : Completion h) (n slack : ℕ) (bits) (orig alt : Eight a seed) (q : World)
    (hit : run a seed fresh child p n slack bits = some (orig,q,alt)) :
    child p.val = some orig ∧ child q = some alt ∧ CheckpointLambdaBlock.rawInput a seed orig.1.1.1.1 p.val = x ∧
    CheckpointLambdaBlock.rawInput a seed alt.1.1.1.1 q = x ∧ RoK.Agrees q h ∧
      (let cmp := comparison a seed q alt
       cmp.advertised = cmp.recovered ∨ MvPolynomial.eval (triples (p.val x)) (cmp.polynomial a seed) ≠ 0) := by
  obtain ⟨origOk,altOk,origAddr,altAddr,agree,good⟩ :=
    CheckpointFullTrial.run_result (address a seed) (bad a seed) fresh child p n slack bits orig alt q hit
  rw [address_eq] at origAddr altAddr
  exact ⟨origOk,altOk,origAddr,altAddr,agree,(neg_bad a seed q alt _).mp good⟩

theorem bad_mass (q : Completion h) (out : Eight a seed) (N : ℕ) (size : h.length ≤ N) (room : N < Q^16) :
    (𝔼 old : Unused h, flag (bad a seed q.val out old.val)) ≤ rootLoss N := by
  classical
  let cmp := comparison a seed q.val out
  by_cases same : cmp.advertised = cmp.recovered
  · change (𝔼 old : Unused h, flag (decide (cmp.advertised ≠ cmp.recovered ∧ _))) ≤ _
    simp only [same,ne_self_iff_false,false_and,decide_false,flag,Bool.false_eq_true,ite_false,expect_const_zero]
    unfold rootLoss
    positivity
  · simpa only [bad,flag,←show cmp = comparison a seed q.val out from rfl,ne_eq,same,not_false_eq_true,true_and,decide_eq_true_eq] using
      unused_root a seed cmp.advertised cmp.recovered same h N size room


theorem outcome (p : Completion h) (n slack : ℕ) (bits) :
    win (readAt a seed x child p.val) - win (run a seed fresh child p n slack bits) =
      flag (failure blockCodec fresh (unused fresh p) (readAt a seed x child)
        (fun alt old => bad a seed alt.1.val alt.2 old) p n (padding h slack) (coins h (unused fresh p) n slack bits)) := by
  exact CheckpointFullTrial.outcome (address a seed) (bad a seed) fresh child p n slack bits

theorem fixed_rate (p₀ : Completion h) (N n slack : ℕ) (size : h.length ≤ N) (room : N < Q^16) :
    (𝔼 p : Completion h, win (readAt a seed x child p.val)) -
      (𝔼 p : Completion h, 𝔼 bits, win (run a seed fresh child p n slack bits)) ≤
        1/((n:ℝ)+1) + n*(1/2^slack) + rootLoss N := by
  exact CheckpointFullTrial.fixed_rate (address a seed) (bad a seed) fresh child p₀ n slack (rootLoss N)
    (by unfold rootLoss; positivity) (fun q out _ => bad_mass a seed q out N size room)

theorem fixed_work (p₀ : Completion h) (n slack : ℕ) :
    (𝔼 p : Completion h, 𝔼 bits, ((calls a seed fresh child p n slack bits) : ℝ)) ≤
      1+CheckpointSampledWork.workBias n slack := by
  exact CheckpointFullTrial.fixed_work (address a seed) fresh child p₀ n slack

end ProtogaLattice.Exec.IVC.CheckpointLambdaTrial
