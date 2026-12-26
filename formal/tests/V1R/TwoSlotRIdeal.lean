import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotIdeal
import tests.V1.TwoSlotCertificate
import tests.V1.TwoSlotStepCount
import tests.V1R.TwoSlotRRun

/-!
# The ideal scheme of variant R at its sizes: the error in closed form

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". Roadmap of variant R, unit U10. `ideal_knowledgeSound_trace` and
`ideal_history_trace` at `rScheme`, for any updates `Ms` of the side state whose step circuits
are sound with no check of a certificate. The deployed circuits are not such an instance for a
random permutation: their refresh circuit holds a certificate that verifies on Poseidon2.

Two permutations appear. The step circuits, the state hash and the pending, accumulator and
export digests use DR-008's fixed Poseidon2 sponge. The certificates' transcript and trees call
the permutation `σ` that the bound counts, which the adversary queries forward and backward.

* `rRoots`, `card_rRoots_le`: the four capacities of the trees.
* `rStepError`, `rScheme_stepSound`: each kind's compiled step is sound within
  `(N + 5922) · 2^-120`.
* `rIdealCalls`, `rScheme_verifyCalls`, `rScheme_decideCalls`, `rScheme_idealCalls`: the ideal
  final verifier's calls.
* `rIdealError`, `rScheme_idealError_le`, `rIdealError_mono`, `rIdealError_values`: the error in
  closed form; at `2^64` queries of the adversary it is above `2^-55` at every export bound,
  below `2^-54` up to `2^49` exported certificates a kind, and above `2^-54` at `2^50`.
* `refreshCount_le`, `refreshCount_run`: a bound of `b` exported certificates a kind covers
  every run of at most `65 b` steps.
* `rIdeal_sound`, `rIdeal_history`: **knowledge soundness of the ideal scheme at variant R's
  sizes, at most a `2^-54` share of the permutations**, from the soundness of the ideal step
  circuits for their layouts.
-/

namespace ProtogaLattice.Tests.TwoSlotRIdeal

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR ProtogaLattice.Tests.TwoSlotCertificateV1
  ProtogaLattice.Tests.TwoSlotStepCount ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun
open ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-! ## The numbers -/

/-- The capacities of the trees of the compiled steps of variant R: both kinds have the same
four. -/
def rRoots (T : V1Tags) : Finset (Fin 4 → ZMod Q) :=
  {T.freshLeaf, T.freshNode, T.accLeaf, T.accNode}

theorem card_rRoots_le (T : V1Tags) : #(rRoots T) ≤ 8 :=
  (card_le_four (a := T.freshLeaf) (b := T.freshNode) (c := T.accLeaf) (d := T.accNode)).trans
    (by norm_num)

/-- The calls of the ideal final verifier of variant R with at most `bl` and `br` exported
certificates of the light and the refresh kind: for each kind, 5922 for each exported
certificate and for the tail certificate, and the decider's 64,570,081. -/
def rIdealCalls (bl br : ℕ) : ℕ :=
  ((bl + 1) * 5922 + 64570081) + ((br + 1) * 5922 + 64570081)

/-- **The error of the ideal scheme of variant R in closed form**, at `N` queries in all and at
most `bl` and `br` exported certificates of the two kinds: each kind's step error once,
`(N + (b + 2) · 5922) · 2^-120`, and for each of the four trees the capacity collisions
`(N² + 8N)/(q^4 − 1)` and the digest collisions `N (N − 1)/q^4`. -/
def rIdealError (bl br N : ℕ) : ℚ :=
  ((N + (bl + 1) * 5922 + 5922 : ℕ) : ℚ) * (1 / 2 ^ 120) +
    ((N + (br + 1) * 5922 + 5922 : ℕ) : ℚ) * (1 / 2 ^ 120) +
    4 * (((N ^ 2 + 8 * N : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) + ((N * (N - 1) : ℕ) : ℚ) / (Q ^ 4 : ℕ))

theorem rIdealError_mono {bl br N bl' br' N' : ℕ} (hl : bl ≤ bl') (hr : br ≤ br')
    (hN : N ≤ N') : rIdealError bl br N ≤ rIdealError bl' br' N' := by
  have h1 : N * (N - 1) ≤ N' * (N' - 1) := Nat.mul_le_mul hN (Nat.sub_le_sub_right hN 1)
  unfold rIdealError
  gcongr

set_option maxRecDepth 100000 in
/-- **The error at `2^64` queries of the adversary.** With the ideal final verifier's own calls
it is above `2^-55` at every export bound, below `2^-54` at `2^49` exported certificates a
kind, and above `2^-54` at `2^50` a kind. At `2^49` a kind the verifier calls the permutation
6,667,579,248,451,171,334 times, between `2^62` and `2^63`. -/
theorem rIdealError_values :
    (∀ bl br, 1 / 2 ^ 55 < rIdealError bl br (2 ^ 64 + rIdealCalls bl br)) ∧
      rIdealError (2 ^ 49) (2 ^ 49) (2 ^ 64 + rIdealCalls (2 ^ 49) (2 ^ 49)) < 1 / 2 ^ 54 ∧
      1 / 2 ^ 54 < rIdealError (2 ^ 50) (2 ^ 50) (2 ^ 64 + rIdealCalls (2 ^ 50) (2 ^ 50)) ∧
      rIdealCalls (2 ^ 49) (2 ^ 49) = 6667579248451171334 ∧
      2 ^ 62 < rIdealCalls (2 ^ 49) (2 ^ 49) ∧ rIdealCalls (2 ^ 49) (2 ^ 49) < 2 ^ 63 := by
  refine ⟨fun bl br => ?_, ?_, ?_, by norm_num [rIdealCalls], by norm_num [rIdealCalls],
    by norm_num [rIdealCalls]⟩
  · refine lt_of_lt_of_le ?_ (rIdealError_mono (Nat.zero_le bl) (Nat.zero_le br)
      (Nat.le_add_right (2 ^ 64) (rIdealCalls bl br)))
    rw [rIdealError, Params.v1Modulus_eq]
    norm_num
  · rw [rIdealError, rIdealCalls, Params.v1Modulus_eq]
    norm_num
  · rw [rIdealError, rIdealCalls, Params.v1Modulus_eq]
    norm_num

/-! ## The exported certificates of a run -/

/-- The refresh folds of a kind among the first `n` folds at the cap 64 are at most the refresh
steps among the first `n + 1` steps. -/
theorem refreshCount_le (kind : CircuitKind) (n : ℕ) :
    refreshCount 64 kind n ≤ kindCount 64 .refresh (n + 1) := by
  induction n with
  | zero => exact Nat.zero_le _
  | succ n ih =>
    rw [refreshCount_succ, kindCount_succ]
    refine Nat.add_le_add ih ?_
    show _ ≤ if (afterFolds 64 n).kind 64 = .refresh then 1 else 0
    split_ifs with h1 h2 <;> first | exact le_rfl | exact Nat.zero_le _ | exact absurd h1.1 h2

/-- **A bound of `b` exported certificates a kind covers every run of at most `65 b` steps** at
the cap 64: such a run has at most `b` refresh folds. -/
theorem refreshCount_run (kind : CircuitKind) {b n : ℕ} (hn : n ≤ 65 * b) :
    refreshCount 64 kind (n - 1) ≤ b := by
  refine (refreshCount_le kind (n - 1)).trans ?_
  rw [kindCount_refresh_v1, v1RefreshSteps]
  split_ifs <;> omega

/-! ## The ideal scheme at `rScheme` -/

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ))

local notation "𝐒" => rSteps children hK params seed circuits B T Ms lays words
local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- The step error of a compiled step of variant R at `N` queries: `(N + 5922) · 2^-120`. -/
noncomputable def rStepError : CircuitKind → ℕ → ℝ :=
  fun _ N => ((N + 5922 : ℕ) : ℝ) * (1 / 2 ^ 120)

/-- **Each kind's compiled step of variant R is sound within `(N + 5922) · 2^-120`**, on the
system of that kind's step circuit, whose degree is at most 7. -/
theorem rScheme_stepSound (kind : CircuitKind) :
    ((𝐑).steps kind).SoundWithin rStepCode (rStepCorrector RField) 12 (rStepError kind) := by
  have h := rCompiled_sound (κ := 4 + 4)
    (rSystems children hK params seed circuits B T Ms lays words kind) (rKindTags T kind)
    (rSystems_degree children hK params seed circuits B T Ms lays words kind).2
  have e : (69 * (4 + 4) + 479) / 12 + 5837 = 5922 := by norm_num
  simp only [e] at h
  exact h

theorem rScheme_verifyCalls (kind : CircuitKind) : ((𝐑).steps kind).verifyCalls 12 = 5922 :=
  (rCompiled_verifyCalls (κ := 4 + 4)
    (rSystems children hK params seed circuits B T Ms lays words kind) T).trans (by norm_num)

theorem rScheme_decideCalls (kind : CircuitKind) :
    ((𝐑).steps kind).decideCalls 12 = 64570081 :=
  (rCompiled_decideCalls (κ := 4 + 4)
    (rSystems children hK params seed circuits B T Ms lays words kind) T).1

/-- The ideal final verifier's calls at variant R's sizes are `rIdealCalls`. -/
theorem rScheme_idealCalls (bound : CircuitKind → ℕ) :
    idealCalls (𝐑).steps 12 bound = rIdealCalls (bound .light) (bound .refresh) := by
  rw [idealCalls_eq, rScheme_verifyCalls, rScheme_verifyCalls, rScheme_decideCalls,
    rScheme_decideCalls]
  rfl

/-- **`idealError` at variant R's sizes is at most its closed form**, up to `2^128` queries in
all. -/
theorem rScheme_idealError_le (bound : CircuitKind → ℕ) {N : ℕ} (hN : N ≤ 2 ^ 128) :
    idealError (𝐑).steps 12 (rRoots T) rStepError bound N ≤
      ((rIdealError (bound .light) (bound .refresh) N : ℚ) : ℝ) := by
  have hesc := (Rat.cast_le (K := ℝ)).mpr (v1TreeEscapeShare_le (card_rRoots_le T) hN)
  have hfresh : ∀ kind, ((𝐑).steps kind).fresh.digest = 4 := fun _ => rfl
  have hacc : ∀ kind, ((𝐑).steps kind).acc.digest = 4 := fun _ => rfl
  rw [idealError_eq, rScheme_verifyCalls, rScheme_verifyCalls, hfresh, hfresh, hacc, hacc,
    rIdealError]
  simp only [rStepError]
  push_cast at hesc ⊢
  linarith

open Classical in
/-- **Knowledge soundness of the ideal scheme at variant R's sizes.** Let each kind's step
circuit be sound for its layout with no check of a certificate, and the layouts read depths
below `q`. For an adversary of at most `n ≤ 2^64` forward and backward queries to the
certificates' permutation and at most `2^49` exported certificates a kind, the permutations on
which the ideal final verifier accepts the adversary's claim and the extractor returns neither
the witnesses of a valid run from `z_0` to `z_n` nor a collision of a fixed Poseidon2 sponge are
at most `rIdealError` at the adversary's and the verifier's queries, which is below a `2^-54`
share. -/
theorem rIdeal_sound (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind))
    (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      (Claim (𝐑).types (Slots (𝐒).shape.AccWitness × (𝐑).IdealFinal)))
    {n : ℕ} (hA : A.QueryBound n)
    (hn : n ≤ 2 ^ 64) (bound : CircuitKind → ℕ) (hb : ∀ kind, bound kind ≤ 2 ^ 49) :
    (#{σ : Perm (Block (ZMod Q) 12 4) | (𝐑).IdealAccepts σ bound (A.run (answer σ)) ∧
        ¬ (𝐑).IdealValid (A.run (answer σ)) ((𝐑).idealExtractionOf L rStepCode
          (rStepCorrector RField)
          ((logGame A (idealClaimCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
          (A.run (answer σ)))} : ℝ) ≤
      ((rIdealError (bound .light) (bound .refresh)
        (n + rIdealCalls (bound .light) (bound .refresh)) : ℚ) : ℝ) *
        (Fintype.card (Block (ZMod Q) 12 4)).factorial ∧
      rIdealError (bound .light) (bound .refresh)
        (n + rIdealCalls (bound .light) (bound .refresh)) < 1 / 2 ^ 54 := by
  have hcalls : rIdealCalls (bound .light) (bound .refresh) ≤ rIdealCalls (2 ^ 49) (2 ^ 49) := by
    have h1 := hb .light
    have h2 := hb .refresh
    unfold rIdealCalls
    omega
  have hN : n + rIdealCalls (bound .light) (bound .refresh) ≤ 2 ^ 128 :=
    (Nat.add_le_add hn hcalls).trans (by norm_num [rIdealCalls])
  have h := (𝐑).ideal_knowledgeSound_trace (lay := L) (roots := rRoots T) sound ranged
    (rSteps_compiles children hK params seed circuits B T Ms lays words) cap_lt
    (by norm_num [Params.v1Modulus])
    (rScheme_stepSound children hK params seed circuits B T Ms lays words)
    (fun _ => by simp [rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by show 4 ≤ 12; norm_num) (fun _ => by show 0 < 4; norm_num)
    (fun _ => by show 4 ≤ 12; norm_num) (by norm_num) (fun _ => by show 0 < 4; norm_num)
    (fun _ => by show 0 < 164; norm_num) hA bound
  rw [rScheme_idealCalls] at h
  exact ⟨h.trans (mul_le_mul_of_nonneg_right
      (rScheme_idealError_le children hK params seed circuits B T Ms lays words bound hN)
      (Nat.cast_nonneg _)),
    lt_of_le_of_lt (rIdealError_mono (hb .light) (hb .refresh) (Nat.add_le_add hn hcalls))
      rIdealError_values.2.1⟩

open Classical in
/-- **Under a bound on the collisions that the extractor returns, an accepted ideal claim has a
valid history**, at variant R's sizes. Take the hypotheses of `rIdeal_sound`, and let `ε` bound
the share of the permutations on which the ideal final verifier accepts the adversary's claim
and the extractor returns a collision of a fixed Poseidon2 sponge. Then the share on which the
verifier accepts and the extractor does not return the witnesses of a valid run from `z_0` to
`z_n` is at most `rIdealError` plus `ε`, below `2^-54 + ε`. The bound `ε` is a hypothesis on the
adversary and the fixed sponges, and is not proved here. -/
theorem rIdeal_history (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind))
    (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      (Claim (𝐑).types (Slots (𝐒).shape.AccWitness × (𝐑).IdealFinal)))
    {n : ℕ} (hA : A.QueryBound n)
    (hn : n ≤ 2 ^ 64) (bound : CircuitKind → ℕ) (hb : ∀ kind, bound kind ≤ 2 ^ 49) {ε : ℝ}
    (hcol : (#{σ : Perm (Block (ZMod Q) 12 4) | (𝐑).IdealAccepts σ bound (A.run (answer σ)) ∧
        (𝐑).IsCollision ((𝐑).idealExtractionOf L rStepCode (rStepCorrector RField)
          ((logGame A (idealClaimCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
          (A.run (answer σ)))} : ℝ) ≤ ε * (Fintype.card (Block (ZMod Q) 12 4)).factorial) :
    (#{σ : Perm (Block (ZMod Q) 12 4) | (𝐑).IdealAccepts σ bound (A.run (answer σ)) ∧
        ¬ (𝐑).IsHistory (A.run (answer σ)) ((𝐑).idealExtractionOf L rStepCode
          (rStepCorrector RField)
          ((logGame A (idealClaimCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
          (A.run (answer σ)))} : ℝ) ≤
      (((rIdealError (bound .light) (bound .refresh)
        (n + rIdealCalls (bound .light) (bound .refresh)) : ℚ) : ℝ) + ε) *
        (Fintype.card (Block (ZMod Q) 12 4)).factorial := by
  have hcalls : rIdealCalls (bound .light) (bound .refresh) ≤ rIdealCalls (2 ^ 49) (2 ^ 49) := by
    have h1 := hb .light
    have h2 := hb .refresh
    unfold rIdealCalls
    omega
  have hN : n + rIdealCalls (bound .light) (bound .refresh) ≤ 2 ^ 128 :=
    (Nat.add_le_add hn hcalls).trans (by norm_num [rIdealCalls])
  have h := (𝐑).ideal_history_trace (lay := L) (roots := rRoots T) sound ranged
    (rSteps_compiles children hK params seed circuits B T Ms lays words) cap_lt
    (by norm_num [Params.v1Modulus])
    (rScheme_stepSound children hK params seed circuits B T Ms lays words)
    (fun _ => by simp [rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by show 4 ≤ 12; norm_num) (fun _ => by show 0 < 4; norm_num)
    (fun _ => by show 4 ≤ 12; norm_num) (by norm_num) (fun _ => by show 0 < 4; norm_num)
    (fun _ => by show 0 < 164; norm_num) hA bound hcol
  rw [rScheme_idealCalls] at h
  have he := rScheme_idealError_le children hK params seed circuits B T Ms lays words bound hN
  exact h.trans (mul_le_mul_of_nonneg_right (by linarith) (Nat.cast_nonneg _))

end Scheme

end ProtogaLattice.Tests.TwoSlotRIdeal

#audit_axioms ProtogaLattice.Tests.TwoSlotRIdeal.card_rRoots_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdeal.rIdealError_mono
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdeal.rIdealError_values
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdeal.refreshCount_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdeal.refreshCount_run
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdeal.rScheme_stepSound
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdeal.rScheme_verifyCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdeal.rScheme_decideCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdeal.rScheme_idealCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdeal.rScheme_idealError_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdeal.rIdeal_sound
#audit_axioms ProtogaLattice.Tests.TwoSlotRIdeal.rIdeal_history
