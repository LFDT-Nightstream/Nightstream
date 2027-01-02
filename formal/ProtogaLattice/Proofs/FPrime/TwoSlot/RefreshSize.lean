import ProtogaLattice.Proofs.FPrime.TwoSlot.Size

/-!
# The refresh step circuit: its size

Decision record: `paper/decisions/DR-020-refresh.md`, sections 2 to 5, as the light step's
`Proofs.Circuits.Lane.Size` and `Proofs.FPrime.TwoSlot.Size`. The refresh verifier's columns and
rows are a function of its dimensions and the number `K` of children
(`laneRefreshVerifierCols`, `laneRefreshVerifierRows`).

* `recombCheckFC_sized`: the recombination check, `κ N` rows and no column.
* `refreshNcFC_sized`, `lamChecksFC_sized`, `laneRefreshCheckFC_sized`: the check, the light
  step's values with the extra term of `K` children and `K + 1` checks of `λ⃗`.
* `ringDotFC_sized`, `refreshSlackFC_sized`, `refreshFoldFC_sized`: the fold of `K + 1` instances,
  `(κ + 2)(K + 1)` products in `R_q`, one for the slack and `5t − 3` for the error terms.
* `laneRefreshTranscriptFC_sized`, `refreshStepCalls`, `callsFrom_refreshOps_shape`: the
  transcript, `150` per permutation call and `3 + (K + 1)` challenges of `C`.
* `laneRefreshVerifierFC_sized`: the verifier on a digest of 4 forms.
* `refreshGuard_sized`, `refreshGadget_fc_sized`: the refresh fold verifier's guard, one row, and
  its circuit.
* `stepRefresh_v1`: at v1 the refresh step circuit's size is `stepFC_sized`'s formula with the
  refresh verifier's size at `K` children.
* `refreshStepCalls_v1_nine`, `refreshStepCalls_v1_ten`: the refresh step's Poseidon2 calls at v1.
* `stepRefresh_v1_sized_nine`, `stepRefresh_v1_sized_ten`: the refresh step circuit at v1 with
  `K = 9` and `K = 10` children.
* `stepInSlot_refresh_v1`: its inputs take `5,688 + 1,228 K` columns.
* `stepRows_refresh_v1_nine`, `stepEnd_refresh_v1_nine` and the same at ten: its rows and the
  first column past it.
-/

namespace ProtogaLattice.Exec.Circuit

variable (gates : SamplerGates)

open FormalCircuit
open RoK.Duplex (callsFrom)
open ProtogaLattice.Relations

/-! ## The recombination check -/

section Recomb

variable {q : ℕ} [NeZero q] [Fact q.Prime] {N K κ : ℕ}

theorem condEqsFC_sized (e : Lin q) : ∀ ps : List (Lin q × Lin q),
    (condEqsFC e ps).Sized 0 ps.length
  | [] => (pureFC_sized _).congr rfl rfl
  | p :: ps => by
    rw [condEqsFC]
    exact ((condEqCircuit_sized e p.1 p.2).andThen fun _ => condEqsFC_sized e ps).congr rfl
      (by rw [List.length_cons]; omega)

omit [Fact q.Prime] in
theorem recombPairs_length (d : ℕ) (cms : Fin K → Fin κ → RLin q N) (cm : Fin κ → RLin q N) :
    (recombPairs d cms cm).length = κ * N := by
  simp [recombPairs, List.length_flatten, List.map_ofFn, Function.comp_def]

/-- The recombination check: a row per coefficient of the accumulator's commitment. -/
theorem recombCheckFC_sized (e : Lin q) (d : ℕ) (cms : Fin K → Fin κ → RLin q N)
    (cm : Fin κ → RLin q N) : (recombCheckFC e d cms cm).Sized 0 (κ * N) :=
  (condEqsFC_sized e _).congr rfl (recombPairs_length d cms cm)

end Recomb

/-! ## The check -/

/-- The refresh's extra term on `K` children over `ℓ` rounds: equation (6) on each child, Horner's
rule, `eq(α, ρ)` and two products. -/
def refreshNcSize (b ℓ K : ℕ) : ℕ :=
  K * (3 * (2 * b - 2)) + (3 * (K - 1) + (3 * (2 * ℓ - 1) + (3 + 3)))

section Check

variable {q : ℕ} [NeZero q] [Fact (Odd q)] (r : ℕ)

theorem refreshNcFC_sized {ℓ K : ℕ} (b : ℕ) (α ρ : Fin ℓ → ELin q) (θ : ELin q)
    (y : Fin K → ELin q) :
    (refreshNcFC r b α ρ θ y).Sized (refreshNcSize b ℓ K) (refreshNcSize b ℓ K) := by
  unfold refreshNcFC refreshNcSize
  refine ((listFC_sized _ fun c hc => by
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hc
    exact ncFC_sized r b _).congr (by rw [List.length_ofFn])
      (by rw [List.length_ofFn])).andThen fun _ => ?_
  refine ((hornerFC_sized r θ _).congr (by rw [listFC_length, List.length_ofFn])
    (by rw [listFC_length, List.length_ofFn])).andThen fun _ => ?_
  refine ((eqFC_sized r _).congr (by rw [List.length_ofFn])
    (by rw [List.length_ofFn])).andThen fun _ => ?_
  exact (eMulCircuit_sized r _ _).andThen fun _ => eMulCircuit_sized r _ _

theorem lamChecksFC_sized [Fact q.Prime] {ℓ J N : ℕ} [NeZero N] (bits : Fin J ↪ (Fin ℓ → Bool))
    (T : List (ELin q)) (e : Lin q) (vs : List ((Fin J → ELin q) × (Fin 2 → RLin q N))) :
    (lamChecksFC r bits T e vs).Sized (vs.length * (3 * J)) (vs.length * (3 * J + 2)) := by
  unfold lamChecksFC
  exact ((listFC_sized _ fun c hc => by
    obtain ⟨p, -, rfl⟩ := List.mem_map.mp hc
    exact lamCheckFC_sized r bits T e p.1 p.2).mapOut _).congr (by rw [List.length_map])
      (by rw [List.length_map])

variable {N κ ℓ₀ ℓ₁ ℓz s ℓ₂ t M K : ℕ} [Fact q.Prime] [NeZero N] (hq : 2 * N < q)
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))

omit [NeZero q] [Fact (Odd q)] [Fact q.Prime] [NeZero N] in
theorem refreshInstances_length (vf : Fin (s + 2) → ELin q) (vc : Fin K → Fin (s + 2) → ELin q)
    (Yf : Fin 2 → RLin q N) (Yc : Fin K → Fin 2 → RLin q N) :
    (refreshInstances vf vc Yf Yc).length = K + 1 := by
  rw [refreshInstances, List.length_cons, List.length_ofFn]

/-- The refresh's check: the light step's values, the extra term, the two rows of `e = 0` or the
final equality, and the `K + 1` checks of `λ⃗`. -/
theorem laneRefreshCheckFC_sized [Fact (NonSquare q r)] (hℓ : 1 ≤ ℓ₀ + ℓ₁) (d b : ℕ)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (e : Lin q) (x : Fin (cs.w + cs.w) → Lin q)
    (a : LaneAccC (RLin q N) (ELin q) κ ℓ₀ ℓ₁ s ℓ₂ t N) (α : Fin (ℓ₀ + ℓ₁) → ELin q)
    (βlo : Fin ℓ₀ → ELin q) (θ γ : ELin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (lam : Fin ℓ₂ → ELin q)
    (ms : Fin (ℓ₀ + ℓ₁) → List (ELin q)) (vf : Fin (s + 2) → ELin q)
    (vc : Fin K → Fin (s + 2) → ELin q) (Yf : Fin 2 → RLin q N) (Yc : Fin K → Fin 2 → RLin q N) :
    (laneRefreshCheckFC r hq idx bits d b cs e x a α βlo θ γ ρ lam ms vf vc Yf Yc).Sized
      (laneValuesSize N ℓ₀ ℓ₁ s ℓ₂ t b (∑ i, (ms i).length)
        (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁ ((cs.mats l).filter fun c => cs.isPub c.col))
        (3 * (cs.terms.map fun T => T.2.length - 1).sum) +
          (refreshNcSize b (ℓ₀ + ℓ₁) K + (0 + (K + 1) * (3 * (s + 2)))))
      (laneValuesSize N ℓ₀ ℓ₁ s ℓ₂ t b (∑ i, (ms i).length)
        (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁ ((cs.mats l).filter fun c => cs.isPub c.col))
        (3 * (cs.terms.map fun T => T.2.length - 1).sum) +
          (refreshNcSize b (ℓ₀ + ℓ₁) K + (2 + (K + 1) * (3 * (s + 2) + 2)))) := by
  unfold laneRefreshCheckFC
  refine (laneValuesFC_sized r hq idx bits hℓ b cs x a α βlo γ ρ lam ms vf _).andThen
    fun _ => ?_
  refine (refreshNcFC_sized r b α ρ θ _).andThen fun _ => ?_
  refine (condEqECircuit_sized _ _ _).andThen fun _ => ?_
  exact ((lamChecksFC_sized r bits _ e _).mapOut _).congr
    (by rw [refreshInstances_length]) (by rw [refreshInstances_length])

end Check

/-! ## The fold -/

/-- The refresh's fold of `K + 1` instances: `(κ + 2)(K + 1)` products in `R_q` for the
commitments and the claims, one for the slack when there is a child, and `5t − 3` for the error
terms. -/
def refreshFoldSize (N κ t K : ℕ) : ℕ :=
  κ * ((2 * N - 1) * (K + 1)) + (2 * ((2 * N - 1) * (K + 1)) +
    ((if 0 < K then 2 * N - 1 else 0) + (2 * N - 1) * (0 + 0 + 5 * t - 3)))

section Fold

variable {q : ℕ} [NeZero q] {N : ℕ} [Fact q.Prime] [NeZero N] (hq : 2 * N < q)
  {κ ℓ₀ ℓ₁ s ℓ₂ t K k : ℕ}

theorem ringDotFC_sized (c x : Fin k → RLin q N) :
    (ringDotFC hq c x).Sized ((2 * N - 1) * k) ((2 * N - 1) * k) :=
  (listFC_ringMul_sized hq c x).mapOut _

theorem refreshSlackFC_sized (c : Fin (K + 1) → RLin q N) (u : RLin q N) :
    (refreshSlackFC hq c u).Sized (if 0 < K then 2 * N - 1 else 0)
      (if 0 < K then 2 * N - 1 else 0) := by
  by_cases hK : 0 < K
  · simp only [refreshSlackFC, hK, ↓reduceDIte, ↓reduceIte]
    exact (ringMulCircuit_sized hq _ _).mapOut _
  · simp only [refreshSlackFC, hK, ↓reduceDIte, ↓reduceIte]
    exact pureFC_sized _

theorem refreshFoldFC_sized (ht : 1 ≤ t) (fresh : Fin κ → RLin q N)
    (cms : Fin K → Fin κ → RLin q N) (u : RLin q N) (Yf : Fin 2 → RLin q N)
    (Yc : Fin K → Fin 2 → RLin q N) (σ δ α : RLin q N) (c : Fin (K + 1) → RLin q N)
    (F : Fin t → RLin q N) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (lam : Fin ℓ₂ → ELin q) (μ0 : ELin q)
    (Kw : Fin s → Fin N → ELin q) :
    (refreshFoldFC hq fresh cms u Yf Yc σ δ α c F ρ lam μ0 Kw).Sized (refreshFoldSize N κ t K)
      (refreshFoldSize N κ t K) := by
  unfold refreshFoldFC refreshFoldSize
  refine ((listFC_sized _ fun c' hc => by
    obtain ⟨a, rfl⟩ := List.mem_ofFn.mp hc
    exact ringDotFC_sized hq _ _).congr (by rw [List.length_ofFn])
      (by rw [List.length_ofFn])).andThen fun _ => ?_
  refine ((listFC_sized _ fun c' hc => by
    obtain ⟨a, rfl⟩ := List.mem_ofFn.mp hc
    exact ringDotFC_sized hq _ _).congr (by rw [List.length_ofFn])
      (by rw [List.length_ofFn])).andThen fun _ => ?_
  refine (refreshSlackFC_sized hq c u).andThen fun _ => ?_
  exact (foldFC_sized hq ht _ _ _ _ _ _ _ _ _ _ _).mapOut _

end Fold

/-! ## The transcript -/

section Transcript

local notation "Q" => Params.v1Modulus

variable {N κ ℓ₀ ℓ₁ s ℓ₂ t kh J w K : ℕ} (params : List ℕ)

/-- The transcript: `150` columns and rows per permutation call of the refresh step's operations,
then `σ`, `δ`, `α_f` and the `K + 1` challenges `c`. -/
theorem laneRefreshTranscriptFC_sized (hN : N ≤ 64) (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t w)
    (dig : List (Lin Q)) (π : LRefreshProof Q N κ ℓ₀ ℓ₁ kh J t K) :
    (laneRefreshTranscriptFC gates params hN x dig π).Sized
      (150 * callsFrom ((0 : Fin 13), Fin.last 12)
        (refreshOps (laneStmtForms x dig) (refreshMsgForms π) (refreshChildForms π)
          (refreshValueForms π) (refreshClaimForms π) (vecForms π.F) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) +
        (3 + (K + 1)) * gates.cols)
      (150 * callsFrom ((0 : Fin 13), Fin.last 12)
        (refreshOps (laneStmtForms x dig) (refreshMsgForms π) (refreshChildForms π)
          (refreshValueForms π) (refreshClaimForms π) (vecForms π.F) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) +
        (3 + (K + 1)) * gates.rows) := by
  have hpos : ∀ root : Fin 4 → Lin Q, (RoK.Duplex.init root : LState Q).pos = (0, Fin.last 12) :=
    fun _ => rfl
  unfold laneRefreshTranscriptFC
  refine ((opsFC_sized _ _).andThen fun _ =>
    (chalNFC_sized gates hN _).andThen fun _ =>
    (chalNFC_sized gates hN _).andThen fun _ =>
    (chalNFC_sized gates hN _).andThen fun _ =>
    (forFC_sized _ _ fun _ => chalNFC_sized gates hN _).mapOut _).congr ?_ ?_
  · rw [hpos]
    ring
  · rw [hpos]
    ring

/-- The refresh step's permutation calls depend only on its payloads' lengths. -/
theorem callsFrom_refreshOps {α : Type} (p : Fin 13 × Fin 13) (stmt msgs : List (List α))
    (children values claims F : List α) (ℓ₀ ℓ ℓ₂ K : ℕ) :
    callsFrom p (refreshOps stmt msgs children values claims F ℓ₀ ℓ ℓ₂ K) =
      callsFrom p (refreshOps (stmt.map fun l => List.replicate l.length ())
        (msgs.map fun l => List.replicate l.length ()) (List.replicate children.length ())
        (List.replicate values.length ()) (List.replicate claims.length ())
        (List.replicate F.length ()) ℓ₀ ℓ ℓ₂ K) := by
  rw [← RoK.Duplex.callsFrom_erase p (refreshOps stmt msgs children values claims F ℓ₀ ℓ ℓ₂ K),
    ← RoK.Duplex.callsFrom_erase p (refreshOps (stmt.map fun l => List.replicate l.length ()) _ _
      _ _ _ ℓ₀ ℓ ℓ₂ K)]
  congr 1
  simp [refreshOps, RoK.SpongeOp.erase, List.map_flatMap, List.flatMap_map, Function.comp_def,
    List.map_const']

/-- The refresh step's permutation calls, from its dimensions and the number of children. -/
def refreshStepCalls (N κ ℓ₀ ℓ₁ kh J ℓ₂ t w K : ℕ) : ℕ :=
  callsFrom ((0 : Fin 13), Fin.last 12) (refreshOps (stackStmtShape N κ w)
    (msgsShape ℓ₀ ℓ₁ kh kh) (List.replicate (K * (κ * N)) ())
    (List.replicate (J * 2 + K * (J * 2)) ()) (List.replicate (2 * N + K * (2 * N)) ())
    (List.replicate (t * N) ()) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)

/-- The refresh step's permutation calls are `refreshStepCalls` of its dimensions. -/
theorem callsFrom_refreshOps_shape (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t w) (dig : List (Lin Q))
    (hdig : dig.length = 4) (π : LRefreshProof Q N κ ℓ₀ ℓ₁ kh J t K) :
    callsFrom ((0 : Fin 13), Fin.last 12)
      (refreshOps (laneStmtForms x dig) (refreshMsgForms π) (refreshChildForms π)
        (refreshValueForms π) (refreshClaimForms π) (vecForms π.F) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) =
      refreshStepCalls N κ ℓ₀ ℓ₁ kh J ℓ₂ t w K := by
  have h1 : ((laneStmtForms x dig).map fun l => List.replicate l.length ()) =
      stackStmtShape N κ w := by
    unfold laneStmtForms stackStmtShape
    by_cases hw : w = 0 <;> simp [hw, hdig, vecForms_length]
  have h2 : ((refreshMsgForms π).map fun l => List.replicate l.length ()) =
      msgsShape ℓ₀ ℓ₁ kh kh := by
    simp [refreshMsgForms, msgsShape, List.map_ofFn, Function.comp_def, eForms,
      List.length_flatMap]
  have h3 : (refreshChildForms π).length = K * (κ * N) := by
    simp [refreshChildForms, List.length_flatMap, vecForms_length, List.map_ofFn,
      Function.comp_def]
  have h4 : (refreshValueForms π).length = J * 2 + K * (J * 2) := by
    simp [refreshValueForms, eForms, List.length_flatMap, List.map_ofFn, Function.comp_def]
  have h5 : (refreshClaimForms π).length = 2 * N + K * (2 * N) := by
    simp [refreshClaimForms, List.length_flatMap, vecForms_length, List.map_ofFn,
      Function.comp_def]
  rw [callsFrom_refreshOps, h1, h2, h3, h4, h5, vecForms_length, refreshStepCalls]

theorem refreshMsgs_length_sum (π : LRefreshProof Q N κ ℓ₀ ℓ₁ kh J t K) :
    ∑ i, (π.msgs i).length = ℓ₀ * kh + ℓ₁ * kh := by
  simp [LRefreshProof.msgs, Fin.sum_univ_add, Fin.append_left, Fin.append_right]

end Transcript

/-! ## The verifier -/

/-- The refresh verifier's columns with `K` children, with `pub` rows for the public values and
`terms` for the CCS's terms: the transcript's, the check's and the fold's. -/
def laneRefreshVerifierCols (N κ ℓ₀ ℓ₁ s ℓ₂ t b w kh pub terms K : ℕ) : ℕ :=
  0 + ((150 * refreshStepCalls N κ ℓ₀ ℓ₁ kh (s + 2) ℓ₂ t w K + (3 + (K + 1)) * gates.cols) +
    ((laneValuesSize N ℓ₀ ℓ₁ s ℓ₂ t b (ℓ₀ * kh + ℓ₁ * kh) pub terms +
      (refreshNcSize b (ℓ₀ + ℓ₁) K + (0 + (K + 1) * (3 * (s + 2))))) + refreshFoldSize N κ t K))

/-- The refresh verifier's rows: the recombination check's, the transcript's, the check's and the
fold's. -/
def laneRefreshVerifierRows (N κ ℓ₀ ℓ₁ s ℓ₂ t b w kh pub terms K : ℕ) : ℕ :=
  κ * N + ((150 * refreshStepCalls N κ ℓ₀ ℓ₁ kh (s + 2) ℓ₂ t w K + (3 + (K + 1)) * gates.rows) +
    ((laneValuesSize N ℓ₀ ℓ₁ s ℓ₂ t b (ℓ₀ * kh + ℓ₁ * kh) pub terms +
      (refreshNcSize b (ℓ₀ + ℓ₁) K + (2 + (K + 1) * (3 * (s + 2) + 2)))) +
      refreshFoldSize N κ t K))

section Verifier

local notation "Q" => Params.v1Modulus

variable {r : ℕ} [Fact (NonSquare Q r)] {N ℓ₀ ℓ₁ ℓz M s ℓ₂ κ t : ℕ} [NeZero N]
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (params : List ℕ)
  (b : ℕ) (cs : FqCCS Q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (K : ℕ)

/-- The refresh verifier on a digest of 4 forms, its size from the dimensions and the number of
children alone: the recombination check, the transcript, the check and the fold. -/
theorem laneRefreshVerifierFC_sized (hN : N ≤ 64) (hℓ : 1 ≤ ℓ₀ + ℓ₁) (ht : 1 ≤ t) (d : ℕ)
    (e : Lin Q) (x : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (dig : List (Lin Q))
    (hdig : dig.length = 4) (π : LRefreshProof Q N κ ℓ₀ ℓ₁ (mergedKh b cs.degree) (s + 2) t K) :
    (laneRefreshVerifierFC gates r idx bits params b cs K hN d e x dig π).Sized
      (laneRefreshVerifierCols gates N κ ℓ₀ ℓ₁ s ℓ₂ t b cs.w (mergedKh b cs.degree)
        (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁ ((cs.mats l).filter fun c => cs.isPub c.col))
        (3 * (cs.terms.map fun T => T.2.length - 1).sum) K)
      (laneRefreshVerifierRows gates N κ ℓ₀ ℓ₁ s ℓ₂ t b cs.w (mergedKh b cs.degree)
        (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁ ((cs.mats l).filter fun c => cs.isPub c.col))
        (3 * (cs.terms.map fun T => T.2.length - 1).sum) K) := by
  unfold laneRefreshVerifierFC laneRefreshVerifierCols laneRefreshVerifierRows
  rw [← callsFrom_refreshOps_shape x dig hdig π, ← refreshMsgs_length_sum π]
  refine (recombCheckFC_sized e d π.cms x.acc.cm).andThen fun _ => ?_
  refine (laneRefreshTranscriptFC_sized gates params hN x dig π).andThen fun _ => ?_
  refine (laneRefreshCheckFC_sized r (v1_twoN_lt hN) idx bits hℓ d b cs e _ _ _ _ _ _ _ _ _ _ _ _
    _).andThen fun _ => ?_
  exact refreshFoldFC_sized (v1_twoN_lt hN) ht _ _ _ _ _ _ _ _ _ _ _ _ _ _

end Verifier

end ProtogaLattice.Exec.Circuit

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open FormalCircuit

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

/-! ## The refresh fold verifier -/

section Gadget

variable {r : ℕ} [Fact (NonSquare Q r)] {M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

/-- The refresh guard: the row `e · (depth − cap) = 0`. -/
theorem refreshGuard_sized (cap : ℕ) (e d : Lin Q) : (refreshGuard cap e d).Sized 0 1 :=
  condEqCircuit_sized _ _ _

/-- The refresh fold verifier's circuit on a digest of 4 forms: the refresh verifier's size on the
light circuit's CCS with the scheme's `K` children. -/
theorem refreshGadget_fc_sized (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (hX : X.sponge = Duplex.v1) (hc : X.circuits.refresh = X.circuits.light)
    (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32) (hℓ₂ : ℓ₂ < 2 ^ 32) (hK : X.K + 1 < 2 ^ 32) (ht : 1 ≤ t)
    (hcap : X.cap < Q) (h1 : 1 ≤ ℓ₀ + ℓ₁) (e : Lin Q)
    (x : LLaneStatement Q 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.w) (dig : List (Lin Q)) (hdig : dig.length = 4)
    (π : (refreshGadget X hX hc hℓ hℓ₂ hK ht hcap).Form) :
    ((refreshGadget X hX hc hℓ hℓ₂ hK ht hcap).fc e x dig π).Sized
      (laneRefreshVerifierCols .products 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.b X.w
        (mergedKh X.b (X.cs .light).degree)
        (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁
          (((X.cs .light).mats l).filter fun c => (X.cs .light).isPub c.col))
        (3 * ((X.cs .light).terms.map fun T => T.2.length - 1).sum) X.K)
      (laneRefreshVerifierRows .products 64 κ ℓ₀ ℓ₁ s ℓ₂ t X.b X.w
        (mergedKh X.b (X.cs .light).degree)
        (∑ l : Fin s, lanePubSize ℓ₀ ℓ₁
          (((X.cs .light).mats l).filter fun c => (X.cs .light).isPub c.col))
        (3 * ((X.cs .light).terms.map fun T => T.2.length - 1).sum) X.K) :=
  laneRefreshVerifierFC_sized .products X.idx X.bits X.params X.b (X.cs .light) X.K fprime_hN h1
    ht 3 e x dig hdig π

end Gadget

/-! ## At v1 -/

section V1

variable {r : ℕ} [Fact (NonSquare Q r)] {M ℓz : ℕ} (X : LaneTwoSlotIVC Q r 64 M 17 6 19 ℓz 4 3 1)
  (h8 : 4 + 4 < 2 ^ ℓz) (hX : X.sponge = Duplex.v1) (hK : X.K + 1 < 2 ^ 32) (hcap : X.cap < Q)

/-- On v1's dimensions at `2^19` and `κ = 17`, the refresh step circuit's size is `stepFC_sized`'s
formula with the refresh guard's row and the refresh verifier's size with the scheme's `K`
children on the shape `linkedCCS (2^25) 4 [] (2^ℓz)`: public state `w = 4`, degree 7, 73 for the
public cells and 21 for the terms. -/
theorem stepRefresh_v1 (hb : X.b = 2) (hzw : X.zw = 4)
    (inp : In (stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcap)) :
    (stepFC (stepShape X h8) (stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcap)
        inp).Sized
      (stepWidth 64 17 6 19 4 3 1 4 4 0
        (laneRefreshVerifierCols .products 64 17 6 19 4 3 1 2 4 (mergedKh 2 7) 73 21 X.K))
      (stepHeight 64 17 6 19 4 3 1 4 4 1
        (laneRefreshVerifierRows .products 64 17 6 19 4 3 1 2 4 (mergedKh 2 7) 73 21 X.K)) := by
  have hpub : (∑ l : Fin 4, lanePubSize 6 19 ((((stepShape X h8).cs .light).mats l).filter
      fun c => ((stepShape X h8).cs .light).isPub c.col)) = 73 :=
    lanePubSize_linked_v1 (by omega)
  have hb' : (stepShape X h8).b = 2 := hb
  have hzw' : (stepShape X h8).zw = 4 := hzw
  have hw : (stepShape X h8).w = 4 := rfl
  have hK' : (stepShape X h8).K = X.K := rfl
  have hdeg : ((stepShape X h8).cs .light).degree = 7 := rfl
  have hterms : 3 * (((stepShape X h8).cs .light).terms.map fun T => T.2.length - 1).sum = 21 :=
    rfl
  have hg : ∀ e d,
      ((stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcap).guard e d).Sized 0 1 :=
    fun e d => refreshGuard_sized _ e d
  have hf := fun e x dig π hdig =>
    refreshGadget_fc_sized (stepShape X h8) hX rfl (by norm_num) (by norm_num) hK le_rfl hcap
      (by norm_num) e x dig hdig π
  have h := stepFC_sized (stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcap) hg hf
    inp
  rw [hpub, hdeg, hterms, hb', hzw', hw, hK'] at h
  exact h

set_option maxRecDepth 100000 in
/-- The refresh step's Poseidon2 calls at v1 and `2^19` with 9 children, every round of 8 elements
of `E`: 1,091, against the light step's 178 (`laneStepCalls_v1`). -/
theorem refreshStepCalls_v1_nine :
    refreshStepCalls 64 17 6 19 (mergedKh 2 7) (4 + 2) 3 1 4 9 = 1091 := by
  decide +kernel

set_option maxRecDepth 100000 in
/-- The refresh step's Poseidon2 calls at v1 and `2^19` with 10 children: 1,193. -/
theorem refreshStepCalls_v1_ten :
    refreshStepCalls 64 17 6 19 (mergedKh 2 7) (4 + 2) 3 1 4 10 = 1193 := by
  decide +kernel

set_option maxRecDepth 100000 in
/-- The refresh step circuit at v1, `2^19` and `κ = 17` with 9 children, on the shape: 285,568
columns and 286,852 rows, `stepFC_sized`'s formula evaluated there, for every `ℓz`. The light step
circuit takes 118,864 and 118,936 (`stepLight_v1_sized`). -/
theorem stepRefresh_v1_sized_nine (hb : X.b = 2) (hzw : X.zw = 4) (hK9 : X.K = 9)
    (inp : In (stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcap)) :
    (stepFC (stepShape X h8) (stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcap)
        inp).Sized 285568 286852 := by
  refine (stepRefresh_v1 X h8 hX hK hcap hb hzw inp).congr ?_ ?_
  · rw [hK9, stepWidth, laneRefreshVerifierCols, refreshStepCalls_v1_nine]
    decide +kernel
  · rw [hK9, stepHeight, laneRefreshVerifierRows, refreshStepCalls_v1_nine]
    decide +kernel

set_option maxRecDepth 100000 in
/-- The refresh step circuit at v1, `2^19` and `κ = 17` with 10 children, on the shape: 304,146
columns and 305,444 rows, for every `ℓz`. -/
theorem stepRefresh_v1_sized_ten (hb : X.b = 2) (hzw : X.zw = 4) (hK10 : X.K = 10)
    (inp : In (stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcap)) :
    (stepFC (stepShape X h8) (stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcap)
        inp).Sized 304146 305444 := by
  refine (stepRefresh_v1 X h8 hX hK hcap hb hzw inp).congr ?_ ?_
  · rw [hK10, stepWidth, laneRefreshVerifierCols, refreshStepCalls_v1_ten]
    decide +kernel
  · rw [hK10, stepHeight, laneRefreshVerifierRows, refreshStepCalls_v1_ten]
    decide +kernel

/-- The refresh step circuit's inputs at v1 take `5,688 + 1,228 K` columns: the public states,
both keys, `i`, `z_0`, `z_i` and `z_{i+1}`, 29; the bit and both depths, 3; both accumulators,
1,978 each; the fresh commitment and public state, 1,096; and the proof, `604 + 1,228 K`, a
commitment of 1,088, 6 values and 2 claims a child. -/
theorem stepInSlot_refresh_v1 (hb : X.b = 2) (hzw : X.zw = 4) :
    (stepInSlot (stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcap)).width =
      5688 + 1228 * X.K := by
  have hb' : (stepShape X h8).b = 2 := hb
  have hK' : (stepShape X h8).K = X.K := rfl
  have hdeg : ((stepShape X h8).cs .light).degree = 7 := rfl
  simp only [stepInSlot, stepRefresh, refreshGadget, laneAccSlot, refreshProofSlot, Slot.pair,
    Slot.vec, Slot.map, linSlot, rSlot, eSlot, hzw, hb', hdeg, hK']
  have h8' : mergedKh 2 7 = 8 := by decide
  rw [h8']
  ring

/-- The refresh step circuit at v1 with 9 children has 286,852 rows. -/
theorem stepRows_refresh_v1_nine (hb : X.b = 2) (hzw : X.zw = 4) (hK9 : X.K = 9) :
    (stepRows (stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcap)).length =
      286852 :=
  (stepRefresh_v1_sized_nine X h8 hX hK hcap hb hzw hK9 _).rows _

/-- The refresh step circuit at v1 with 10 children has 305,444 rows. -/
theorem stepRows_refresh_v1_ten (hb : X.b = 2) (hzw : X.zw = 4) (hK10 : X.K = 10) :
    (stepRows (stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcap)).length =
      305444 :=
  (stepRefresh_v1_sized_ten X h8 hX hK hcap hb hzw hK10 _).rows _

/-- The refresh step circuit's columns at v1 with 9 children end at 302,308: its 16,740 inputs,
then its own 285,568. -/
theorem stepEnd_refresh_v1_nine (hb : X.b = 2) (hzw : X.zw = 4) (hK9 : X.K = 9) :
    stepEnd (stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcap) = 302308 := by
  rw [stepEnd, stepOn, (stepRefresh_v1_sized_nine X h8 hX hK hcap hb hzw hK9 _).next,
    stepInSlot_refresh_v1 X h8 hX hK hcap hb hzw, hK9]

/-- The refresh step circuit's columns at v1 with 10 children end at 322,114: its 17,968 inputs,
then its own 304,146. -/
theorem stepEnd_refresh_v1_ten (hb : X.b = 2) (hzw : X.zw = 4) (hK10 : X.K = 10) :
    stepEnd (stepRefresh X h8 hX (by norm_num) (by norm_num) hK le_rfl hcap) = 322114 := by
  rw [stepEnd, stepOn, (stepRefresh_v1_sized_ten X h8 hX hK hcap hb hzw hK10 _).next,
    stepInSlot_refresh_v1 X h8 hX hK hcap hb hzw, hK10]

end V1

end ProtogaLattice.Exec.Circuit.TwoSlotStep
