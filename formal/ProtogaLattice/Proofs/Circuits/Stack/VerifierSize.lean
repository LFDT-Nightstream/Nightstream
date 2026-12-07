import ProtogaLattice.Proofs.Circuits.Stack.Size
import ProtogaLattice.Implementation.Circuits.Stack.Transcript
import ProtogaLattice.Implementation.Folding.Stack.Computation.StepSpec

/-!
# The sizes of the step's challenges and of its sponge's calls

Decision record: `paper/decisions/DR-027-stacked-claims.md`, unit A8b, with DR-018's Phase 4b.
`Proofs.Circuits.Lane.Size` sums them into the verifier's size on the lane cube.

* `chalNFC_sized`: a challenge of `C` in `N ≤ 64` coefficients.
* `callsFrom_stackOps`, `stackStmtShape`, `stackStepCalls`: the permutation calls of the step's
  operations from a statement of a given shape; `stackMsgs_length_sum`: the round messages'
  elements.
-/

namespace ProtogaLattice.Exec.Circuit

variable (gates : SamplerGates)

local notation "Q" => Params.v1Modulus

open RoK.Duplex (callsFrom)
open FormalCircuit

/-! ## The transcript -/

section Transcript

variable {N κ ℓ₀ ℓ₁ s ℓ₂ t kl kh J w : ℕ} (params : List ℕ)

theorem chalNFC_sized {N : ℕ} (hN : N ≤ 64) (ys : List (Lin Q)) :
    (chalNFC gates hN ys).Sized gates.cols gates.rows := by
  cases gates
  · exact (drawFC_sized _).mapOut _
  · exact (CompactSampler.drawFC_sized _).mapOut _

/-- The stacked step's permutation calls depend only on its payloads' lengths. -/
theorem callsFrom_stackOps {α : Type} (p : Fin 13 × Fin 13) (stmt msgs : List (List α))
    (values claims F : List α) (ℓ₀ ℓ ℓ₂ : ℕ) :
    callsFrom p (stackOps stmt msgs values claims F ℓ₀ ℓ ℓ₂) =
      callsFrom p (stackOps (stmt.map fun l => List.replicate l.length ())
        (msgs.map fun l => List.replicate l.length ()) (List.replicate values.length ())
        (List.replicate claims.length ()) (List.replicate F.length ()) ℓ₀ ℓ ℓ₂) := by
  rw [← RoK.Duplex.callsFrom_erase p (stackOps stmt msgs values claims F ℓ₀ ℓ ℓ₂),
    ← RoK.Duplex.callsFrom_erase p (stackOps (stmt.map fun l => List.replicate l.length ()) _ _ _
      _ ℓ₀ ℓ ℓ₂)]
  congr 1
  simp [stackOps, RoK.SpongeOp.erase, List.map_flatMap, List.flatMap_map, Function.comp_def,
    List.map_const']

/-- The statement's payloads, erased to their lengths: `pp`, the fold index, the digest, the
commitment of `κ` ring elements of `N` coefficients and the public state. -/
def stackStmtShape (N κ w : ℕ) : List (List Unit) :=
  [List.replicate 4 (), [()], List.replicate 4 (), List.replicate (κ * N) ()] ++
    if w = 0 then [] else [List.replicate (w + w) ()]

/-- The stacked step's permutation calls, from its dimensions. -/
def stackStepCalls (N κ ℓ₀ ℓ₁ kl kh J ℓ₂ t w : ℕ) : ℕ :=
  callsFrom ((0 : Fin 13), Fin.last 12) (stackOps (stackStmtShape N κ w) (msgsShape ℓ₀ ℓ₁ kl kh)
    (List.replicate (J * 2 + J * 2) ()) (List.replicate (2 * N + 2 * N) ())
    (List.replicate (t * N) ()) ℓ₀ (ℓ₀ + ℓ₁) ℓ₂)

end Transcript

/-! ## The verifier -/

section Verifier

variable {r : ℕ} [Fact (NonSquare Q r)] {N ℓ₀ ℓ₁ M s ℓ₂ κ t : ℕ} [NeZero N]
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (params : List ℕ)
  (b : ℕ) (cs : FqCCS Q (2 ^ ℓ₁) (2 ^ ℓ₁) s)

omit [NeZero N] in
theorem stackMsgs_length_sum {kl kh J : ℕ} (π : LStackProof Q N ℓ₀ ℓ₁ kl kh J t) :
    ∑ i, (π.msgs i).length = ℓ₀ * kl + ℓ₁ * kh := by
  simp [LStackProof.msgs, Fin.sum_univ_add, Fin.append_left, Fin.append_right]

end Verifier

end ProtogaLattice.Exec.Circuit
