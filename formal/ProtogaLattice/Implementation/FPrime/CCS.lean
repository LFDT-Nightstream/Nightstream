import ProtogaLattice.Implementation.FPrime.Stack.Transition
import ProtogaLattice.Implementation.Circuits.Rows.Columns
import ProtogaLattice.Spec.IVC.Scheme.StackV1
import ProtogaLattice.Proofs.FPrime.Transition
import ProtogaLattice.Spec.IVC.Scheme.Targets

/-!
# `F'`'s CCS on the lane cube and its layout

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, unit H4, and
`paper/decisions/DR-018-recursive-verifier.md`, Phases 4c-iii and 9b, as DR-027's
`Circuit.StackFPrimeCCS`. `F'` on the lane cube (`Proofs.FPrime.Transition`) folds instances of its own
CCS, so it is built against the link rows alone, the shape, and compiled after them, with the
application's block after it (`assemble`), on `2^{ℓ₀+ℓ₁}` rows and `2^{ℓz}` columns. The verifier
reads the CCS only through its terms, its width and its public columns' cells, which in
`linkedCCS` are the link rows' alone (`Implementation.Circuits.Rows.Columns`).

* `laneFsVerify_linkedCCS`, `LaneIVC.transition_linkedCCS`: the shape and the assembled CCS give
  the same verifier and the same augmented transition.
* `laneAccSlot`, `laneInSlot`: the accumulator on the lane cube in generator form and `F'`'s inputs'
  values on columns (`laneInputForms_eval`), with DR-027's proof slot.
* `laneFprimeShape`, `laneFprimeCCS`, `laneFprimeFill`, `laneStepFill`: the shape, the assembled
  CCS, and the prover's assignment of a step (`laneFprimeFill_spec`). Each of `F'`'s rows reads only
  the columns below `F'`'s end (`laneFprimeRowsOf_dependsBelow`).
* `laneFprimeIVC`, `laneFprimeLayout`: `X` under its seed with the assembled CCS as its decider
  key's, and the layout that reads `F'`'s inputs and outputs and the application's witness off the
  CCS's columns from `9` on, which are private, and writes the prover's assignment.
* `laneFprime_sound`, `laneFprime_complete`, `laneFprime_encodes`: `F'` is sound for its layout
  when `F'`'s rows and the block's fit in `2^{ℓ₀+ℓ₁}`, and complete (`V1LaneFPrimeEncodes`) when
  besides its columns and the block's fit in `2^{ℓz}` and the lane layout encodes the prover's
  assignment of every step that takes the augmented transition.
-/

namespace ProtogaLattice.Exec.Circuit

open Poseidon2 (zAt)

variable {q : ℕ} [NeZero q]

/-! ## The verifier reads the link rows -/

section Verify

variable {r N M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

omit [NeZero N] in
theorem laneFinalVC_linkedCCS (b w : ℕ) (rows : List (Row q)) :
    laneFinalVC (r := r) b (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)) =
      laneFinalVC b (linkedCCS (q := q) (2 ^ (ℓ₀ + ℓ₁)) w [] (2 ^ ℓz)) := by
  funext x α γ ρ v1 v0
  unfold laneFinalVC
  rw [pubValC_linkedCCS]
  rfl

theorem laneHolds_linkedCCS (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (4 + 2) ↪ (Fin ℓ₂ → Bool))
    (b w : ℕ) (rows : List (Row q)) :
    laneHolds (r := r) (N := N) (κ := κ) (t := t) idx bits b
        (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)) =
      laneHolds idx bits b (linkedCCS (q := q) (2 ^ (ℓ₀ + ℓ₁)) w [] (2 ^ ℓz)) := by
  funext x a α βlo γ ρ lam ms v1 v0 Y1 Y0
  unfold laneHolds
  rw [laneFinalVC_linkedCCS]

/-- `laneFsVerify` reads `F'`'s CCS only through its terms, its width and its public columns'
cells, so the link rows alone give the same verifier. -/
theorem laneFsVerify_linkedCCS (xof : LaneHash q r N κ ℓ₀ ℓ₁ 4 ℓ₂ t) (b L : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (4 + 2) ↪ (Fin ℓ₂ → Bool)) (w : ℕ)
    (rows : List (Row q)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ 4 ℓ₂ t w) (bs : List UInt8) :
    laneFsVerify xof (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)) b L idx bits st bs =
      laneFsVerify xof (linkedCCS (q := q) (2 ^ (ℓ₀ + ℓ₁)) w [] (2 ^ ℓz)) b L idx bits st bs := by
  have h := laneHolds_linkedCCS (r := r) (N := N) (κ := κ) (ℓ₁ := ℓ₁) (ℓz := ℓz) (t := t) idx bits
    b w rows
  unfold laneFsVerify laneFsCheck
  simp only [degree_linkedCCS]
  generalize hm : laneHolds (r := r) (N := N) (κ := κ) (t := t) idx bits b
    (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)) = m at *
  subst h
  cases decodeStackProof (r := r) N ℓ₀ ℓ₁
    (mergedKh b (linkedCCS (q := q) (2 ^ (ℓ₀ + ℓ₁)) w [] (2 ^ ℓz)).degree)
    (mergedKh b (linkedCCS (q := q) (2 ^ (ℓ₀ + ℓ₁)) w [] (2 ^ ℓz)).degree) (4 + 2) t bs <;> rfl

end Verify

end ProtogaLattice.Exec.Circuit

/-! ## `F'`'s CCS in the IVC -/

namespace ProtogaLattice.Exec.IVC.LaneIVC

open ProtogaLattice.Exec.Circuit

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]

/-- `X` with a decider key of seed `seed` and CCS `cs`. -/
def withCCS (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (seed : List UInt8)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (h : cs.w + cs.w < 2 ^ ℓz) :
    LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t :=
  { X with dk := ⟨seed, cs, h⟩ }

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

/-- `F'`'s rows and the key's seed change nothing of `NIFS.V`: it reads the CCS through the
verifier alone, which reads the link rows, and it reads no seed. -/
theorem scheme_verify_linkedCCS (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (s₁ s₀ : List UInt8)
    (w : ℕ) (rows : List (Row q))
    (h₁ : (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)).w +
      (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)).w < 2 ^ ℓz)
    (h₀ : (linkedCCS (q := q) (2 ^ (ℓ₀ + ℓ₁)) w [] (2 ^ ℓz)).w +
      (linkedCCS (q := q) (2 ^ (ℓ₀ + ℓ₁)) w [] (2 ^ ℓz)).w < 2 ^ ℓz) :
    (X.withCCS s₁ (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)) h₁).scheme.verify =
      (X.withCCS s₀ (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w [] (2 ^ ℓz)) h₀).scheme.verify := by
  funext key k U u π
  exact congrArg (Option.map Prod.fst) (laneFsVerify_linkedCCS _ _ _ _ _ w rows _ _)

/-- `F'`'s rows and the key's seed change nothing of the augmented transition: it reads the CCS
through `NIFS.V` alone (`scheme_verify_linkedCCS`). -/
theorem transition_linkedCCS (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (s₁ s₀ : List UInt8)
    (w : ℕ) (rows : List (Row q))
    (h₁ : (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)).w +
      (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)).w < 2 ^ ℓz)
    (h₀ : (linkedCCS (q := q) (2 ^ (ℓ₀ + ℓ₁)) w [] (2 ^ ℓz)).w +
      (linkedCCS (q := q) (2 ^ (ℓ₀ + ℓ₁)) w [] (2 ^ ℓz)).w < 2 ^ ℓz)
    (inp : Protocols.IVC.Input
      (X.withCCS s₁ (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)) h₁).types)
    (out : Protocols.IVC.Output
      (X.withCCS s₁ (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)) h₁).types) :
    (X.withCCS s₁ (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)) h₁).scheme.Transition inp out ↔
      (X.withCCS s₀ (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w [] (2 ^ ℓz)) h₀).scheme.Transition inp out := by
  unfold Protocols.IVC.Scheme.Transition
  rw [scheme_verify_linkedCCS X s₁ s₀ w rows h₁ h₀]
  dsimp only [scheme, schemeWithEquality, valid, F, stateHash, stateElems, stateTag, xof,
    laneHash, withCCS, linkedCCS, compile]
  exact Iff.rfl

end ProtogaLattice.Exec.IVC.LaneIVC

/-! ## Values on columns -/

namespace ProtogaLattice.Exec.Circuit

open Poseidon2 (zAt)

local notation "Q" => Params.v1Modulus

/-- The step's proof: the sum-check's rounds, the values `v_1` and `v_0`, the claims `Ŷ_1` and
`Ŷ_0`, and `F`. -/
def proofSlot (r ℓ₀ ℓ₁ kl kh J t : ℕ) :
    Slot (StackProof Q r 64 ℓ₀ ℓ₁ kl kh J t) (LStackProof Q 64 ℓ₀ ℓ₁ kl kh J t) :=
  ((((eSlot r).vec kl).vec ℓ₀).pair ((((eSlot r).vec kh).vec ℓ₁).pair (((eSlot r).vec J).pair
    (((eSlot r).vec J).pair ((rSlot.vec 2).pair ((rSlot.vec 2).pair (rSlot.vec t))))))).map
    (fun a => ⟨a.1, a.2.1, a.2.2.1, a.2.2.2.1, a.2.2.2.2.1, a.2.2.2.2.2.1, a.2.2.2.2.2.2⟩)
    (fun a => (a.lo, a.hi, a.v1, a.v0, a.Y1, a.Y0, a.F)) (fun _ => rfl)
    (fun b => ⟨b.1, b.2.1, b.2.2.1, b.2.2.2.1, b.2.2.2.2.1, b.2.2.2.2.2.1, b.2.2.2.2.2.2⟩)
    (fun b env => b.eval r env) (fun _ _ => rfl) LStackProof.DependsBelow
    (fun _ _ h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2⟩)
    (fun _ _ _ h hm => h.mono hm)

/-- `F'`'s ring of `64` coefficients has at most `64`. A named proof, as `neZero_64` is a named
instance, so that `laneFprimeOn`'s body and the theorems about it name the same one. -/
theorem fprime_hN : (64 : ℕ) ≤ 64 :=
  le_rfl

/-- The accumulator on the lane cube in generator form: `cm`, `r`, `λ⃗`, `μ_0`, `K`, `Ŷ`, `β`, `e`
and `u`, in that order. -/
def laneAccSlot (r κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ) :
    Slot (LaneAccC (RqC Q 64) (Fq2 Q r) κ ℓ₀ ℓ₁ s ℓ₂ t 64)
      (LaneAccC (RLin Q 64) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t 64) :=
  ((rSlot.vec κ).pair (((eSlot r).vec (ℓ₀ + ℓ₁)).pair (((eSlot r).vec ℓ₂).pair ((eSlot r).pair
    ((((eSlot r).vec 64).vec s).pair ((rSlot.vec 2).pair ((rSlot.vec t).pair
    (rSlot.pair rSlot)))))))).map
    (fun a => ⟨a.1, a.2.1, a.2.2.1, a.2.2.2.1, a.2.2.2.2.1, a.2.2.2.2.2.1, a.2.2.2.2.2.2.1,
      a.2.2.2.2.2.2.2.1, a.2.2.2.2.2.2.2.2⟩)
    (fun a => (a.cm, a.r, a.lam, a.μ0, a.K, a.Y, a.β, a.e, a.u)) (fun _ => rfl)
    (fun b => ⟨b.1, b.2.1, b.2.2.1, b.2.2.2.1, b.2.2.2.2.1, b.2.2.2.2.2.1, b.2.2.2.2.2.2.1,
      b.2.2.2.2.2.2.2.1, b.2.2.2.2.2.2.2.2⟩)
    (fun b env => laneAccEval r b env) (fun _ _ => rfl) LaneAccDepends
    (fun _ _ h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1,
      h.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2⟩)
    (fun _ _ _ h hm => h.mono hm)

section Input

open ProtogaLattice.Exec.IVC

variable {r M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact (NonSquare Q r)] (X : LaneIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- `F'`'s inputs on its first columns: the public input and output states, then the key, `i`,
`z_0`, `z_i`, `z_{i+1}`, `U_i` in generator form, `u_i`'s commitment and public state, and the
proof. `z_{i+1}` follows `z_i`, so a block's local columns `1, …, 2zw` land on consecutive
columns. -/
def laneInSlot :=
  (linSlot.vec X.dk.cs.w).pair ((linSlot.vec X.dk.cs.w).pair ((linSlot.vec 4).pair (linSlot.pair
    ((linSlot.vec X.zw).pair ((linSlot.vec X.zw).pair ((linSlot.vec X.zw).pair
    ((laneAccSlot r κ ℓ₀ ℓ₁ s ℓ₂ t).pair ((rSlot.vec κ).pair
    ((linSlot.vec (X.dk.cs.w + X.dk.cs.w)).pair
    (proofSlot r ℓ₀ ℓ₁ (mergedKh X.b X.dk.cs.degree) (mergedKh X.b X.dk.cs.degree)
      (s + 2) t))))))))))

/-- The input forms: the slot's forms from column `0`. -/
def laneInputForms : LaneFInput X :=
  let b := (laneInSlot X).forms 0
  ⟨b.2.2.1, b.2.2.2.1, b.2.2.2.2.1, b.2.2.2.2.2.1, b.2.2.2.2.2.2.1, b.2.2.2.2.2.2.2.1,
    b.2.2.2.2.2.2.2.2.1, b.2.2.2.2.2.2.2.2.2.1, b.2.2.2.2.2.2.2.2.2.2, b.1, b.2.1⟩

/-- An input, `z_{i+1}` and the public states as the slot's values, with `i` as an element. The
input's witness has no column of `F'`'s. -/
def laneInputVals (inp : Protocols.IVC.Input X.types) (zNext : Fin X.zw → Fin Q)
    (sIn sOut : Fin X.dk.cs.w → Fin Q) :=
  (sIn, sOut, inp.key, Fin.ofNat Q inp.iteration, inp.z0, inp.zi, zNext, inp.running, inp.fresh.1,
    inp.fresh.2, inp.proof)

omit [Fact (NonSquare Q r)] in
/-- An assignment that holds an input's coordinates on the first columns, with `i < q`, reads back
as the input with its own witness, `z_{i+1}` and the public states. -/
theorem laneInputForms_eval (inp : Protocols.IVC.Input X.types) (zNext : Fin X.zw → Fin Q)
    (sIn sOut : Fin X.dk.cs.w → Fin Q) (env : Env Q)
    (h : ∀ j < (laneInSlot X).width,
      env j = (laneInSlot X).coord (laneInputVals X inp zNext sIn sOut) j)
    (hi : inp.iteration < Q) :
    (laneInputForms X).eval env inp.witness = inp ∧
      (fun j => ((laneInputForms X).zNext j).eval env) = zNext ∧
      (fun j => ((laneInputForms X).sIn j).eval env) = sIn ∧
      (fun j => ((laneInputForms X).sOut j).eval env) = sOut := by
  have hv := (laneInSlot X).eval_forms (laneInputVals X inp zNext sIn sOut) 0 env fun j hj => by
    rw [zero_add]
    exact h j hj
  refine ⟨?_, congrArg (·.2.2.2.2.2.2.1) hv, congrArg Prod.fst hv, congrArg (·.2.1) hv⟩
  have hit : ((laneInputForms X).iter.eval env).val = inp.iteration := by
    rw [show (laneInputForms X).iter.eval env = Fin.ofNat Q inp.iteration from
      congrArg (·.2.2.2.1) hv, Fin.val_ofNat, Nat.mod_eq_of_lt hi]
  obtain ⟨key, it, z0, zi, U, ⟨cm, xu⟩, ω, π⟩ := inp
  simp only [LaneFInput.eval, Protocols.IVC.Input.mk.injEq, Prod.mk.injEq]
  exact ⟨congrArg (·.2.2.1) hv, hit, congrArg (·.2.2.2.2.1) hv, congrArg (·.2.2.2.2.2.1) hv,
    congrArg (·.2.2.2.2.2.2.2.1) hv,
    ⟨congrArg (·.2.2.2.2.2.2.2.2.1) hv, congrArg (·.2.2.2.2.2.2.2.2.2.1) hv⟩, trivial,
    congrArg (·.2.2.2.2.2.2.2.2.2.2) hv⟩

omit [Fact (NonSquare Q r)] in
theorem laneInputForms_depends : (laneInputForms X).DependsBelow (laneInSlot X).width := by
  have h := (laneInSlot X).depends 0
  rw [zero_add] at h
  exact ⟨h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.1,
    h.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2.2.2, h.1, h.2.1⟩

end Input

/-! ## `F'`'s CCS and layout -/

open ProtogaLattice.Exec.IVC

/- A named instance for `64` (`Circuit.Transcript`), so that a definition's body, which abstracts a
compound instance into an auxiliary proof, and a theorem's statement name the same one. -/
attribute [local instance high] neZero_64

section Agree

variable {r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [NeZero N]
  {X : LaneIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem LaneFInput.eval_agree {inp : LaneFInput X} {m : ℕ} (h : inp.DependsBelow m)
    {E env : Env Q} (hag : ∀ i < m, E i = env i) (ω : Fin X.ww → Fin Q) :
    inp.eval E ω = inp.eval env ω := by
  obtain ⟨hkey, hit, hz0, hzi, _, hU, hcm, hxu, hπ, _, _⟩ := h
  simp only [LaneFInput.eval, fun j => hkey j _ _ hag, hit _ _ hag, fun j => hz0 j _ _ hag,
    fun j => hzi j _ _ hag, laneAccEval_agree r hU hag, fun i => rLin_eval_agree (hcm i) hag,
    fun j => hxu j _ _ hag, LStackProof.eval_agree r hπ hag]

omit [Fact (NonSquare Q r)] [NeZero N] in
theorem LaneFOutput.eval_agree {out : LaneFOutput X} {m : ℕ} (h : out.DependsBelow m)
    {E env : Env Q} (hag : ∀ i < m, E i = env i) : out.eval E = out.eval env := by
  obtain ⟨hz, hU, hx⟩ := h
  simp only [LaneFOutput.eval, fun j => hz j _ _ hag, laneAccEval_agree r hU hag,
    fun j => hx j _ _ hag]

end Agree

section Encode

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] (X : LaneIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t)
  (h8 : 4 + 4 < 2 ^ ℓz)

/-- `X` with the link rows alone as its CCS and an empty seed: the shape `F'` is built against. No
seed and no row of `F'`'s enters it, so `F'` and its CCS are the same for every seed. -/
def laneFprimeShape : LaneIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t :=
  X.withCCS [] (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) 4 [] (2 ^ ℓz)) h8

variable (k : ℕ) (hk : 2 ^ k + 1 < Q)

/-- `F'` on its input columns, built against the shape. It reads `X`'s application only through
the state width `zw`. -/
def laneFprimeOn : FormalCircuit Q (LaneFOutput (laneFprimeShape X h8)) :=
  laneFPrimeFC (laneFprimeShape X h8) fprime_hN k hk
    (laneInputForms (laneFprimeShape X h8))

/-- `F'`'s rows, from the first column past its inputs. -/
def laneFprimeRowsOf : List (Row Q) :=
  rows ((laneFprimeOn X h8 k hk).main.ops (laneInSlot (laneFprimeShape X h8)).width)

/-- `z_i`'s first column among `F'`'s inputs, after the public states, the key, `i` and `z_0`.
`z_{i+1}` follows it. -/
def laneZiColumn : ℕ :=
  4 + 4 + 4 + 1 + X.zw

/-- The first column past `F'`'s: its inputs, then its own. -/
def laneFprimeEnd : ℕ :=
  (laneFprimeOn X h8 k hk).main.next (laneInSlot (laneFprimeShape X h8)).width

/-- The assembled CCS: the link rows, then `F'`'s rows and `X`'s block placed on `F'`'s columns
(`assemble`), from the first column past the public ones. -/
def laneFprimeCCS : FqCCS Q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) 4 :=
  linkedCCS (2 ^ (ℓ₀ + ℓ₁)) 4
    (assemble (laneFprimeRowsOf X h8 k hk) (laneZiColumn X) (laneFprimeEnd X h8 k hk) X.app) (2 ^ ℓz)

/-- `X` under its seed with the assembled CCS as its decider key's: the IVC with one slot. -/
def laneFprimeIVC : LaneIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t :=
  X.withCCS X.dk.seed (laneFprimeCCS X h8 k hk) h8

omit [Fact (NonSquare Q r)] in
theorem laneInSlot_width : 4 + 4 ≤ (laneInSlot (laneFprimeShape X h8)).width := by
  show 4 + 4 ≤ 4 * 1 + (4 * 1 + _)
  omega

theorem laneInSlot_le_end :
    (laneInSlot (laneFprimeShape X h8)).width ≤ laneFprimeEnd X h8 k hk :=
  (laneFprimeOn X h8 k hk).le_next _

/-- Each of `F'`'s rows reads only the columns below `F'`'s end. -/
theorem laneFprimeRowsOf_dependsBelow :
    ∀ r ∈ laneFprimeRowsOf X h8 k hk, r.DependsBelow (laneFprimeEnd X h8 k hk) := by
  have hA := laneFPrimeFC_assumptions (laneFprimeShape X h8) fprime_hN k hk
    (laneInputForms_depends (laneFprimeShape X h8))
  rw [laneFprimeEnd, (laneFprimeOn X h8 k hk).next_eq]
  exact (laneFprimeOn X h8 k hk).rows_depend _ hA.1

/-- The application's witness off the circuit's columns: `z_{i+1}` from `F'`'s inputs, then the
block's own columns from `laneFprimeEnd`, where `assemble` puts them. -/
def laneWitnessOf (E : Env Q) : Fin X.ww → Fin Q :=
  fun j => E (blockColumn X.zw (laneZiColumn X) (laneFprimeEnd X h8 k hk) (1 + X.zw + j.val))

/-- `F'`'s prover's columns: the input's coordinates with `z_{i+1}`, `h_i` and `x`, then `F'`'s
fill. -/
def laneFprimeFill (inp : Protocols.IVC.Input (laneFprimeShape X h8).types)
    (out : Protocols.IVC.Output (laneFprimeShape X h8).types) : Env Q :=
  fill ((laneFprimeOn X h8 k hk).main.ops (laneInSlot (laneFprimeShape X h8)).width) fun j =>
    (laneInSlot (laneFprimeShape X h8)).coord (laneInputVals (laneFprimeShape X h8) inp
      out.zNext ((laneFprimeShape X h8).stateHash inp.prior) out.x) j

/-- The prover's circuit columns of a step: `F'`'s, then the block's own from the witness. -/
def laneStepFill (inp : Protocols.IVC.Input (laneFprimeShape X h8).types)
    (out : Protocols.IVC.Output (laneFprimeShape X h8).types) : Env Q := fun c =>
  if c < laneFprimeEnd X h8 k hk then laneFprimeFill X h8 k hk inp out c else
  if h : c - laneFprimeEnd X h8 k hk < X.app.k then
    inp.witness ⟨X.zw + (c - laneFprimeEnd X h8 k hk), show X.zw + _ < X.zw + X.app.k by omega⟩
  else 0

/-- `F'`'s layout: read the inputs, the application's witness and `F'`'s outputs off the circuit's
columns; write the prover's. -/
def laneFprimeLayout : (laneFprimeIVC X h8 k hk).Layout where
  read z := ((laneInputForms (laneFprimeShape X h8)).eval (circuitEnv z)
      (laneWitnessOf X h8 k hk (circuitEnv z)),
    ((laneFprimeOn X h8 k hk).main.output (laneInSlot (laneFprimeShape X h8)).width).eval
      (circuitEnv z))
  write inp out := ccsOf (laneStepFill X h8 k hk inp out)
  read_priv z z' h := by
    have hc : circuitEnv z = circuitEnv z' := funext fun c => by
      show Poseidon2.zAt z (c + (1 + 4 + 4)) = Poseidon2.zAt z' (c + (1 + 4 + 4))
      unfold Poseidon2.zAt
      split_ifs with hlt
      · exact h _ (by
          show decide (0 < c + (1 + 4 + 4) ∧ c + (1 + 4 + 4) ≤ 4 + 4) = false
          simp)
      · rfl
    simp only [hc]

omit [Fact (NonSquare Q r)] in
theorem laneSIn_eval (env : Env Q) (j : Fin 4) :
    ((laneInputForms (laneFprimeShape X h8)).sIn j).eval env = env j := by
  show (Lin.var (0 + 1 * j.val)).eval env = env j.val
  rw [Lin.eval_var, zero_add, one_mul]

omit [Fact (NonSquare Q r)] in
theorem laneSOut_eval (env : Env Q) (j : Fin 4) :
    ((laneInputForms (laneFprimeShape X h8)).sOut j).eval env = env (4 + j) := by
  show (Lin.var (0 + 4 * 1 + 1 * j.val)).eval env = env (4 + j.val)
  rw [Lin.eval_var]
  congr 1
  omega

omit [Fact (NonSquare Q r)] in
theorem laneZi_eval (env : Env Q) (j : Fin X.zw) :
    ((laneInputForms (laneFprimeShape X h8)).zi j).eval env = env (laneZiColumn X + j) := by
  show (Lin.var (0 + 4 * 1 + 4 * 1 + 4 * 1 + 1 + X.zw * 1 + 1 * j.val)).eval env = _
  rw [Lin.eval_var]
  congr 1
  unfold laneZiColumn
  omega

omit [Fact (NonSquare Q r)] in
theorem laneZNext_eval (env : Env Q) (j : Fin X.zw) :
    ((laneInputForms (laneFprimeShape X h8)).zNext j).eval env =
      env (laneZiColumn X + X.zw + j) := by
  show (Lin.var (0 + 4 * 1 + 4 * 1 + 4 * 1 + 1 + X.zw * 1 + X.zw * 1 + 1 * j.val)).eval env = _
  rw [Lin.eval_var]
  congr 1
  unfold laneZiColumn
  omega

/-- On the block's local columns `1, …, zw`, the assembly reads `F'`'s input `z_i`. -/
theorem laneBlock_zi (E : Env Q) :
    (fun j : Fin X.zw =>
        E (blockColumn X.zw (laneZiColumn X) (laneFprimeEnd X h8 k hk) (1 + j.val))) =
      fun j => ((laneInputForms (laneFprimeShape X h8)).zi j).eval E := by
  funext j
  rw [laneZi_eval, blockColumn_state (by omega)]
  congr 1
  omega

/-- The witness's step is `F'`'s input `z_{i+1}`. -/
theorem laneWitnessOf_step (z : Fin X.zw → Fin Q) (E : Env Q) :
    X.F z (laneWitnessOf X h8 k hk E) =
      fun j => ((laneInputForms (laneFprimeShape X h8)).zNext j).eval E := by
  funext j
  show E (blockColumn X.zw (laneZiColumn X) (laneFprimeEnd X h8 k hk) (1 + X.zw + j.val)) = _
  rw [laneZNext_eval, blockColumn_state (by omega)]
  congr 1
  omega

/-- The prover's assignment of an input and output of the shape's transition with `i + 1 < q`:
`1` in column `0`, the assembled CCS satisfied, the input and output read back, and `x` and `h_i`
on the public columns. -/
theorem laneFprimeFill_spec (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (ht : 1 ≤ t) (hL : X.L = 2 ^ k)
    (hR : 4 + 4 + (laneFprimeRowsOf X h8 k hk).length + X.app.rows.length ≤ 2 ^ (ℓ₀ + ℓ₁))
    (hC : 1 + 4 + 4 + laneFprimeEnd X h8 k hk + X.app.k ≤ 2 ^ ℓz)
    (inp : Protocols.IVC.Input (laneFprimeShape X h8).types)
    (out : Protocols.IVC.Output (laneFprimeShape X h8).types)
    (htr₀ : (laneFprimeShape X h8).scheme.Transition inp out) (hsucc : inp.iteration + 1 < Q) :
    (∀ c : Fin (2 ^ ℓz), c.val = 0 → ccsOf (laneStepFill X h8 k hk inp out) c = 1) ∧
      (laneFprimeCCS X h8 k hk).satC (ccsOf (laneStepFill X h8 k hk inp out)) = true ∧
      (laneFprimeLayout X h8 k hk).read (ccsOf (laneStepFill X h8 k hk inp out)) = (inp, out) ∧
      (∀ j : Fin (laneFprimeShape X h8).dk.cs.w,
        zAt (ccsOf (ℓ₁ := ℓz) (laneStepFill X h8 k hk inp out)) (4 + j.val + 1) = out.x j) ∧
      ∀ j : Fin (laneFprimeShape X h8).dk.cs.w,
        zAt (ccsOf (ℓ₁ := ℓz) (laneStepFill X h8 k hk inp out)) (j.val + 1) =
          (laneFprimeShape X h8).stateHash inp.prior j := by
  have hiG : inp.iteration < Q := by omega
  obtain ⟨hinp, hzN, hsIn, hsOut⟩ := laneInputForms_eval (laneFprimeShape X h8) inp out.zNext _ _
    _ (fun _ _ => rfl) hiG
  have hdep := laneInputForms_depends (laneFprimeShape X h8)
  have hA := laneFPrimeFC_assumptions (laneFprimeShape X h8) fprime_hN k hk hdep
  obtain ⟨hag, hrows⟩ := laneFPrimeFC_complete (laneFprimeShape X h8) fprime_hN k hk hX hℓ
    hℓ₂ ht hL hdep _ out inp.witness (by rw [hinp]; exact htr₀) hzN (by rw [hsIn, hinp]) hsOut
  have hE : ∀ c < (laneInSlot (laneFprimeShape X h8)).width, laneFprimeFill X h8 k hk inp out c =
      (laneInSlot (laneFprimeShape X h8)).coord (laneInputVals (laneFprimeShape X h8) inp
        out.zNext ((laneFprimeShape X h8).stateHash inp.prior) out.x) c :=
    fun c hc => hag c (Or.inl hc)
  have hw8 := laneInSlot_width X h8
  have hle := laneInSlot_le_end X h8 k hk
  have hFill : ∀ c < laneFprimeEnd X h8 k hk,
      laneStepFill X h8 k hk inp out c = laneFprimeFill X h8 k hk inp out c :=
    fun c hc => ite_eq_left hc
  have hcirc : ∀ c < laneFprimeEnd X h8 k hk + X.app.k,
      circuitEnv (ccsOf (ℓ₁ := ℓz) (laneStepFill X h8 k hk inp out)) c =
        laneStepFill X h8 k hk inp out c :=
    fun c hc => zAt_ccsOf_shift _ (by omega)
  have hagz : ∀ c < laneFprimeEnd X h8 k hk, laneFprimeFill X h8 k hk inp out c =
      circuitEnv (ccsOf (ℓ₁ := ℓz) (laneStepFill X h8 k hk inp out)) c :=
    fun c hc => ((hcirc c (by omega)).trans (hFill c hc)).symm
  have hz1 : ∀ j < 4 + 4, zAt (ccsOf (ℓ₁ := ℓz) (laneStepFill X h8 k hk inp out)) (1 + j) =
      laneFprimeFill X h8 k hk inp out j :=
    fun j hj => (zAt_ccsOf_pub h8 _ hj).trans (hFill j (by omega))
  have hz0 := zAt_ccsOf_zero h8 (laneStepFill X h8 k hk inp out)
  have hrows' := ((laneFprimeOn X h8 k hk).local_rows _ hA.1 _ _ fun i hi => hagz i (by
    rw [laneFprimeEnd, (laneFprimeOn X h8 k hk).next_eq]
    exact hi)).mp hrows
  have hreadF : (laneInputForms (laneFprimeShape X h8)).eval (laneFprimeFill X h8 k hk inp out)
      inp.witness = inp := by
    rw [LaneFInput.eval_agree hdep hE, hinp]
  have hreadC : (laneInputForms (laneFprimeShape X h8)).eval
      (circuitEnv (ccsOf (ℓ₁ := ℓz) (laneStepFill X h8 k hk inp out))) inp.witness = inp := by
    rw [← LaneFInput.eval_agree hdep fun i hi => hagz i (by omega), hreadF]
  have hwit : laneWitnessOf X h8 k hk
      (circuitEnv (ccsOf (ℓ₁ := ℓz) (laneStepFill X h8 k hk inp out))) = inp.witness := by
    funext j
    by_cases hj : j.val < X.zw
    · have hstep := congrFun (laneWitnessOf_step X h8 k hk inp.zi
        (circuitEnv (ccsOf (ℓ₁ := ℓz) (laneStepFill X h8 k hk inp out)))) ⟨j.val, hj⟩
      have hzv : ((laneInputForms (laneFprimeShape X h8)).zNext ⟨j.val, hj⟩).eval
          (circuitEnv (ccsOf (ℓ₁ := ℓz) (laneStepFill X h8 k hk inp out))) =
            out.zNext ⟨j.val, hj⟩ := by
        rw [← hdep.2.2.2.2.1 ⟨j.val, hj⟩ _ _ fun i hi => hagz i (by omega),
          hdep.2.2.2.2.1 ⟨j.val, hj⟩ _ _ hE]
        exact congrFun hzN _
      exact hstep.trans (hzv.trans (congrFun htr₀.2.1 _))
    · show circuitEnv _
        (blockColumn X.zw (laneZiColumn X) (laneFprimeEnd X h8 k hk) (1 + X.zw + j.val)) = _
      have hjk : j.val < X.zw + X.app.k := j.isLt
      rw [blockColumn_own (by omega), hcirc _ (by omega)]
      unfold laneStepFill
      rw [ite_eq_right (by omega), dite_eq_left (show laneFprimeEnd X h8 k hk +
        (1 + X.zw + j.val - (1 + X.zw + X.zw)) - laneFprimeEnd X h8 k hk < X.app.k by omega)]
      refine congrArg inp.witness (Fin.ext ?_)
      show X.zw + _ = j.val
      omega
  have hblock : RowsHold (circuitEnv (ccsOf (ℓ₁ := ℓz) (laneStepFill X h8 k hk inp out)))
      (X.app.rows.map (Row.place X.app.width
        (blockColumn X.zw (laneZiColumn X) (laneFprimeEnd X h8 k hk)))) := by
    refine (X.app.rowsHold_place_iff _
      (circuitEnv (ccsOf (ℓ₁ := ℓz) (laneStepFill X h8 k hk inp out)))).mpr ?_
    rw [laneBlock_zi X h8 k hk]
    have hzi : (fun j => ((laneInputForms (laneFprimeShape X h8)).zi j).eval
        (circuitEnv (ccsOf (ℓ₁ := ℓz) (laneStepFill X h8 k hk inp out)))) = inp.zi :=
      congrArg Protocols.IVC.Input.zi hreadC
    have hv : X.app.valid inp.zi inp.witness := htr₀.1
    rw [← hzi, ← hwit] at hv
    exact hv
  have hread₂ : ((laneFprimeOn X h8 k hk).main.output
      (laneInSlot (laneFprimeShape X h8)).width).eval
        (circuitEnv (ccsOf (ℓ₁ := ℓz) (laneStepFill X h8 k hk inp out))) = out := by
    refine (LaneFOutput.eval_agree hA.2 fun i hi => hagz i hi).symm.trans ?_
    have hspec := (laneFprimeOn X h8 k hk).sound _ (laneFprimeFill X h8 k hk inp out) hA.1 hrows
    have h := (laneFPrimeFC_sound (laneFprimeShape X h8) fprime_hN k hk hX hℓ hℓ₂ ht hL _ _
      _ hspec inp.witness
      (by rw [hreadF]; exact htr₀.1)
      (by
        rw [hreadF]
        refine (htr₀.2.1.symm.trans hzN.symm).trans (funext fun j => ?_)
        exact (hdep.2.2.2.2.1 j _ _ hE).symm)).1
    rw [hreadF] at h
    exact (laneFprimeShape X h8).scheme.transition_unique h htr₀
  refine ⟨fun c hc => by
      show (if c.val = 0 then 1 else _) = 1
      rw [ite_eq_left hc],
    (satC_linkedCCS_iff _ hz0 4 _ (by
      simp only [assemble, List.length_append, List.length_map]
      omega)).mpr ⟨fun j hj => by
        rw [zAt_ccsOf_pub h8 _ hj, show 1 + 4 + 4 + j = j + (1 + 4 + 4) by omega,
          zAt_ccsOf_shift _ (by omega)], by
        rw [assemble, rowsHold_append]
        exact ⟨hrows', hblock⟩⟩,
    Prod.ext (by
      show (laneInputForms (laneFprimeShape X h8)).eval
        (circuitEnv (ccsOf (ℓ₁ := ℓz) (laneStepFill X h8 k hk inp out)))
        (laneWitnessOf X h8 k hk
          (circuitEnv (ccsOf (ℓ₁ := ℓz) (laneStepFill X h8 k hk inp out)))) = inp
      rw [hwit]
      exact hreadC) hread₂, fun j => ?_, fun j => ?_⟩
  · have hj : j.val < 4 := j.isLt
    rw [show 4 + j.val + 1 = 1 + (4 + j.val) by omega, hz1 _ (by omega), hE _ (by omega)]
    exact (laneSOut_eval X h8 _ j).symm.trans (congrFun hsOut j)
  · have hj : j.val < 4 := j.isLt
    rw [show j.val + 1 = 1 + j.val by omega, hz1 _ (by omega), hE _ (by omega)]
    exact (laneSIn_eval X h8 _ j).symm.trans (congrFun hsIn j)

/-- `F'` is sound for its layout: an assignment with `1` in column `0` that satisfies the
assembled CCS reads as an input and output of the augmented transition, with its public columns
`h_i` and `x` and `i + 1 < q`, for every block whose rows fit with `F'`'s. -/
theorem laneFprime_sound (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (ht : 1 ≤ t) (hL : X.L = 2 ^ k)
    (hR : 4 + 4 + (laneFprimeRowsOf X h8 k hk).length + X.app.rows.length ≤ 2 ^ (ℓ₀ + ℓ₁)) :
    (laneFprimeIVC X h8 k hk).FPrimeSound (laneFprimeLayout X h8 k hk) := by
  intro z hz1 hsat
  have hz : zAt z 0 = 1 := by
    have h0 : 0 < 2 ^ ℓz := by omega
    rw [zAt, dite_eq_left h0]
    exact hz1 _ rfl
  obtain ⟨hlink, hrows⟩ := (satC_linkedCCS_iff z hz 4 _ (by
    simp only [assemble, List.length_append, List.length_map]
    omega)).mp hsat
  rw [assemble, rowsHold_append] at hrows
  have hA := (laneFPrimeFC_assumptions (laneFprimeShape X h8) fprime_hN k hk
    (laneInputForms_depends (laneFprimeShape X h8))).1
  have hspec := (laneFprimeOn X h8 k hk).sound _ (circuitEnv z) hA hrows.1
  have hval := (X.app.rowsHold_place_iff _ (circuitEnv z)).mp hrows.2
  rw [laneBlock_zi X h8 k hk] at hval
  obtain ⟨htr, hsIn, hsOut, hit⟩ := laneFPrimeFC_sound (laneFprimeShape X h8) fprime_hN k
    hk hX hℓ hℓ₂ ht hL _ _ _ hspec (laneWitnessOf X h8 k hk (circuitEnv z)) hval
    (laneWitnessOf_step X h8 k hk _ _)
  refine ⟨(LaneIVC.transition_linkedCCS X _ [] 4 _ h8 h8 _ _).mpr htr, funext fun j => ?_,
    funext fun j => ?_, hit⟩
  · have hj : j.val < 4 := j.isLt
    refine Eq.trans ?_ (congrFun hsOut j)
    refine Eq.trans ?_ (laneSOut_eval X h8 (circuitEnv z) j).symm
    show zAt z (4 + j.val + 1) = zAt z (4 + j.val + (1 + 4 + 4))
    rw [show 4 + j.val + 1 = 1 + (4 + j.val) by omega, hlink _ (by omega),
      Nat.add_comm (4 + j.val)]
  · have hj : j.val < 4 := j.isLt
    refine Eq.trans ?_ (congrFun hsIn j)
    refine Eq.trans ?_ (laneSIn_eval X h8 (circuitEnv z) j).symm
    show zAt z (j.val + 1) = zAt z (j.val + (1 + 4 + 4))
    rw [show j.val + 1 = 1 + j.val by omega, hlink _ (by omega), Nat.add_comm j.val]

/-- `F'` is complete for its layout: the prover's assignment of an input and output of the
augmented transition with `i + 1 < q` has `1` in column `0`, satisfies the assembled CCS, reads back
as them, and holds `h_i` and `x` as its public states, for every block whose rows and columns fit
with `F'`'s, when the lane layout encodes the prover's assignment of every such step. -/
theorem laneFprime_complete (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (ht : 1 ≤ t) (hL : X.L = 2 ^ k)
    (hR : 4 + 4 + (laneFprimeRowsOf X h8 k hk).length + X.app.rows.length ≤ 2 ^ (ℓ₀ + ℓ₁))
    (hC : 1 + 4 + 4 + laneFprimeEnd X h8 k hk + X.app.k ≤ 2 ^ ℓz)
    (hE : ∀ inp out, (laneFprimeIVC X h8 k hk).scheme.Transition inp out →
      (laneFprimeIVC X h8 k hk).LaneEncodes ((laneFprimeLayout X h8 k hk).write inp out)) :
    (laneFprimeIVC X h8 k hk).FPrimeComplete (laneFprimeLayout X h8 k hk) := by
  intro inp out htr hsucc
  obtain ⟨h1, h2, h3, h4, h5⟩ := laneFprimeFill_spec X h8 k hk hX hℓ hℓ₂ ht hL hR hC inp out
    ((LaneIVC.transition_linkedCCS X _ [] 4 _ h8 h8 inp out).mp htr) hsucc
  exact ⟨h1, h2, h3, funext h4, funext h5, hE inp out htr⟩

/-- DR-030's target for `F'` on the lane cube, for every block: state width `4`, and `F'` sound
and complete for its layout (`V1LaneFPrimeEncodes`), when `F'`'s rows and the block's fit in
`2^{ℓ₀+ℓ₁}`, its columns and the block's in `2^{ℓz}`, and the lane layout encodes the prover's
assignment of every step that takes the augmented transition. -/
theorem laneFprime_encodes (hX : X.sponge = Duplex.v1) (hℓ : ℓ₀ + ℓ₁ < 2 ^ 32)
    (hℓ₂ : ℓ₂ < 2 ^ 32) (ht : 1 ≤ t) (hL : X.L = 2 ^ k)
    (hR : 4 + 4 + (laneFprimeRowsOf X h8 k hk).length + X.app.rows.length ≤ 2 ^ (ℓ₀ + ℓ₁))
    (hC : 1 + 4 + 4 + laneFprimeEnd X h8 k hk + X.app.k ≤ 2 ^ ℓz)
    (hE : ∀ inp out, (laneFprimeIVC X h8 k hk).scheme.Transition inp out →
      (laneFprimeIVC X h8 k hk).LaneEncodes ((laneFprimeLayout X h8 k hk).write inp out)) :
    V1LaneFPrimeEncodes (laneFprimeIVC X h8 k hk) (laneFprimeLayout X h8 k hk) :=
  ⟨rfl, laneFprime_sound X h8 k hk hX hℓ hℓ₂ ht hL hR,
    laneFprime_complete X h8 k hk hX hℓ hℓ₂ ht hL hR hC hE⟩

end Encode

end ProtogaLattice.Exec.Circuit
