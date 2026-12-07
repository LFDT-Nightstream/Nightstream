import ProtogaLattice.Implementation.FPrime.Stack.Transition
import ProtogaLattice.Implementation.Circuits.Lane.Verifier
import ProtogaLattice.Spec.IVC.Scheme.V1

/-!
# `F'` over the step on the lane cube in one slot, as a formal circuit

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, unit H4 and section 6, and
`paper/decisions/DR-018-recursive-verifier.md`, Phases 4c-ii and 9b and item 6, as DR-027's
`Implementation.FPrime.Stack.Transition`. `F'` over the step on the lane cube in one slot (`Spec.IVC.Scheme.V1`): it
checks one step of the augmented transition but the application, the base case or the fold of
`u_i` into `U_i` at fold index `i − 1`, and the two state hashes. `z_{i+1}` is one of its inputs,
which the application's rows check after `F'`'s. It takes DR-027's scaling of ring elements, its
guard on the fold index and its state hash's forms (`Implementation.FPrime.Stack.Transition`).

* `laneAccScaleFC e V`: `e · V` on every coordinate of an accumulator in generator form for a bit
  `e`, one row each, the multipliers' vectors `K` included (`eMatScaleFC`). With `e = 1` it is `V`
  and with `e = 0` it is `laneInitAcc` (`laneAccScale_one`, `laneAccScale_zero`).
* `laneFPrimeFC X hN k hk inp`: `F'`: the guard on `i`; `U_i`'s digest, the verifier on the lane cube
  at fold index `i − 1` enabled by `e = 1 − [i = 0]`, and `U_{i+1} = e · V`; `h_i`, `U_{i+1}`'s
  digest, `x`, `z_i = z_0` when `i = 0`, `u_i`'s output state `h_i` when `i ≠ 0`, and the public
  states `h_i` and `x`.
-/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Relations

local notation "Q" => Params.v1Modulus

/-! ## Scaling an accumulator on the lane cube -/

section Scale

variable {q r N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ} [NeZero q]

/-- `c · A` on every coordinate of an accumulator in generator form. -/
def laneAccScale (c : Fin q) (A : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N :=
  ⟨fun i => RqC.scale c (A.cm i), fun j => Fq2.scale c (A.r j), fun j => Fq2.scale c (A.lam j),
    Fq2.scale c A.μ0, fun l k => Fq2.scale c (A.K l k), fun i => RqC.scale c (A.Y i),
    fun l => RqC.scale c (A.β l), RqC.scale c A.e, RqC.scale c A.u⟩

end Scale

/-! ## The scaling circuits -/

section ScaleCircuit

variable {r N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}

/-- `e · v` on every entry of a matrix of elements of `E`, one row per coordinate. -/
def eMatScaleFC {k n : ℕ} (e : Lin Q) (v : Fin k → Fin n → ELin Q) :
    FormalCircuit Q (Fin k → Fin n → ELin Q) :=
  forFC (fun _ => ELin.zero) fun i => eVecScaleFC e (v i)

/-- `e · V` on every coordinate of an accumulator in generator form: `cm`, `r`, `λ⃗`, `μ_0`, `K`,
`Ŷ`, `β`, `e`, `u`. -/
def laneAccScaleFC (e : Lin Q) (V : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    FormalCircuit Q (LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :=
  (vecScaleNFC e V.cm).andThen fun cm =>
  (eVecScaleFC e V.r).andThen fun rr =>
  (eVecScaleFC e V.lam).andThen fun lam =>
  (eScaleFC e V.μ0).andThen fun μ0 =>
  (eMatScaleFC e V.K).andThen fun K =>
  (vecScaleNFC e V.Y).andThen fun Y =>
  (vecScaleNFC e V.β).andThen fun β =>
  (rScaleNFC e V.e).andThen fun ee =>
  (rScaleNFC e V.u).mapOut fun u => ⟨cm, rr, lam, μ0, K, Y, β, ee, u⟩

end ScaleCircuit

/-! ## `F'` -/

section FPrime

open ProtogaLattice.Exec.IVC

/-- The lane `F'`'s inputs as forms, for a ring of `N` coefficients, a state of `zw` elements,
public states of `w` and the lane proof's degrees `kl` and `kh`: the key, the iteration `i`,
`z_0`, `z_i`, `z_{i+1}`, `U_i` in generator form, `u_i = (cm, x)`, the fold's proof, and the public
input and output states. -/
structure LaneFPrimeIn (N κ ℓ₀ ℓ₁ s ℓ₂ t zw w kh : ℕ)
    (Accumulator : Type := LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) where
  key : Fin 4 → Lin Q
  iter : Lin Q
  z0 : Fin zw → Lin Q
  zi : Fin zw → Lin Q
  zNext : Fin zw → Lin Q
  U : Accumulator
  cm : Fin κ → RLin Q N
  xu : Fin (w + w) → Lin Q
  π : LStackProof Q N ℓ₀ ℓ₁ kh kh (s + 2) t
  sIn : Fin w → Lin Q
  sOut : Fin w → Lin Q

/-- The lane `F'`'s outputs as forms: `z_{i+1}`, `U_{i+1}` in generator form and `x`. -/
structure LaneFPrimeOut (N κ ℓ₀ ℓ₁ s ℓ₂ t zw w : ℕ)
    (Accumulator : Type := LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) where
  zNext : Fin zw → Lin Q
  U : Accumulator
  x : Fin w → Lin Q

variable {r : ℕ} [Fact (NonSquare Q r)] {N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero N]

variable (X : LaneIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- `F'`'s inputs for `X`. Their type reads `X` only through its dimensions. -/
abbrev LaneFInput :=
  LaneFPrimeIn N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.dk.cs.w (mergedKh X.b X.dk.cs.degree)

/-- `F'`'s outputs for `X`. -/
abbrev LaneFOutput :=
  LaneFPrimeOut N κ ℓ₀ ℓ₁ s ℓ₂ t X.zw X.dk.cs.w

variable {X}

/-- Every input form depends only on the columns below `m`. -/
def LaneFInput.DependsBelow (inp : LaneFInput X) (m : ℕ) : Prop :=
  (∀ j, (inp.key j).DependsBelow m) ∧ inp.iter.DependsBelow m ∧ (∀ j, (inp.z0 j).DependsBelow m) ∧
    (∀ j, (inp.zi j).DependsBelow m) ∧ (∀ j, (inp.zNext j).DependsBelow m) ∧
    LaneAccDepends inp.U m ∧ (∀ i, (inp.cm i).DependsBelow m) ∧ (∀ j, (inp.xu j).DependsBelow m) ∧
    inp.π.DependsBelow m ∧ (∀ j, (inp.sIn j).DependsBelow m) ∧ ∀ j, (inp.sOut j).DependsBelow m

/-- Every output form depends only on the columns below `m`. -/
def LaneFOutput.DependsBelow (out : LaneFOutput X) (m : ℕ) : Prop :=
  (∀ j, (out.zNext j).DependsBelow m) ∧ LaneAccDepends out.U m ∧ ∀ j, (out.x j).DependsBelow m

/-- The inputs' values with the witness `ω`, as Construction 2's input: the iteration as its value's
number. The witness is not an input of `F'`: its first `zw` elements are `z_{i+1}`, and the rest
are the application's own columns. -/
def LaneFInput.eval (inp : LaneFInput X) (env : Env Q) (ω : Fin X.ww → Fin Q) :
    Protocols.IVC.Input X.types :=
  ⟨fun j => (inp.key j).eval env, (inp.iter.eval env).val, fun j => (inp.z0 j).eval env,
    fun j => (inp.zi j).eval env, laneAccEval r inp.U env,
    (fun i => (inp.cm i).eval env, fun j => (inp.xu j).eval env), ω, inp.π.eval r env⟩

/-- The outputs' values, as Construction 2's output. -/
def LaneFOutput.eval (out : LaneFOutput X) (env : Env Q) : Protocols.IVC.Output X.types :=
  ⟨fun j => (out.zNext j).eval env, laneAccEval r out.U env, fun j => (out.x j).eval env⟩

/-- `h_i`'s preimage at the inputs' values. -/
def LaneFInput.prior (inp : LaneFInput X) (env : Env Q) : Protocols.IVC.HashInput X.types :=
  ⟨fun j => (inp.key j).eval env, (inp.iter.eval env).val, fun j => (inp.z0 j).eval env,
    fun j => (inp.zi j).eval env, laneAccEval r inp.U env⟩

/-- The statement the lane verifier checks, as forms: the key, the fold index `i − 1`, `U_i` and
`u_i`. -/
def LaneFInput.stmt (inp : LaneFInput X) : LLaneStatement Q N κ ℓ₀ ℓ₁ s ℓ₂ t X.dk.cs.w :=
  ⟨inp.key, inp.iter - Lin.ofConst 1, inp.U, inp.cm, inp.xu⟩

variable (X)

variable (hN : N ≤ 64) (k : ℕ) (hk : 2 ^ k + 1 < Q)

/-- `F'`'s lane fold of `u_i` into `U_i`, with `e = 1 − zf`: `U_i`'s lane digest, the
lane verifier at fold index `i − 1` enabled by `e`, and `U_{i+1} = e · V`. Its results are the
digest's forms and `U_{i+1}`. -/
def laneFoldStepFC (inp : LaneFInput X) (zf : Lin Q) :
    FormalCircuit Q (List (Lin Q) × LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) :=
  (laneAccDigestFC X.params inp.U).andThen fun dig =>
  (laneVerifierFC .products r X.idx X.bits X.params X.b X.dk.cs hN (Lin.ofConst 1 - zf) inp.stmt dig
    inp.π).andThen fun V =>
  (laneAccScaleFC (Lin.ofConst 1 - zf) V).mapOut fun U' => (dig, U')

/-- `F'`'s state hashes, with `e = 1 − zf`, from the forms `dig` of `U_i`'s digest: `h_i`;
`U_{i+1}`'s digest; `x` from the input `z_{i+1}`; then the checks, `z_i = z_0` when `zf ≠ 0`,
`u_i`'s output state `h_i` when `e ≠ 0`, and the public states `h_i` and `x`. -/
def laneHashesFC (inp : LaneFInput X) (zf : Lin Q) (dig : List (Lin Q))
    (U' : LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N) : FormalCircuit Q (LaneFOutput X) :=
  (hashFC (rootForms X.stateTag) (stateForms inp.key inp.iter inp.z0 inp.zi dig)
    X.dk.cs.w).andThen fun hi =>
  (laneAccDigestFC X.params U').andThen fun dig' =>
  (hashFC (rootForms X.stateTag) (stateForms inp.key (inp.iter + Lin.ofConst 1) inp.z0
    inp.zNext dig') X.dk.cs.w).andThen fun xo =>
  (forFC () fun j : Fin X.zw => condEqCircuit zf (inp.zi j) (inp.z0 j)).andThen fun _ =>
  (forFC () fun j : Fin X.dk.cs.w => condEqCircuit (Lin.ofConst 1 - zf)
    (inp.xu (Fin.natAdd X.dk.cs.w j)) (hi.getD j 0)).andThen fun _ =>
  (forFC () fun j : Fin X.dk.cs.w => eqCircuit (inp.sIn j) (hi.getD j 0)).andThen fun _ =>
  (forFC () fun j : Fin X.dk.cs.w => eqCircuit (inp.sOut j) (xo.getD j 0)).mapOut fun _ =>
    ⟨inp.zNext, U', fun j => xo.getD j 0⟩

/-- The lane `F'` in one slot: the guard on `i`, the lane fold of `u_i` into `U_i` at fold
index `i − 1`, and the state hashes. -/
def laneFPrimeFC (inp : LaneFInput X) : FormalCircuit Q (LaneFOutput X) :=
  (iterGuardFC k hk inp.iter).andThen fun zf =>
  (laneFoldStepFC X hN inp zf).andThen fun f =>
  laneHashesFC X inp zf f.1 f.2

end FPrime

end ProtogaLattice.Exec.Circuit
