import ProtogaLattice.Spec.Accumulation.Hash.OnSystem
import ProtogaLattice.Implementation.Circuits.Gadgets.KExpr
import ProtogaLattice.Implementation.Circuits.Gadgets.Ternary

/-!
# The compiled accumulation verifier as a formal circuit

Decision record: `paper/decisions/DR-041-refresh-certificate.md`. Roadmap of variant R, unit U5a.
The refresh step circuit of variant R runs `CompiledStep.verify`
(`Spec.Accumulation.Hash.Compiled`) on one certificate. This module is that verifier on forms
over v1's prime, for any `CompiledStep` whose challenge field is `Exec.Fq4`, whose sponge has
rate 12 and capacity 4, and whose accumulator leaf is one element of `K`. Definitions and sizes
only. `Proofs.FPrime.TwoSlot.AccVerifierSound` and `AccVerifierComplete` prove its meaning.

* `AccClaimForms`, `AccInstForms`, `AccVerifierIn`: a claim, an accumulator's instance, and the
  verifier's input on forms: the statement, the new accumulator's instance and the proof. A path
  is the children of one node for each level of its tree, so every assignment names a proof whose
  paths have the trees' heights (`CompiledStep.Proof.Shaped`). The child taken at each level is
  not an input: the circuit derives it from the shift query.
* `AccVerifierIn.ops`: `CompiledStep.transcriptOps` on forms.
* `accQueryFC`: one shift query. The position of the fresh tree and the opened row's path
  (`openFC`), the position's digits for the accumulators' tree (`digitsFC` on the same canonical
  bits), and one path for each old accumulator. Its result is the first column of the position's
  bits.
* `AccK`, `AccF`, `accCtxK`, `accCtxF`: the names of the elements of `K` and of `F_q` that the
  decision reads, and their forms.
* `accChecks`: the differences that `CompiledStep.Decides` asks to vanish, as formulas
  (`KExpr`): the new claim's point, `τ` and `x`, and the round checks and last claims of the two
  sum-checks.
* `accPreFC`: the transcript (`transcriptFC`), the `t` queries, the tables of `eq(·, γ)`,
  `eq(·, τ)` and `eq(·, ξ)` (`eqTabFC`), and the differences. `accVerifierFC`: that, and the
  rows that ask every difference to be `0`.
* `accVerifierFC_sized`: `accVerifierColumns` columns and `accVerifierRows` rows, closed in the
  step's dimensions. `accVerifierColumns_eq`: the columns are `150` for each of the
  specification's `CompiledStep.verifyCalls 12` permutation calls, the positions and placed
  children of each query, and `accArithColumns`.
-/

namespace ProtogaLattice.Exec.Circuit

open FormalCircuit RoK RoK.HashTree Protocols.HashAccumulation

local notation "Q" => Params.v1Modulus

attribute [local instance] fact_five_lt_v1

/-! ## The input on forms -/

/-- A claim on forms: `α`, `µ`, `τ`, `x`, `η`. -/
structure AccClaimForms (m κ ν : ℕ) where
  α : Fin ν → KLin Q
  μ : KLin Q
  τ : Fin m → KLin Q
  x : Fin κ → KLin Q
  η : KLin Q

/-- An accumulator's instance on forms: its root of `d` elements and its claim. -/
structure AccInstForms (d m κ ν : ℕ) where
  root : Fin d → Lin Q
  claim : AccClaimForms m κ ν

/-- The four coordinates of an element of `K` on the basis `1, u, v, u v`. -/
def KLin.coords {q : ℕ} (x : KLin q) : List (Lin q) :=
  [x.lo.re, x.lo.im, x.hi.re, x.hi.im]

/-- A vector of elements of `K` as coordinates, element by element. -/
def kVecForms {q n : ℕ} (v : Fin n → KLin q) : List (Lin q) :=
  (List.ofFn v).flatMap KLin.coords

/-- The element of `K` whose coordinates are the first four of the forms `f`. -/
def kOfFn {q : ℕ} [NeZero q] {w : ℕ} (f : Fin w → Lin q) : KLin q :=
  ⟨⟨if h : 0 < w then f ⟨0, h⟩ else 0, if h : 1 < w then f ⟨1, h⟩ else 0⟩,
    ⟨if h : 2 < w then f ⟨2, h⟩ else 0, if h : 3 < w then f ⟨3, h⟩ else 0⟩⟩

/-- The `i`-th element of `K` in a list of coordinates. -/
def kAtForms {q : ℕ} [NeZero q] (l : List (Lin q)) (i : ℕ) : KLin q :=
  ⟨⟨l.getD (i * 4) 0, l.getD (i * 4 + 1) 0⟩, ⟨l.getD (i * 4 + 2) 0, l.getD (i * 4 + 3) 0⟩⟩

/-- A claim on forms as coordinates: `α`, `µ`, `τ`, `x`, `η`. -/
def AccClaimForms.enc {m κ ν : ℕ} (c : AccClaimForms m κ ν) : List (Lin Q) :=
  kVecForms c.α ++ c.μ.coords ++ kVecForms c.τ ++ kVecForms c.x ++ c.η.coords

/-- The operations of sum-check rounds: absorb a round's message, squeeze `w` elements. -/
def roundOpsOf {F : Type*} (w : ℕ) (msgs : List (List F)) : List (SpongeOp F) :=
  msgs.flatMap fun msg => [.absorb msg, .squeeze w]

variable {r m κ k ν lam l₂ s t ρ : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 m κ k ν lam l₂ s t ρ)

/-- **The compiled verifier's input on forms**: the statement (the public inputs, the fresh root
and the old accumulators' instances), the new accumulator's instance, and the proof (the fresh
targets, the two sum-checks' round messages, `ν₀`, and for each shift query the opened row of the
fresh tree and of each old accumulator's tree with the children of each node of its path). -/
structure AccVerifierIn where
  xs : Fin Z.fresh.width → Fin κ → Lin Q
  freshRoot : Fin Z.fresh.digest → Lin Q
  olds : Fin l₂ → AccInstForms Z.acc.digest m κ ν
  new : AccInstForms Z.acc.digest m κ ν
  μs : Fin Z.fresh.width → KLin Q
  first : Fin lam → Fin (Z.step.roundDegree + 1) → KLin Q
  ν₀ : KLin Q
  second : Fin ν → Fin 3 → KLin Q
  freshLeaf : Fin t → Fin Z.fresh.width → Lin Q
  freshKids : Fin t → Fin Z.freshHeight → Fin Z.fresh.arity → Fin Z.fresh.digest → Lin Q
  oldLeaf : Fin t → Fin l₂ → Fin Z.acc.width → Lin Q
  oldKids : Fin t → Fin l₂ → Fin Z.accHeight → Fin Z.acc.arity → Fin Z.acc.digest → Lin Q

variable {Z}

/-- The input of a step as the input of the step with the transcript's tag `τ`. -/
def AccVerifierIn.onTag (I : AccVerifierIn Z) (τ : Fin 4 → ZMod Q) :
    AccVerifierIn (Z.withTag τ) :=
  ⟨I.xs, I.freshRoot, I.olds, I.new, I.μs, I.first, I.ν₀, I.second, I.freshLeaf, I.freshKids,
    I.oldLeaf, I.oldKids⟩

/-- The statement on forms as the absorbed list: the public inputs, the fresh root, and each old
accumulator's root and claim (`CompiledStep.encStatement`). -/
def AccVerifierIn.encStatement (I : AccVerifierIn Z) : List (Lin Q) :=
  (List.ofFn I.xs).flatMap List.ofFn ++ List.ofFn I.freshRoot ++
    (List.ofFn I.olds).flatMap fun a => List.ofFn a.root ++ a.claim.enc

/-- **The transcript's operations on forms** (`CompiledStep.transcriptOps`): the statement and the
fresh targets, the head squeeze, the first sum-check's rounds, the new root with `ν₀` and `η`, the
mid squeeze, and the second sum-check's rounds. -/
def AccVerifierIn.ops (I : AccVerifierIn Z) : List (SpongeOp (Lin Q)) :=
  [.absorb (I.encStatement ++ kVecForms I.μs), .squeeze Z.headSize] ++
      roundOpsOf Z.acc.width ((List.ofFn I.first).map kVecForms) ++
    [.absorb (List.ofFn I.new.root ++ I.ν₀.coords ++ I.new.claim.η.coords), .squeeze Z.midSize] ++
    roundOpsOf Z.acc.width ((List.ofFn I.second).map kVecForms)

variable (Z)

/-- Both trees' arities are positive and at most half of `q`, as a position's digits need. -/
structure AccArities : Prop where
  fresh_pos : 0 < Z.fresh.arity
  fresh_two : 2 * Z.fresh.arity ≤ Q
  acc_pos : 0 < Z.acc.arity
  acc_two : 2 * Z.acc.arity ≤ Q

variable {Z}

/-! ## One shift query -/

/-- **One shift query on forms**, at the squeezed element `x`: the fresh tree's opening at the
position `x` names, the same position's digits for the accumulators' tree, and each old
accumulator's path. Its result is the first column of the position's 64 canonical bits. -/
def accQueryFC (A : AccArities Z) (I : AccVerifierIn Z) (x : Lin Q) (j : Fin t) :
    FormalCircuit Q ℕ :=
  FormalCircuit.atStart fun n =>
    ((openFC Z.fresh A.fresh_pos A.fresh_two x ν Z.freshHeight I.freshRoot (I.freshLeaf j)
        (List.ofFn (I.freshKids j))).andThen fun _ =>
      (digitsFC Z.acc.arity A.acc_pos A.acc_two Z.accHeight (weighted (2 ^ ·) n ν)).andThen
        fun es => forFC () fun i =>
          pathFC Z.acc (I.olds i).root (I.oldLeaf j i) (es.zip (List.ofFn (I.oldKids j i)))).mapOut
      fun _ => n

variable (Z)

/-- The columns of one shift query: the position's 66 and its digits for each tree, and for each
path `150` a permutation call and `arity · digest` a level. -/
def accQueryColumns : ℕ :=
  66 + Z.freshHeight * Z.fresh.arity +
      (150 * Z.fresh.pathCalls 12 Z.freshHeight +
        Z.freshHeight * (Z.fresh.arity * Z.fresh.digest)) +
    (Z.accHeight * Z.acc.arity +
      l₂ * (150 * Z.acc.pathCalls 12 Z.accHeight + Z.accHeight * (Z.acc.arity * Z.acc.digest)))

/-- The rows of one shift query. -/
def accQueryRows : ℕ :=
  68 + Z.freshHeight * (Z.fresh.arity + 1) +
      (150 * Z.fresh.pathCalls 12 Z.freshHeight +
        Z.freshHeight * (Z.fresh.arity * Z.fresh.digest) + Z.fresh.digest) +
    (Z.accHeight * (Z.acc.arity + 1) + 1 +
      l₂ * (150 * Z.acc.pathCalls 12 Z.accHeight + Z.accHeight * (Z.acc.arity * Z.acc.digest) +
        Z.acc.digest))

variable {Z}

theorem accQueryFC_sized (A : AccArities Z) (I : AccVerifierIn Z) (x : Lin Q) (j : Fin t) :
    (accQueryFC A I x j).Sized (accQueryColumns Z) (accQueryRows Z) :=
  Sized.atStart fun n =>
    ((openFC_sized Z.fresh A.fresh_pos A.fresh_two x ν Z.freshHeight I.freshRoot (I.freshLeaf j)
      (List.ofFn (I.freshKids j)) List.length_ofFn).andThen fun _ =>
        (digitsFC_sized Z.acc.arity A.acc_pos A.acc_two Z.accHeight _).andThen fun n' =>
          forFC_sized () _ fun i => by
            have h := pathFC_sized Z.acc (I.olds i).root (I.oldLeaf j i)
              (((digitsFC Z.acc.arity A.acc_pos A.acc_two Z.accHeight
                (weighted (2 ^ ·) n ν)).main.output n').zip (List.ofFn (I.oldKids j i)))
            rwa [List.length_zip, digitsFC_length, List.length_ofFn, Nat.min_self] at h).mapOut _

/-! ## The decision's names -/

/-- The elements of `K` that the decision reads: `1`, the dummy claim's `η`, the old and new
claims, the proof's messages and opened symbols, the challenges, and the entries of the tables of
`eq(·, γ)`, `eq(·, τ)` and `eq(·, ξ)`. -/
inductive AccK (w m κ ν lam l₂ t ρ D : ℕ) where
  | one
  | eta0
  | oα (i : Fin l₂) (c : Fin ν)
  | oμ (i : Fin l₂)
  | oτ (i : Fin l₂) (c : Fin m)
  | ox (i : Fin l₂) (c : Fin κ)
  | oη (i : Fin l₂)
  | nα (c : Fin ν)
  | nμ
  | nτ (c : Fin m)
  | nx (c : Fin κ)
  | nη
  | μs (j : Fin w)
  | first (j : Fin lam) (d : Fin (D + 1))
  | ν₀
  | second (j : Fin ν) (d : Fin 3)
  | sym (j : Fin t) (i : Fin l₂)
  | τs (j : Fin w) (c : Fin m)
  | τ (i : Fin lam)
  | ω
  | γ (i : Fin lam)
  | ξ (i : Fin ρ)
  | α (c : Fin ν)
  | eγ (n : ℕ)
  | eτ (n : ℕ)
  | eξ (n : ℕ)

/-- The elements of `F_q` that the decision reads: the public inputs, the opened symbols of the
fresh words, and the bits of each shift query. -/
inductive AccF (w κ ν t : ℕ) where
  | pub (j : Fin w) (c : Fin κ)
  | leaf (j : Fin t) (i : Fin w)
  | bit (j : Fin t) (c : Fin ν)

/-- The squeezes on forms as the challenges' forms. -/
structure AccSqueezes (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 m κ k ν lam l₂ s t ρ) where
  outs : List (List (Lin Q))

namespace AccSqueezes

variable (S : AccSqueezes Z)

/-- The head squeeze. -/
def head : List (Lin Q) := S.outs.getD 0 []

/-- The mid squeeze. -/
def mid : List (Lin Q) := S.outs.getD (1 + lam) []

/-- Coordinate `c` of the zerocheck randomness `τ_j` of fresh instance `j`. -/
def τs (j : Fin Z.fresh.width) (c : Fin m) : KLin Q := kAtForms S.head (j * m + c)

/-- Coordinate `i` of `τ`. -/
def τ (i : Fin lam) : KLin Q := kAtForms S.head (Z.fresh.width * m + i)

/-- `ω`. -/
def ω : KLin Q := kAtForms S.head (Z.fresh.width * m + lam)

/-- The first sum-check's challenge of round `i`. -/
def γ (i : Fin lam) : KLin Q := kAtForms (S.outs.getD (1 + i) []) 0

/-- The element that names shift query `j`. -/
def shift (j : Fin t) : Lin Q := S.mid.getD j 0

/-- Coordinate `i` of `ξ`. -/
def ξ (i : Fin ρ) : KLin Q := kAtForms (S.mid.drop t) i

/-- The second sum-check's challenge of round `c`. -/
def α (c : Fin ν) : KLin Q := kAtForms (S.outs.getD (2 + lam + c) []) 0

end AccSqueezes

/-- The forms of the decision's elements of `K`, from the input, the constant `η₀` of the dummy
claim, the squeezes and the three tables. -/
def accCtxK (I : AccVerifierIn Z) (η₀ : Fq4 Q r) (S : AccSqueezes Z) (tg tt tx : List (KLin Q)) :
    AccK Z.fresh.width m κ ν lam l₂ t ρ Z.step.roundDegree → KLin Q
  | .one => KLin.one
  | .eta0 => KLin.const η₀
  | .oα i c => (I.olds i).claim.α c
  | .oμ i => (I.olds i).claim.μ
  | .oτ i c => (I.olds i).claim.τ c
  | .ox i c => (I.olds i).claim.x c
  | .oη i => (I.olds i).claim.η
  | .nα c => I.new.claim.α c
  | .nμ => I.new.claim.μ
  | .nτ c => I.new.claim.τ c
  | .nx c => I.new.claim.x c
  | .nη => I.new.claim.η
  | .μs j => I.μs j
  | .first j d => I.first j d
  | .ν₀ => I.ν₀
  | .second j d => I.second j d
  | .sym j i => kOfFn (I.oldLeaf j i)
  | .τs j c => S.τs j c
  | .τ i => S.τ i
  | .ω => S.ω
  | .γ i => S.γ i
  | .ξ i => S.ξ i
  | .α c => S.α c
  | .eγ n => tg.getD n KLin.zero
  | .eτ n => tt.getD n KLin.zero
  | .eξ n => tx.getD n KLin.zero

/-- The forms of the decision's elements of `F_q`: the public inputs, the opened symbols of the
fresh words, and bit `c` of shift query `j` at the column `bits j + c`. -/
def accCtxF (I : AccVerifierIn Z) (bits : Fin t → ℕ) : AccF Z.fresh.width κ ν t → Lin Q
  | .pub j c => I.xs j c
  | .leaf j i => I.freshLeaf j i
  | .bit j c => Lin.var (bits j + c)

/-! ## The decision's differences -/

section Checks

open KExpr

variable (w m κ ν lam l₂ s t ρ D : ℕ)

local notation "E" => KExpr (AccK w m κ ν lam l₂ t ρ D) (AccF w κ ν t)

/-- `eq(a, b) = ∏_c ((1 − b_c) + a_c (2 b_c − 1))`, one product a coordinate and one to join
each. -/
def eqValE {n : ℕ} (a b : Fin n → E) : E :=
  prodE (leaf .one) (List.ofFn fun c =>
    add (sub (leaf .one) (b c)) (mul (a c) (sub (add (b c) (b c)) (leaf .one))))

/-- The new claim's point is the second sum-check's challenges. -/
def chkAlpha : List E :=
  List.ofFn fun c : Fin ν => sub (leaf (.nα c)) (leaf (.α c))

/-- The new claim's `τ` is the fold by `γ` of the claims' `τ`: the fresh `τ_j`, then the old
claims'. The dummy claims' are `0`. -/
def chkTau : List E :=
  List.ofFn fun c : Fin m => sub (leaf (.nτ c))
    (add (sumE (List.ofFn fun j : Fin w => mul (leaf (.eγ j)) (leaf (.τs j c))))
      (sumE (List.ofFn fun i : Fin l₂ => mul (leaf (.eγ (w + i))) (leaf (.oτ i c)))))

/-- The new claim's `x` is the fold by `γ` of the claims' `x`: the public inputs of the fresh
instances, then the old claims'. -/
def chkX : List E :=
  List.ofFn fun c : Fin κ => sub (leaf (.nx c))
    (add (sumE (List.ofFn fun j : Fin w => scale (.pub j c) (leaf (.eγ j))))
      (sumE (List.ofFn fun i : Fin l₂ => mul (leaf (.eγ (w + i))) (leaf (.ox i c)))))

/-- The first sum-check's claimed sum `∑_i eq(τ, i) (µ_i + ω η_i)`: the fresh targets, the old
claims, and the dummy claims' `ω η₀` at the rest of the table. -/
def target₁ : E :=
  add
    (add (sumE (List.ofFn fun j : Fin w => mul (leaf (.eτ j)) (leaf (.μs j))))
      (sumE (List.ofFn fun i : Fin l₂ =>
        mul (leaf (.eτ (w + i))) (add (leaf (.oμ i)) (mul (leaf .ω) (leaf (.oη i)))))))
    (mul (sumE (List.ofFn fun n : Fin (2 ^ lam - (w + l₂)) => leaf (.eτ (w + l₂ + n))))
      (mul (leaf .ω) (leaf .eta0)))

/-- The first sum-check's last claim `eq(τ, γ) (ν₀ + ω η)`. -/
def final₁ : E :=
  mul (eqValE w m κ ν lam l₂ t ρ D (fun i => leaf (.τ i)) fun i => leaf (.γ i))
    (add (leaf .ν₀) (mul (leaf .ω) (leaf .nη)))

/-- The value of the folded word at shift query `j`: `∑_i eq(γ, i) f_i(x_j)` over the opened
symbols of the fresh words and of the old accumulators' words. -/
def openedE (j : Fin t) : E :=
  add (sumE (List.ofFn fun i : Fin w => scale (.leaf j i) (leaf (.eγ i))))
    (sumE (List.ofFn fun i : Fin l₂ => mul (leaf (.eγ (w + i))) (leaf (.sym j i))))

/-- `∑ eq(i, ξ)` over the `1 + s` evaluation claims at `ζ₀`. -/
def headξ : E :=
  sumE (List.ofFn fun n : Fin (1 + s) => leaf (.eξ n))

/-- The second sum-check's claimed sum `∑_i eq(i, ξ) ν_i`. -/
def target₂ : E :=
  add (mul (headξ w m κ ν lam l₂ s t ρ D) (leaf .ν₀))
    (sumE (List.ofFn fun j : Fin t =>
      mul (leaf (.eξ (1 + s + j))) (openedE w m κ ν lam l₂ t ρ D j)))

/-- Coordinate `c` of `ζ₀ = Â(γ)`: the fresh and the dummy claims' points are `0`. -/
def zeta0 (c : Fin ν) : E :=
  sumE (List.ofFn fun i : Fin l₂ => mul (leaf (.eγ (w + i))) (leaf (.oα i c)))

/-- `eq(x_j, α)` for shift query `j` from its bits: one product with a bit a coordinate. -/
def bitEqE (j : Fin t) : E :=
  prodE (leaf .one) (List.ofFn fun c : Fin ν =>
    add (sub (leaf .one) (leaf (.α c)))
      (scale (.bit j c) (sub (add (leaf (.α c)) (leaf (.α c))) (leaf .one))))

/-- The second sum-check's last claim `µ eq⋆(α)`. -/
def final₂ : E :=
  mul (leaf .nμ)
    (add
      (mul (headξ w m κ ν lam l₂ s t ρ D)
        (eqValE w m κ ν lam l₂ t ρ D (zeta0 w m κ ν lam l₂ t ρ D) fun c => leaf (.α c)))
      (sumE (List.ofFn fun j : Fin t =>
        mul (leaf (.eξ (1 + s + j))) (bitEqE w m κ ν lam l₂ t ρ D j))))

/-- **The differences that the decision asks to vanish**: the new claim's point, `τ` and `x`, and
the two sum-checks. -/
def accChecks : List E :=
  chkAlpha w m κ ν lam l₂ t ρ D ++ chkTau w m κ ν lam l₂ t ρ D ++ chkX w m κ ν lam l₂ t ρ D ++
    roundChecks lam (fun j d => leaf (.first j d)) (fun j => leaf (.γ j))
      (target₁ w m κ ν lam l₂ t ρ D) (final₁ w m κ ν lam l₂ t ρ D) ++
    roundChecks (D := 2) ν (fun j d => leaf (.second j d)) (fun j => leaf (.α j))
      (target₂ w m κ ν lam l₂ s t ρ D) (final₂ w m κ ν lam l₂ s t ρ D)

/-- The columns of the decision's formulas: `7` for each product in `K` and `4` for each product
with an element of `F_q`, in the order of `accChecks`. -/
def accChecksCost : ℕ :=
  m * (7 * w + 7 * l₂) + κ * (4 * w + 7 * l₂) +
    (7 * w + 14 * l₂ + 14 + (7 * lam + 7 * (lam - 1) + 14) + lam * (7 * D)) +
    (7 + t * (7 + (4 * w + 7 * l₂)) +
      (7 + (7 + (7 * ν + 7 * (ν - 1) + ν * (7 * l₂)) + t * (7 + (4 * ν + 7 * (ν - 1))))) +
      ν * (7 * 2))

theorem cost_eqValE {n : ℕ} (a b : Fin n → E) (hb : ∀ c, (b c).cost = 0) :
    (eqValE w m κ ν lam l₂ t ρ D a b).cost = ∑ c, ((a c).cost + 7) + 7 * (n - 1) := by
  rw [eqValE, cost_prodE_ofFn rfl]
  simp only [cost, hb, Nat.add_zero, Nat.zero_add]

theorem accChecks_cost :
    ((accChecks w m κ ν lam l₂ s t ρ D).map cost).sum = accChecksCost w m κ ν lam l₂ t D := by
  have hξ : (headξ w m κ ν lam l₂ s t ρ D).cost = 0 := by
    rw [headξ, cost_sumE_ofFn]
    exact Finset.sum_eq_zero fun _ _ => rfl
  have hz : ∀ c, (zeta0 w m κ ν lam l₂ t ρ D c).cost = l₂ * 7 := fun c => by
    rw [zeta0, cost_sumE_ofFn]
    simp [cost]
  have ho : ∀ j, (openedE w m κ ν lam l₂ t ρ D j).cost = 4 * w + 7 * l₂ := fun j => by
    rw [openedE, cost, cost_sumE_ofFn, cost_sumE_ofFn]
    simp [cost, Nat.mul_comm]
  have hb : ∀ j, (bitEqE w m κ ν lam l₂ t ρ D j).cost = 4 * ν + 7 * (ν - 1) := fun j => by
    rw [bitEqE, cost_prodE_ofFn rfl]
    simp [cost, Nat.mul_comm]
  have h₁ : (target₁ w m κ ν lam l₂ t ρ D).cost = 7 * w + 14 * l₂ + 14 := by
    simp only [target₁, cost, cost_sumE_ofFn, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, smul_eq_mul]
    ring
  have h₂ : (final₁ w m κ ν lam l₂ t ρ D).cost = 7 * lam + 7 * (lam - 1) + 14 := by
    rw [final₁, cost, cost_eqValE _ _ _ _ _ _ _ _ _ _ _ fun _ => rfl]
    simp only [cost, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
    ring
  have h₃ : (target₂ w m κ ν lam l₂ s t ρ D).cost = 7 + t * (7 + (4 * w + 7 * l₂)) := by
    simp only [target₂, cost, cost_sumE_ofFn, hξ, ho, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, smul_eq_mul]
    ring
  have h₄ : (final₂ w m κ ν lam l₂ s t ρ D).cost =
      7 + (7 + (7 * ν + 7 * (ν - 1) + ν * (7 * l₂)) + t * (7 + (4 * ν + 7 * (ν - 1)))) := by
    simp only [final₂, cost, cost_sumE_ofFn, hξ, hb,
      cost_eqValE w m κ ν lam l₂ t ρ D (zeta0 w m κ ν lam l₂ t ρ D) (fun c => leaf (.α c))
        (fun _ => rfl), hz, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
    ring
  simp only [accChecks, List.map_append, List.sum_append]
  rw [cost_roundChecks lam _ _ _ _ (fun _ _ => rfl) fun _ => rfl,
    cost_roundChecks ν _ _ _ _ (fun _ _ => rfl) fun _ => rfl, h₁, h₂, h₃, h₄]
  simp only [chkAlpha, chkTau, chkX, List.map_ofFn, List.sum_ofFn, Function.comp_def, cost,
    cost_sumE_ofFn, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  simp only [accChecksCost]
  ring

theorem accChecks_length :
    (accChecks w m κ ν lam l₂ s t ρ D).length = ν + m + κ + (lam + 1) + (ν + 1) := by
  simp only [accChecks, List.length_append, chkAlpha, chkTau, chkX, List.length_ofFn,
    length_roundChecks]

end Checks

/-! ## The verifier -/

section Calls

theorem length_kVecForms {q n : ℕ} (v : Fin n → KLin q) : (kVecForms v).length = n * 4 := by
  simp [kVecForms, List.length_flatMap, KLin.coords, Function.comp_def, List.ofFn_const]

theorem AccClaimForms.length_enc (c : AccClaimForms m κ ν) :
    c.enc.length = (ν + 1 + m + κ + 1) * 4 := by
  simp only [AccClaimForms.enc, List.length_append, length_kVecForms, KLin.coords,
    List.length_cons, List.length_nil]
  ring

theorem AccVerifierIn.length_encStatement (I : AccVerifierIn Z) :
    I.encStatement.length =
      Z.fresh.width * κ + Z.fresh.digest + l₂ * (Z.acc.digest + (ν + 1 + m + κ + 1) * 4) := by
  simp only [AccVerifierIn.encStatement, List.length_append, List.length_flatMap,
    List.length_ofFn, AccClaimForms.length_enc, List.map_ofFn, Function.comp_def,
    List.ofFn_const, List.sum_replicate, smul_eq_mul]

/-- Rounds whose messages have `L` elements cost `pairCalls rate L w` each. -/
theorem costs_roundOpsOf {F : Type*} {rate w L : ℕ} (hr : 0 < rate) (hw : 0 < w) :
    ∀ msgs : List (List F), (∀ msg ∈ msgs, msg.length = L) →
      Costs rate (roundOpsOf w msgs) (msgs.length * pairCalls rate L w)
  | [], _ => by
    rw [List.length_nil, Nat.zero_mul]
    exact Costs.nil
  | msg :: msgs, h => by
    have hpair := costs_pair hr msg hw
    rw [h msg (List.mem_cons_self ..)] at hpair
    have := hpair.append (costs_roundOpsOf hr hw msgs fun x hx => h x (List.mem_cons_of_mem _ hx))
    rw [List.length_cons, Nat.succ_mul, Nat.add_comm]
    exact this

/-- **The transcript on forms calls the permutation as the specification's does**:
`CompiledStep.transcriptCalls 12` times, for an accumulator leaf of four elements. -/
theorem AccVerifierIn.calls_ops (I : AccVerifierIn Z) (hw : Z.acc.width = 4)
    (hmid : 0 < Z.midSize) : Duplex.calls 12 I.ops = Z.transcriptCalls 12 := by
  have hw0 : 0 < Z.acc.width := by omega
  have hhead : 0 < Z.headSize := Nat.mul_pos (Nat.succ_pos _) hw0
  have h₁ := costs_pair (r := 12) (by norm_num) (I.encStatement ++ kVecForms I.μs) hhead
  rw [List.length_append, AccVerifierIn.length_encStatement, length_kVecForms] at h₁
  have h₂ := costs_roundOpsOf (rate := 12) (w := Z.acc.width)
    (L := (Z.step.roundDegree + 1) * 4) (by norm_num) hw0
    ((List.ofFn I.first).map kVecForms) fun msg hmsg => by
      obtain ⟨v, -, rfl⟩ := List.mem_map.mp hmsg
      exact length_kVecForms v
  have h₃ := costs_pair (r := 12) (by norm_num)
    (List.ofFn I.new.root ++ I.ν₀.coords ++ I.new.claim.η.coords) hmid
  have h₄ := costs_roundOpsOf (rate := 12) (w := Z.acc.width) (L := 3 * 4) (by norm_num) hw0
    ((List.ofFn I.second).map kVecForms) fun msg hmsg => by
      obtain ⟨v, -, rfl⟩ := List.mem_map.mp hmsg
      exact length_kVecForms v
  have hlen : (List.ofFn I.new.root ++ I.ν₀.coords ++ I.new.claim.η.coords).length =
      Z.acc.digest + 2 * 4 := by
    simp only [List.length_append, List.length_ofFn, KLin.coords, List.length_cons,
      List.length_nil]
  rw [hlen] at h₃
  rw [List.length_map, List.length_ofFn] at h₂ h₄
  have hc : Duplex.calls 12 I.ops = _ := (((h₁.append h₂).append h₃).append h₄).calls
  rw [hc, CompiledStep.transcriptCalls, CompiledStep.headAbsorb, hw]

end Calls

variable (cap : Fin 4 → Lin Q)

/-- **The verifier up to its differences**, with the transcript's capacity on the forms `cap`:
the transcript, the `t` shift queries, the tables of `eq(·, γ)`, `eq(·, τ)` and `eq(·, ξ)`, and
the decision's differences as elements of `K`. -/
def accPreFC (A : AccArities Z) (η₀ : Fq4 Q r) (I : AccVerifierIn Z) :
    FormalCircuit Q (List (KLin Q)) :=
  (transcriptFC cap I.ops).andThen fun outs =>
    (forFC 0 fun j => accQueryFC A I (AccSqueezes.shift (Z := Z) ⟨outs⟩ j) j).andThen fun bits =>
      (eqTabFC r lam (AccSqueezes.γ (Z := Z) ⟨outs⟩)).andThen fun tg =>
        (eqTabFC r lam (AccSqueezes.τ (Z := Z) ⟨outs⟩)).andThen fun tt =>
          (eqTabFC r ρ (AccSqueezes.ξ (Z := Z) ⟨outs⟩)).andThen fun tx =>
            diffsFC r (accCtxK I η₀ ⟨outs⟩ tg tt tx) (accCtxF I bits)
              (accChecks Z.fresh.width m κ ν lam l₂ s t ρ Z.step.roundDegree)

/-- **The compiled accumulation verifier as a formal circuit**, on the statement, the new
accumulator's instance and the proof of `I`, with `η₀` the constant `η` of the dummy claim and
the transcript's capacity on the forms `cap`: the transcript in the specification's order, the openings of the fresh tree and of each old
accumulator's tree at the `t` shift queries, and every equality of `CompiledStep.Decides`. -/
def accVerifierFC (A : AccArities Z) (η₀ : Fq4 Q r) (I : AccVerifierIn Z) : FormalCircuit Q Unit :=
  (accPreFC cap A η₀ I).andThen zerosFC

variable (Z)

/-- The columns of the tables and of the decision's formulas. -/
def accArithColumns : ℕ :=
  7 * (2 ^ lam - 1) + (7 * (2 ^ lam - 1) + (7 * (2 ^ ρ - 1) +
    accChecksCost Z.fresh.width m κ ν lam l₂ t Z.step.roundDegree))

/-- **The verifier's columns**: `150` for each permutation call of the transcript, the `t` shift
queries, and the arithmetic in `K`. -/
def accVerifierColumns : ℕ :=
  150 * Z.transcriptCalls 12 + (t * accQueryColumns Z + accArithColumns Z)

/-- **The verifier's rows**: those of the transcript and of the queries, one for each column of
the arithmetic, and four for each of the decision's equalities in `K`. -/
def accVerifierRows : ℕ :=
  150 * Z.transcriptCalls 12 + (t * accQueryRows Z + accArithColumns Z) +
    (ν + m + κ + (lam + 1) + (ν + 1)) * 4

variable {Z}

theorem accPreFC_length (A : AccArities Z) (η₀ : Fq4 Q r) (I : AccVerifierIn Z) (n : ℕ) :
    ((accPreFC cap A η₀ I).main.output n).length = ν + m + κ + (lam + 1) + (ν + 1) := by
  rw [accPreFC, andThen_output, andThen_output, andThen_output, andThen_output, andThen_output,
    diffsFC_length, accChecks_length]

theorem accPreFC_sized (A : AccArities Z) (η₀ : Fq4 Q r) (I : AccVerifierIn Z)
    (hw : Z.acc.width = 4) (hmid : 0 < Z.midSize) :
    (accPreFC cap A η₀ I).Sized (accVerifierColumns Z)
      (150 * Z.transcriptCalls 12 + (t * accQueryRows Z + accArithColumns Z)) := by
  have hT := transcriptFC_sized cap I.ops
  rw [I.calls_ops hw hmid] at hT
  unfold accPreFC accVerifierColumns accArithColumns
  rw [← accChecks_cost Z.fresh.width m κ ν lam l₂ s t ρ Z.step.roundDegree]
  exact Sized.andThen hT fun _ => Sized.andThen
    (forFC_sized 0 _ fun j => accQueryFC_sized A I _ j) fun _ =>
      Sized.andThen (eqTabFC_sized r lam _) fun _ => Sized.andThen (eqTabFC_sized r lam _) fun _ =>
        Sized.andThen (eqTabFC_sized r ρ _) fun _ => diffsFC_sized r _ _ _

/-- **The verifier's size**: `accVerifierColumns` columns and `accVerifierRows` rows, from any
start and for any input forms, for an accumulator leaf of four elements. -/
theorem accVerifierFC_sized (A : AccArities Z) (η₀ : Fq4 Q r) (I : AccVerifierIn Z)
    (hw : Z.acc.width = 4) (hmid : 0 < Z.midSize) :
    (accVerifierFC cap A η₀ I).Sized (accVerifierColumns Z) (accVerifierRows Z) :=
  ((accPreFC_sized cap A η₀ I hw hmid).andThen fun n => by
    have h := zerosFC_sized ((accPreFC cap A η₀ I).main.output n)
    rwa [accPreFC_length] at h).congr (Nat.add_zero _) rfl

/-- The verifier's columns by the specification's count of calls: `150` for each of
`CompiledStep.verifyCalls 12`, then for each query the position's 66 columns, the digits and the
placed children of each tree, and the arithmetic in `K`. -/
theorem accVerifierColumns_eq :
    accVerifierColumns Z =
      150 * Z.verifyCalls 12 +
        t * (66 + Z.freshHeight * Z.fresh.arity * (1 + Z.fresh.digest) +
          Z.accHeight * Z.acc.arity * (1 + l₂ * Z.acc.digest)) +
        accArithColumns Z := by
  simp only [accVerifierColumns, accQueryColumns, CompiledStep.verifyCalls]
  ring

end ProtogaLattice.Exec.Circuit
