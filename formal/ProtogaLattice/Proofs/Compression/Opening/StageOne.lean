import ProtogaLattice.Proofs.Compression.Opening.Keccak

/-!
# The opening verifier's digit-range check (Stage 1) on decoded items and challenges

Decision record: `paper/decisions/DR-053-opening-argument-objects.md`, section 12.

The arithmetic of Stage 1 of a fold level of the pinned verifier, read from source (Akita
`d50f700`, Jolt `25d87ba`, paths under each crate's `src/`):

* a challenge message is a pool of 8-byte candidates, and the challenges are the first
  candidates below the modulus, two for each element of the opening field
  (`jolt-transcript/challenge.rs:188-215`, `decode_pool`);
* a sum-check round holds the coefficients of its polynomial above the constant, and the
  claim after it is `claim - tau * (sum of the coefficients) + (their value at the challenge)`
  (`akita-sumcheck/single.rs:7-15`, `advance_eq_factored_claim`; `jolt-poly/omitted_constant.rs`);
* the equality point is the challenges `tau0` with the ring's coordinates first
  (`akita-types/proof/stage1.rs:26-49`, `from_column_then_ring_challenges`);
* a product stage ends with child claims, and its last claim must be the weighted sum of the
  products of the children's claims, `arity` to a product; the next stage's claim and
  weights are those of the powers of a challenge
  (`akita-verifier/stages/stage1.rs`, `verify_product_prefix`);
* the leaf stage's last claim must be the value at the range image of the weighted sum of the
  leaf polynomials, whose roots are `k (k + 1)` for `k` below half the basis, four to a
  polynomial (`stage1.rs`, `Stage1Verifier::verify`; `akita-params/layout/digit_range.rs`,
  `stage1_root_values`, `leaf_coeffs`, `batch_leaf_polynomials`, `evaluate_leaf_polynomial`).

The levels whose commitment is secured by the Euclidean norm replace the leaf stage by the
norm check of `akita-verifier/stages/physical_l2_norm.rs`, which is not modelled here.

* `pool`: the challenges of a message.
* `advance`, `lastClaim`: the claim through the rounds of a sum-check.
* `productStages`, `leafAccepts`, `accepts`: **the checks of Stage 1.**
-/

namespace ProtogaLattice.Exec.IVC.Lane.OpeningStageOne

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane.OpeningKeccak CompressedArgument
  CompressedPrefix

/-- The candidates of a challenge message that are below the modulus. -/
def accepted (message : Bytes) : List Field :=
  (wordsOf message).filterMap fun word =>
    if small : word.toNat < Params.v1Modulus then some ⟨word.toNat, small⟩ else none

def paired : List Field → List E
  | re :: im :: rest => ⟨re, im⟩ :: paired rest
  | _ => []

/-- **The `count` challenges of a message**, or nothing when the pool holds too few
candidates below the modulus. -/
def pool (count : ℕ) (message : Bytes) : Option (List E) :=
  if count ≤ (paired (accepted message)).length then some ((paired (accepted message)).take count)
  else none

/-- The value at `r` of the polynomial with the coefficients `coefficients` above a zero
constant. -/
def valueAbove (coefficients : List E) (r : E) : E :=
  coefficients.foldr (fun c rest => r * (c + rest)) 0

/-- **The claim after one round** with the equality coordinate `tau`, the round's
coefficients above the constant and the challenge `r`. -/
def advance (claim tau : E) (coefficients : List E) (r : E) : E :=
  claim - tau * coefficients.sum + valueAbove coefficients r

/-- The claim after the rounds, each an equality coordinate, the coefficients and the
challenge. -/
def lastClaim (claim : E) : List (E × List E × E) → E
  | [] => claim
  | (tau, coefficients, r) :: rest => lastClaim (advance claim tau coefficients r) rest

/-- The equality point of the challenges `tau0` with `ring` ring coordinates. -/
def equalityPoint (ring : ℕ) (tau : List E) : List E :=
  tau.drop (tau.length - ring) ++ tau.take (tau.length - ring)

def powers (gamma : E) : ℕ → List E
  | 0 => []
  | count + 1 => 1 :: (powers gamma count).map (gamma * ·)

def weighted (weights claims : List E) : E :=
  ((weights.zip claims).map fun pair => pair.1 * pair.2).sum

/-- The weighted sum of the products of the children's claims, `arity` to a product. -/
def expectedProduct (arity : ℕ) (weights children : List E) : E :=
  weighted weights ((children.toChunks arity).map List.prod)

def addCoefficients : List E → List E → List E
  | a :: as, b :: bs => (a + b) :: addCoefficients as bs
  | as, [] => as
  | [], bs => bs

/-- The coefficients, the constant first, of the monic polynomial with the given roots. -/
def fromRoots : List E → List E
  | [] => [1]
  | root :: rest =>
    addCoefficients ((fromRoots rest).map fun c => -(c * root)) (0 :: fromRoots rest)

/-- The leaf polynomials of a basis. -/
def leaves (basis : ℕ) : List (List E) :=
  (((List.range (basis / 2)).map fun k => ((k * (k + 1) : ℕ) : E)).toChunks 4).map fromRoots

def batchedLeaf (weights : List E) (polynomials : List (List E)) : List E :=
  ((weights.zip polynomials).map fun pair => pair.2.map (pair.1 * ·)).foldl addCoefficients []

def valueAt (coefficients : List E) (x : E) : E :=
  coefficients.foldr (fun c rest => rest * x + c) 0

/-- One product stage: its arity, the coefficients and the challenge of each round, the
children's claims and the challenge of the next weights. -/
structure ProductStage where
  arity : ℕ
  rounds : List (List E × E)
  children : List E
  gamma : E

/-- What the leaf stage starts from: the equality point, the claim and the weights. -/
structure LeafStart where
  point : List E
  claim : E
  weights : List E

/-- **The product stages**: each stage's last claim is the expected product, and the next
stage starts at the stage's challenges. The claims are the public strings that the verifier
absorbs before each stage's rounds. -/
def productStages (start : LeafStart) : List ProductStage → Option LeafStart
  | [] => some start
  | stage :: rest =>
    if stage.rounds.length = start.point.length ∧
        lastClaim start.claim (start.point.zip stage.rounds) =
          expectedProduct stage.arity start.weights stage.children then
      productStages
        ⟨stage.rounds.map (·.2), weighted (powers stage.gamma stage.children.length) stage.children,
          powers stage.gamma stage.children.length⟩ rest
    else none

/-- **The leaf stage's check.** -/
def leafAccepts (basis : ℕ) (start : LeafStart) (rounds : List (List E × E)) (image : E) : Bool :=
  decide (rounds.length = start.point.length ∧
    lastClaim start.claim (start.point.zip rounds) =
      valueAt (batchedLeaf start.weights (leaves basis)) image)

/-- **Stage 1 of a level that is not secured by the Euclidean norm**, from the challenges
`tau0`, the number of ring coordinates, the basis, the product stages, the leaf stage's
rounds and the range image. -/
def accepts (ring basis : ℕ) (tau : List E) (stages : List ProductStage)
    (rounds : List (List E × E)) (image : E) : Bool :=
  match productStages ⟨equalityPoint ring tau, 0, [1]⟩ stages with
  | none => false
  | some start => leafAccepts basis start rounds image

end ProtogaLattice.Exec.IVC.Lane.OpeningStageOne
