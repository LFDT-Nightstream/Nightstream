import ProtogaLattice.Spec.Accumulation.Hash.Compiled

/-!
# A chain of certificates of the compiled accumulation step

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, sections 2 and 7 (variant L) and
"The Lean target", unit 8. Paper: ePrint 2025/753, Construction 10.4 and Definition 10.2.
Specification only.

A slot carries one hash accumulator. Each certificate is one compiled accumulation step of
`fresh.width` fresh instances into it, and a chain is the certificates of one slot in order: the
old accumulator of each is the new accumulator of the one before, and the first folds the
accumulator `start`.

* `Certificate`: the public inputs of the fresh instances, the root of their words, the new
  accumulator and the step's proof. `Certificate.statement old`: its statement on the old
  accumulator `old`, which stands in every one of the step's `ℓ₂` old places.
* `lastAcc start certs`, `chain start certs`: the accumulator after a chain, and each
  certificate's statement, new accumulator and proof.
* `verifyAll`: the compiled verifier on every certificate in turn. It does not stop at a
  rejection, so its calls are the calls of every certificate.
* `Opening`, `Opening.Checks`, `decideM`: the decider on the last accumulator. It reads the
  accumulated witness and an authentication path for every symbol of its word, checks that every
  path has the tree's height before it hashes one, checks every path against the root, and
  checks the code and the claim. Construction 10.4's decider recommits to the word instead. The
  two accept the same witnesses off a digest collision, and this one puts the calls of every
  honest opening in the trace, which the reader of `RelaxedAcc` needs. It costs `2^ν` paths
  where a tree costs about `2^ν · arity / (arity − 1)` hashes.
* `CertChain`, `CertChain.entry`, `CertChain.checkM`: a slot's chain with its decider part, its
  `i`-th certificate as the compiled verifier reads it, and the check of the
  final verifier of variant L on it: at most `bound` certificates, every one verified, and the
  decider on the last accumulator. A longer chain is rejected before any call.
* `extractChain`, `CertChain.extract`: the chain's extractor, `stepExtract` at each certificate
  from the last to the first, a function of the permutation's trace, the chain and the decider's
  witness.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- One certificate: the public inputs of the `fresh.width` instances it accumulates, the root of
their words, the new accumulator and the proof of the compiled step. -/
structure Certificate where
  xs : Fin Z.fresh.width → Fin κ → F
  freshRoot : Z.fresh.Digest
  new : AccInstance Z.acc.Digest K m κ ν
  proof : Z.Proof

variable {Z}

/-- The statement of a certificate that folds the accumulator `old`: `old` stands in each of the
step's old places. -/
def Certificate.statement (C : Z.Certificate) (old : AccInstance Z.acc.Digest K m κ ν) :
    Z.Statement :=
  ⟨C.xs, C.freshRoot, fun _ => old⟩

variable (Z)

/-- The accumulator after the certificates of a chain from `start`. -/
def lastAcc (start : AccInstance Z.acc.Digest K m κ ν) :
    List Z.Certificate → AccInstance Z.acc.Digest K m κ ν
  | [] => start
  | C :: Cs => lastAcc C.new Cs

/-- The statement, new accumulator and proof of each certificate of a chain from `start`: each
folds the new accumulator of the one before. -/
def chain (start : AccInstance Z.acc.Digest K m κ ν) :
    List Z.Certificate → List (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)
  | [] => []
  | C :: Cs => (C.statement start, C.new, C.proof) :: chain C.new Cs

/-- The decider's part of a final proof for one slot: the witness of the last accumulator and an
authentication path for each symbol of its word. -/
structure Opening where
  witness : AccWitness K k ν
  paths : Fin (2 ^ ν) → List (Step Z.acc.Digest Z.acc.arity)

variable {Z}

/-- The row of the tree at position `j`: the coordinates of the word's symbol there. -/
def Opening.leaf (D : Z.Opening) (j : Fin (2 ^ ν)) : Z.acc.Leaf :=
  Z.coords ((cubeWord ν).symm D.witness.word j)

/-- Every path has the tree's height. The decider rejects any other opening before it hashes. -/
def Opening.Shaped (D : Z.Opening) : Prop :=
  ∀ j, (D.paths j).length = Z.accHeight

/-- What the decider checks without the permutation: path `j` leads to position `j`, the word
encodes the message, and the accumulator's claim holds of the word. -/
def Opening.Checks (D : Z.Opening) (a : AccInstance Z.acc.Digest K m κ ν) : Prop :=
  (∀ j : Fin (2 ^ ν), (D.paths j).map Prod.fst = digits Z.acc.arity Z.accHeight j) ∧
    Z.step.code.encode D.witness.msg = D.witness.word ∧
    a.claim.Holds Z.step.code Z.step.system D.witness.word

/-- The openings that the decider checks against the root `rt`: every symbol of the word. -/
def Opening.openings (D : Z.Opening) (rt : Z.acc.Digest) :
    List (Z.acc.Digest × Z.acc.Leaf × List (Step Z.acc.Digest Z.acc.arity)) :=
  List.ofFn fun j => (rt, D.leaf j, D.paths j)

variable (Z)

section Verifier

variable [DecidableEq F]

/-- The compiled verifier on each statement, new accumulator and proof in turn. It accepts when
every one is accepted, and it runs every one. -/
noncomputable def verifyAll :
    List (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof) → BlockComp F r c Bool
  | [] => .pure true
  | o :: os => (Z.verify o.1 o.2.1 o.2.2).bind fun b => (fun bs => b && bs) <$> verifyAll os

open Classical in
/-- **The decider on an accumulator**, a computation whose queries are the permutation's calls:
reject an opening with a path that does not have the tree's height, check every symbol's path
against the root, and check the code and the claim. -/
noncomputable def decideM (a : AccInstance Z.acc.Digest K m κ ν) (D : Z.Opening) :
    BlockComp F r c Bool :=
  if D.Shaped then
    (opensM Z.acc (D.openings a.root)).bind fun b => .pure (b && decide (D.Checks a))
  else .pure false

end Verifier

/-- A slot's chain of certificates with the decider's part for its last accumulator. -/
structure CertChain where
  start : AccInstance Z.acc.Digest K m κ ν
  certs : List Z.Certificate
  opening : Z.Opening

variable {Z}

/-- The last accumulator of the chain. -/
def CertChain.last (L : Z.CertChain) : AccInstance Z.acc.Digest K m κ ν :=
  Z.lastAcc L.start L.certs

/-- The `i`-th certificate of the chain as a statement, a new accumulator and a proof. Past the
chain's end it is the zero statement on `start` with the zero proof, which no theorem reads. -/
def CertChain.entry (L : Z.CertChain) (i : ℕ) :
    Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof :=
  (Z.chain L.start L.certs).getD i
    (⟨0, 0, fun _ => L.start⟩, L.start, ⟨0, 0, 0, 0, fun _ => (0, []), fun _ _ => (0, [])⟩)

/-- **The check of a slot's chain by the final verifier of variant L**: at most `bound`
certificates, every certificate accepted by the compiled verifier on the accumulator before it,
and the decider on the last accumulator. A chain of more than `bound` certificates is rejected
before any call. -/
noncomputable def CertChain.checkM [DecidableEq F] (bound : ℕ) (L : Z.CertChain) :
    BlockComp F r c Bool :=
  if L.certs.length ≤ bound then
    (Z.verifyAll (Z.chain L.start L.certs)).bind fun b =>
      (Z.decideM L.last L.opening).bind fun d => .pure (b && d)
  else .pure false

variable (Z)

/-- **The extractor of a chain**, with no search and no second run: from a codeword `u` for the
last accumulator, walk the certificates from the last to the first. At each, `stepExtract` on the
outcome that the certificate names on the permutation `O` and the trace `tr` returns the
certificate's fresh witnesses and a codeword for its old accumulator, which is the codeword the
certificate before it is read with. The result is the fresh witnesses of every certificate, in
the chain's order, and the codeword it ends with for `start`. Where `stepExtract` returns none
the witnesses are zero. -/
noncomputable def extractChain [DecidableEq F] [DecidableEq K]
    (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (O : Block F r c → Block F r c) (tr : List (PermQuery (Block F r c) × Block F r c)) :
    AccInstance Z.acc.Digest K m κ ν → List Z.Certificate → ((Fin ν → Bool) → K) →
      List (Fin Z.fresh.width → Fin k → F) × ((Fin ν → Bool) → K)
  | _, [], u => ([], u)
  | start, C :: Cs, u =>
    let rest := extractChain C₀ ec O tr C.new Cs u
    match stepExtract C₀ ec (Z.outcome O tr (C.statement start) C.new C.proof) rest.2 with
    | some found =>
      (found.1 :: rest.1, if h : 0 < l₂ then (found.2 ⟨0, h⟩).word else 0)
    | none => (0 :: rest.1, 0)

variable {Z}

/-- The fresh witnesses that the chain's extractor reads for each certificate, from the word of
the decider's witness. -/
noncomputable def CertChain.extract [DecidableEq F] [DecidableEq K] (L : Z.CertChain)
    (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (O : Block F r c → Block F r c) (tr : List (PermQuery (Block F r c) × Block F r c)) :
    List (Fin Z.fresh.width → Fin k → F) :=
  (Z.extractChain C₀ ec O tr L.start L.certs L.opening.witness.word).1

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
