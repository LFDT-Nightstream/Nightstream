import ProtogaLattice.Spec.IVC.Scheme.TwoSlotIdealAbstract
import ProtogaLattice.Spec.Accumulation.Hash.SpotDecider

/-!
# The direct close of variant R at the abstract level

Decision record: `paper/decisions/DR-044-direct-close.md`. Paper: ePrint 2023/1646, Section 6.3,
Construction 6.8, for the ideal final verifier, and ePrint 2025/753, Definition 10.2, for the
relaxed decider. Specification only.

The direct close is a final proof of variant R that carries no tail certificate, no accumulated
word and no lattice witness. It carries the last running instance, the public input and the
assignment of every step that no refresh step certified, and for each kind with a hash
accumulator that accumulator, its message and one opened path a position of the spot-check
decider. The final verifier opens the state hash and the pending and accumulator digests,
checks each uncertified step's circuit on its assignment, and runs the spot-check decider on
each accumulator. It runs no fold verifier and decides no lattice accumulator.

The step circuits, the state and the fold verifier are those of
`Spec.IVC.Scheme.TwoSlotIdealAbstract`. The ideal direct close is also given each kind's
exported certificates in full and checks every one on the permutation, as the ideal final
verifier of that module does.

The first part is generic in the certificates.

* `DirectClose`, `DirectCloseProof`, `DirectCloseClaim`, `DirectCloseClaim.statement`: **the
  final proof of the direct close** and a claim with it.
* `DirectClose.tail`, `DirectClose.Opens`, `DirectCloseClaim.Checks`: the steps of a kind that
  no refresh step certified, the openings of the pending and accumulator digests, and **the
  checks of the direct close that read no permutation**.
* `DirectClose.start`, `IdealScheme.directExtraction`: **the extractor**, the walk of
  `IdealScheme.walk` from the assignments in the clear.

The second part is for the compiled accumulation step.

* `CompiledStep.SpotOpening.witness`: the accumulator witness that a spot opening names.
* `directKindCheckM`, `directCheckM`: the calls of the ideal direct close.
* `DirectCloseIdealAccepts`: **the ideal direct close** on a permutation.
* `directExtractionOf`: **the extractor as a function of the trace and the claim alone.**
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] {c m κ k ν lam l₂ s t ρ : ℕ}
  {Z : CompiledStep F K c m κ k ν lam l₂ s t ρ} {D : SpotDecider F c}

/-- **The accumulator witness that a spot opening names**: its message with the message's
codeword. -/
def SpotOpening.witness (W : Z.SpotOpening D) : AccWitness K k ν :=
  ⟨Z.step.code.encode W.msg, W.msg⟩

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

namespace ProtogaLattice.Protocols.IVC

open ProtogaLattice.Protocols.TwoSlot

variable {T : Types} {I : IdealShape} {Open : CircuitKind → Type}

/-- **The final proof of the direct close**, apart from the running instance: for each kind the
public inputs of its pending steps with their assignments, in order; the public input and the
assignment of the last step; and for each kind the hash accumulator with what its decider
reads, if the kind has one. -/
structure DirectClose (I : IdealShape) (Open : CircuitKind → Type) where
  pending : CircuitKind → List (I.Pub × I.Wit)
  last : I.Pub × I.Wit
  acc : ∀ kind, Option (I.Acc kind × Open kind)

/-- The final proof of the direct close: the last running instance and `DirectClose`. It holds
no fresh instance and no fold proof. -/
structure DirectCloseProof (T : Types) (I : IdealShape) (Open : CircuitKind → Type) where
  running : T.Running
  close : DirectClose I Open

/-- What the direct close is asked: `steps` steps from `z0` reach `zn`, with a final proof,
none after `0` steps. -/
structure DirectCloseClaim (T : Types) (I : IdealShape) (Open : CircuitKind → Type) where
  steps : ℕ
  z0 : T.State
  zn : T.State
  proof : Option (DirectCloseProof T I Open)

/-- The statement of a claim of the direct close: its number of steps and its two states. -/
def DirectCloseClaim.statement (c : DirectCloseClaim T I Open) : Claim T Unit :=
  ⟨c.steps, c.z0, c.zn, none⟩

/-- **The steps of a kind that no refresh step certified**, with `prev` the kind of the last
step: the kind's pending steps, and the last step when it is of this kind. -/
def DirectClose.tail (f : DirectClose I Open) (prev kind : CircuitKind) :
    List (I.Pub × I.Wit) :=
  f.pending kind ++ if kind = prev then [f.last] else []

/-- **The openings of the direct close**, at the last running instance `U`: the public inputs
of each kind's pending steps open its pending digest, and a kind with an accumulator digest has
an accumulator with that digest. -/
structure DirectClose.Opens (R : IdealState T I) (U : T.Running) (f : DirectClose I Open) :
    Prop where
  pending : ∀ kind, chainDigest R.pendHash ((f.pending kind).map Prod.fst) = R.pend U kind
  acc : ∀ kind d, R.hacc U kind = some d →
    ∃ a W, f.acc kind = some (a, W) ∧ R.accHash kind a = d

/-- **The checks of the direct close that read no permutation**, for assignments `Sat`, a check
`top` of the last running instance and a limit on the step count. A claim with no proof is of
no step. A claim with a proof has a step, the last step's public input carries
`hash(vk, n, z_0, z_n, U_n)`, the running instance passes `top`, the digests open
(`DirectClose.Opens`), and every step of `DirectClose.tail` satisfies its kind's circuit at its
public input. No fold verifier runs. -/
def DirectCloseClaim.Checks (R : IdealState T I) (Sat : CircuitKind → I.Pub → I.Wit → Prop)
    (top : T.Running → Prop) (limit : ℕ) (c : DirectCloseClaim T I Open) : Prop :=
  c.steps < limit ∧
    match c.proof with
    | none => c.steps = 0 ∧ c.zn = c.z0
    | some p =>
      0 < c.steps ∧
        R.outOf p.close.last.1 = R.scheme.hash ⟨R.scheme.key, c.steps, c.z0, c.zn, p.running⟩ ∧
        top p.running ∧ p.close.Opens R p.running ∧
        ∀ kind, ∀ e ∈ p.close.tail (R.previous p.running) kind, Sat kind e.1 e.2

/-- **Where the extractor of the direct close starts**: each kind's uncertified steps with
their assignments, each kind's accumulator with the witness `word` that its opening names, and
the exported certificates `E`, all unread. -/
def DirectClose.start (word : ∀ kind, Open kind → I.Word kind) (f : DirectClose I Open)
    (prev : CircuitKind) (E : ∀ kind, List (I.Cert kind)) : IdealWalk I where
  queue := f.tail prev
  acc kind := (f.acc kind).map fun aW => (aW.1, word kind aW.2)
  exports := E

/-- **The extractor of the direct close**, given the extractor `ext` of one certificate:
nothing after `0` steps, and otherwise the walk of `IdealScheme.walk` from step `n` at `z_n`
and `U_n` from `DirectClose.start`. It reads the last steps' witnesses off the final proof and
calls `ext` on the certificates `E`. -/
def IdealScheme.directExtraction [DecidableEq I.Pub] [DecidableEq I.PendDigest]
    [DecidableEq I.AccDigest] [DecidableEq I.ExpDigest] [∀ kind, DecidableEq (I.Acc kind)]
    (R : IdealScheme T I)
    (ext : ∀ kind, I.Cert kind → I.Word kind → List I.Wit × I.Word kind)
    (word : ∀ kind, Open kind → I.Word kind) (c : DirectCloseClaim T I Open)
    (E : ∀ kind, List (I.Cert kind)) : IdealExtraction T I :=
  match c.proof with
  | none => .history []
  | some p =>
    R.walk ext c.steps c.z0 c.zn p.running (p.close.start word (R.previous p.running) E) []

/-! ## The direct close on the compiled accumulation step -/

open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.Code
  ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Zs : CircuitKind → CompiledStep F K c m κ k ν lam l₂ s t ρ)
  (Ds : CircuitKind → SpotDecider F c)

/-- What the direct close reads for a kind's accumulator: a spot opening of that kind's
compiled step. -/
abbrev SpotOpenings (kind : CircuitKind) : Type :=
  (Zs kind).SpotOpening (Ds kind)

variable {Zs Ds} {PD AD ED : Type} {hl : 0 < l₂}

section Verifier

variable [DecidableEq F] [DecidableEq K]

/-- The calls of the ideal direct close for one kind: the compiled verifier on each exported
certificate in turn, and the spot-check decider on the kind's accumulator if there is one. -/
noncomputable def directKindCheckM (kind : CircuitKind) (E : List (Zs kind).Entry)
    (acc : Option (AccInstance (Zs kind).acc.Digest K m κ ν × SpotOpenings Zs Ds kind)) :
    BlockComp F r c Bool :=
  ((Zs kind).verifyAll E).bind fun b =>
    (match acc with
      | some aW => (Zs kind).spotDecideM (Ds kind) aW.1 aW.2
      | none => .pure true).bind fun d => .pure (b && d)

/-- **The calls of the ideal direct close** on a claim with each kind's exported certificates:
none for a claim with no proof; otherwise, for each kind, the compiled verifier on each of at
most `bound kind` certificates and one spot-check decider. More certificates of a kind than its
bound are rejected before any call. -/
noncomputable def directCheckM (bound : CircuitKind → ℕ)
    (claim : DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry)) : BlockComp F r c Bool :=
  match claim.1.proof with
  | none => .pure true
  | some p =>
    if (claim.2 .light).length ≤ bound .light ∧ (claim.2 .refresh).length ≤ bound .refresh then
      (directKindCheckM .light (claim.2 .light) (p.close.acc .light)).bind fun b =>
        (directKindCheckM .refresh (claim.2 .refresh) (p.close.acc .refresh)).bind fun b' =>
          .pure (b && b')
    else .pure false

/-- **The ideal direct close**, on the permutation `O`: the checks of
`DirectCloseClaim.Checks` with the step circuits' systems for the assignments, the statements
of each kind's exported certificates open that kind's export digest in the last running
instance, the compiled verifier accepts each of at most `bound kind` of them, and the
spot-check decider accepts each kind's accumulator. It reads no tail certificate, no
accumulated word and no lattice witness, and it runs no fold verifier. -/
def DirectCloseIdealAccepts (R : IdealState T (idealShape Zs PD AD ED hl))
    (top : T.Running → Prop) (O : Block F r c → Block F r c) (bound : CircuitKind → ℕ)
    (limit : ℕ)
    (claim : DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry)) : Prop :=
  claim.1.Checks R (fun kind x w => (Zs kind).step.system.Sat x w) top limit ∧
    (∀ p, claim.1.proof = some p → ∀ kind,
      chainDigest (R.expHash kind) ((claim.2 kind).map (R.stmt kind)) = R.exp p.running kind) ∧
    (directCheckM bound claim).run O = true

variable [DecidableEq PD] [DecidableEq AD] [DecidableEq ED]

/-- **The extractor of the direct close as a function of the trace and the claim alone**: the
walk of `IdealScheme.directExtraction` with `idealExtract` on the trace for each certificate
and the witness that each spot opening names. It reads no permutation, makes no query and
reruns no prover. -/
def directExtractionOf (R : IdealScheme T (idealShape Zs PD AD ED hl))
    (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (tr : List (PermQuery (Block F r c) × Block F r c))
    (claim : DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry)) : IdealExtraction T (idealShape Zs PD AD ED hl) :=
  R.directExtraction (idealExtract hl C₀ ec tr) (fun _ W => W.witness) claim.1 claim.2

end Verifier

end ProtogaLattice.Protocols.IVC
