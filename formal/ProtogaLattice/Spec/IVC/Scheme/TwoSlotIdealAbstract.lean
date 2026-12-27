import ProtogaLattice.Spec.IVC.Scheme.TwoSlotCertificateRange

/-!
# The ideal scheme of variant R at the abstract level, with the minimal final verifier

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". Paper: ePrint 2023/1646, Section 6.3, Construction 6.8, specialised to a
path: the step predicate carries what the accumulation verifier would read, and the final
verifier checks it against the oracle. Specification only.

In variant R the state carries, for each circuit kind, a digest of the public inputs of that
kind's steps no certificate holds yet, and a digest of that kind's hash accumulator. A refresh
step certifies the pending public inputs on the accumulator. It exports the certificate's
statement and nothing else of it: the pending digest it certifies, the digest of the accumulator
it folds and the digest of the accumulator it writes (`ExportStmt`). The export digest of the
certificate's kind, which the state carries, takes that statement. The export digests move in
the same way whether or not the refresh circuit runs the certificate's verifier, so a scheme
whose circuit does and the ideal scheme, whose circuit does not, have one state. In the ideal
scheme the final proof supplies each kind's certificates in full, the final verifier checks that
their statements open the kind's export digest, and it checks every one of them on the
permutation. One export digest for each kind makes the kind of an exported certificate known
from the digest that holds its statement, so each kind's certificates are counted against that
kind's bound alone.

No digest of the state holds a certificate's proof, its fresh root or an old accumulator past
the first. None has to: the extractor reads the certificate that the final proof supplies, which
the final verifier has checked, and uses of it only its statement, its public inputs and its two
accumulators. Two different certificates with one statement do no harm, since the final proof
lists one of them and the other is never read.

The final verifier here is the minimal one. It opens the export digests and checks each supplied
certificate by itself. It does not compare two certificates: that a certificate folds the
accumulator the one before it wrote, and that its public inputs are the pending ones, is checked
by the step circuits alone, through the three digests.

The first part is generic in the certificates.

* `chainDigest`, `chainTop`: the digest of a list by a chain of hashes, the empty list hashing
  `none`, and the hash input that gives the digest of a list.
* `ExportStmt`, `IdealShape`, `IdealShape.Stmt`: the statement a refresh step exports, and the
  types of public inputs, step witnesses, digests, accumulators, their witnesses and
  certificates, with a certificate's public inputs, old and new accumulator.
* `IdealState`, `IdealState.stmt`: **the state that the deployed and the ideal scheme share**: a
  scheme of Construction 2 with the three hashes, where a running instance holds the digests
  and the kind of the last circuit, and how a fresh instance gives its public input; and the
  statement of a certificate.
* `IdealState.Appends`, `IdealState.Refreshes`: **what a step binds**: a light step appends the
  folded instance's public input to the pending digest of that instance's kind; a refresh step
  exports a statement whose pending digest is that appended digest and whose old digest is the
  accumulator digest when there is one, clears the pending digest, writes the statement's new
  digest as the accumulator digest and appends the statement to the export digest of its kind.
* `IdealScheme`, `IdealScheme.Binds`: the state with how a public input and a witness of a step
  circuit read as the augmented function's input and output and as the statement a refresh step
  exports, and what the step circuit of a kind binds.
* `IdealFinal`, `IdealFinal.checked`, `IdealState.tailInputs`, `IdealFinal.Opens`: the part of
  the final proof for the certificates, the certificates of a kind that the final verifier
  checks, and the checks of the final verifier that read no permutation: the statements of each
  kind's exports open its export digest; each kind's pending list opens its pending digest; a
  kind with pending
  public inputs, the last fresh instance's included, has a tail certificate that holds them, on
  an old accumulator with the kind's accumulator digest; and the accumulator that the decider
  reads is the tail certificate's new one, or an opening of the kind's accumulator digest.
* `IdealWalk`, `IdealExtraction`, `IdealExtraction.Valid`: where the extractor is, and its
  result: the witnesses of a run on the schedule, or two different inputs with one hash, for the
  state hash or one of the three digests.
* `IdealScheme.back`, `IdealScheme.walk`, `IdealScheme.start`, `IdealScheme.extraction`: **the
  extractor**, from the last step down. It reads the witness of step `i` from the pending
  queue of that step's kind. A refresh step's witness exports a statement; the last unread
  certificate of the kind has that statement, and its extractor fills the queue of the kind it
  certifies and gives the witness of that kind's accumulator before it.

The second part is for the compiled accumulation step.

* `CompiledStep.Entry`, `idealShape`: a certificate is a statement,
  a new accumulator and a proof of the compiled step of its kind.
* `idealExtract`: the extractor of one certificate, `stepExtract` on the outcome the certificate
  names with every call of the permutation answered from the trace.
* `kindCheckM`, `idealCheckM`, `idealFinal`, `idealClaimCheckM`: the calls of the final
  verifier: for each kind the compiled verifier on every exported certificate and the tail
  certificate, and one decider.
* `IdealAccepts`: **the minimal final verifier of the ideal scheme** on a permutation, with a
  bound on each kind's exports and a limit on the step count.
* `idealExtractionOf`: **the extractor as a function of the trace and the claim alone.**
-/

namespace ProtogaLattice.Protocols.HashAccumulation

deriving instance DecidableEq for Claim
deriving instance DecidableEq for AccInstance

end ProtogaLattice.Protocols.HashAccumulation

namespace ProtogaLattice.Protocols.IVC

open ProtogaLattice.Protocols.TwoSlot

section Chain

variable {D α : Type}

/-- The digest of a list by a chain of hashes: the empty list has the hash of `none`, and a list
with `x` appended has the hash of the digest before and `x`. -/
def chainDigest (h : Option (D × α) → D) (l : List α) : D :=
  l.foldl (fun d x => h (some (d, x))) (h none)

/-- The hash input that gives the digest of a list: `none` for the empty list, and otherwise the
digest of the list without its last element, with that element. -/
def chainTop (h : Option (D × α) → D) (l : List α) : Option (D × α) :=
  l.getLast?.map fun x => (chainDigest h l.dropLast, x)

end Chain

/-- **What a refresh step exports of the certificate it certifies**: the pending digest that the
certificate's public inputs open, the digest of the accumulator it folds and the digest of the
accumulator it writes. -/
structure ExportStmt (PD AD : Type) where
  pend : PD
  old : AD
  new : AD
  deriving DecidableEq

/-- The types of the ideal scheme's certificates: public inputs and witnesses of a step circuit,
the three digests, and for each circuit kind the accumulators, their witnesses and the
certificates, with the public inputs a certificate accumulates, the accumulator it folds and
the accumulator it writes. -/
structure IdealShape where
  Pub : Type
  Wit : Type
  PendDigest : Type
  AccDigest : Type
  ExpDigest : Type
  Acc : CircuitKind → Type
  Word : CircuitKind → Type
  Cert : CircuitKind → Type
  inputs : ∀ kind, Cert kind → List Pub
  old : ∀ kind, Cert kind → Acc kind
  new : ∀ kind, Cert kind → Acc kind

/-- The statements that the refresh steps export, on the shape's digests. -/
abbrev IdealShape.Stmt (I : IdealShape) : Type :=
  ExportStmt I.PendDigest I.AccDigest

variable {T : Types} {I : IdealShape}

/-- **The state of variant R**, over a scheme of Construction 2, which the deployed and the
ideal scheme share. `pendHash`, `accHash` and `expHash` hash the pending chain, an accumulator
of a kind and the chain of a kind's exported statements. A running instance holds each kind's
pending digest `pend`, each kind's accumulator digest `hacc` when that kind has an accumulator,
each kind's export digest `exp`, and the kind `previous` of the circuit that made the fresh
instance it is next to fold. A fresh instance gives its public input `pub`, whose output state
`outOf` is what the instance carries. A running instance also holds the schedule `schedule`,
whose `previous` is that kind and which the scheme's default starts at `base`; `kindValid` says
which witnesses a step of each kind takes, and `cap` is the cap on a slot's depth. -/
structure IdealState (T : Types) (I : IdealShape) where
  scheme : Scheme T
  cap : ℕ
  schedule : T.Running → Schedule
  kindValid : CircuitKind → T.State → T.Witness → Prop
  pendHash : Option (I.PendDigest × I.Pub) → I.PendDigest
  accHash : ∀ kind, I.Acc kind → I.AccDigest
  expHash : CircuitKind → Option (I.ExpDigest × I.Stmt) → I.ExpDigest
  pend : T.Running → CircuitKind → I.PendDigest
  hacc : T.Running → CircuitKind → Option I.AccDigest
  exp : T.Running → CircuitKind → I.ExpDigest
  previous : T.Running → CircuitKind
  pub : T.Fresh → I.Pub
  outOf : I.Pub → T.Digest
  out_pub : ∀ u, scheme.out u = outOf (pub u)
  previous_schedule : ∀ U, previous U = (schedule U).previous
  schedule_default : schedule scheme.default = base

namespace IdealState

variable (R : IdealState T I)

/-- **A run on the schedule** of the state: each step's witness is valid for the kind of the
circuit that runs it, with `s` the schedule that the first step writes
(`TwoSlot.ScheduledRun`). -/
def ScheduledRun : Schedule → T.State → List T.Witness → Prop :=
  TwoSlot.ScheduledRun R.cap R.kindValid R.scheme.step

/-- **The statement of a certificate**: the digest of its public inputs' chain, the digest of
the accumulator it folds and the digest of the accumulator it writes. It reads neither the
certificate's proof, nor its fresh root, nor an old accumulator past the first. -/
def stmt (kind : CircuitKind) (C : I.Cert kind) : I.Stmt :=
  ⟨chainDigest R.pendHash (I.inputs kind C), R.accHash kind (I.old kind C),
    R.accHash kind (I.new kind C)⟩

/-- **What a light step binds**, from the running instance `U` and the fresh instance `u` it
folds to the running instance `U'`: the pending digest of the kind of `u` takes the public
input of `u`, and nothing else changes. -/
def Appends (U U' : T.Running) (u : T.Fresh) : Prop :=
  R.pend U' = Function.update (R.pend U) (R.previous U)
      (R.pendHash (some (R.pend U (R.previous U), R.pub u))) ∧
    R.hacc U' = R.hacc U ∧ R.exp U' = R.exp U

/-- **What a refresh step binds**, from `U` and `u` to `U'`, with the statement `S` it exports
for the kind `k` of `u`. The statement's pending digest is the pending digest of `k` with the
public input of `u` appended. If `k` has an accumulator digest, it is the statement's old
digest; with none the old digest is free. In `U'` the pending digest of `k` is the empty list's,
the accumulator digest of `k` is the statement's new digest, and the export digest of `k` takes
the statement. Nothing else changes: the other kind's export digest is the one before. The step
binds no certificate: whether the circuit has checked one with this statement is not part of
the state's move. -/
def Refreshes (U U' : T.Running) (u : T.Fresh) (S : I.Stmt) : Prop :=
  S.pend = R.pendHash (some (R.pend U (R.previous U), R.pub u)) ∧
    R.pend U' = Function.update (R.pend U) (R.previous U) (R.pendHash none) ∧
    (∀ d, R.hacc U (R.previous U) = some d → S.old = d) ∧
    R.hacc U' = Function.update (R.hacc U) (R.previous U) (some S.new) ∧
    R.exp U' = Function.update (R.exp U) (R.previous U)
      (R.expHash (R.previous U) (some (R.exp U (R.previous U), S)))

end IdealState

/-- **The ideal scheme of variant R**: the state with the reading of a step circuit. `read kind
x w` reads the public input `x` and the witness `w` of the circuit of `kind` as the augmented
function's input and output, and `exported x w` reads the statement that a refresh circuit
exports. The witness holds no certificate. -/
structure IdealScheme (T : Types) (I : IdealShape) extends IdealState T I where
  read : CircuitKind → I.Pub → I.Wit → Input T × Output T
  exported : I.Pub → I.Wit → I.Stmt

namespace IdealScheme

variable (R : IdealScheme T I)

/-- **What the step circuit of a kind binds** at a public input `x` and a witness `w`: the
reading satisfies the augmented transition, the output state of `x` is the reading's output,
and past the base step the running instances are related by `Appends` for the light circuit and
by `Refreshes` with the exported statement for the refresh circuit. The reading's witness is
valid for the circuit's kind, and past the base step the schedule advances. -/
def Binds (kind : CircuitKind) (x : I.Pub) (w : I.Wit) : Prop :=
  R.scheme.Transition (R.read kind x w).1 (R.read kind x w).2 ∧
    R.outOf x = (R.read kind x w).2.x ∧
    (0 < (R.read kind x w).1.iteration →
      match kind with
      | .light => R.Appends (R.read kind x w).1.running (R.read kind x w).2.runningNext
          (R.read kind x w).1.fresh
      | .refresh => R.Refreshes (R.read kind x w).1.running (R.read kind x w).2.runningNext
          (R.read kind x w).1.fresh (R.exported x w)) ∧
    R.kindValid kind (R.read kind x w).1.zi (R.read kind x w).1.witness ∧
    (0 < (R.read kind x w).1.iteration →
      R.schedule (R.read kind x w).2.runningNext =
        (R.schedule (R.read kind x w).1.running).advance R.cap)

end IdealScheme

/-- The part of the final proof for the certificates: each kind's exported certificates in
order, each kind's pending public inputs, each kind's tail certificate if it has one, and the
accumulator that each kind's decider reads with its witness, if any. -/
structure IdealFinal (I : IdealShape) where
  exports : ∀ kind, List (I.Cert kind)
  pending : CircuitKind → List I.Pub
  tail : ∀ kind, Option (I.Cert kind)
  last : ∀ kind, Option (I.Acc kind × I.Word kind)

/-- The certificates of a kind that the final verifier checks: the exported ones in order, then
the tail certificate if there is one. -/
def IdealFinal.checked (f : IdealFinal I) (kind : CircuitKind) : List (I.Cert kind) :=
  f.exports kind ++ (f.tail kind).toList

/-- The public inputs of a kind that no exported certificate holds at the end of a run: the
pending ones, and for the kind of the last fresh instance `u`, its public input. -/
def IdealState.tailInputs [DecidableEq CircuitKind] (R : IdealState T I) (U : T.Running)
    (u : T.Fresh) (f : IdealFinal I) (kind : CircuitKind) : List I.Pub :=
  f.pending kind ++ if kind = R.previous U then [R.pub u] else []

/-- **The checks of the minimal final verifier that read no permutation**, at the last running
instance `U` and the last fresh instance `u`. The statements of each kind's exports open its
export digest. Each kind's pending list opens its pending digest. A kind with a tail certificate has every public
input of `tailInputs` among the certificate's, the certificate's old accumulator has the kind's
accumulator digest when there is one, and the decider reads the certificate's new accumulator.
A kind with no tail certificate has no public input in `tailInputs`, and when it has an
accumulator digest the decider reads an accumulator with that digest. No check compares two
exported certificates. -/
structure IdealFinal.Opens (R : IdealState T I) (U : T.Running) (u : T.Fresh)
    (f : IdealFinal I) : Prop where
  exports : ∀ kind,
    chainDigest (R.expHash kind) ((f.exports kind).map (R.stmt kind)) = R.exp U kind
  pending : ∀ kind, chainDigest R.pendHash (f.pending kind) = R.pend U kind
  tail : ∀ kind C, f.tail kind = some C →
    (∀ x ∈ R.tailInputs U u f kind, x ∈ I.inputs kind C) ∧
      (∀ d, R.hacc U kind = some d → R.accHash kind (I.old kind C) = d) ∧
      ∃ W, f.last kind = some (I.new kind C, W)
  bare : ∀ kind, f.tail kind = none → R.tailInputs U u f kind = [] ∧
    ∀ d, R.hacc U kind = some d → ∃ a W, f.last kind = some (a, W) ∧ R.accHash kind a = d

/-- Where the extractor is: for each kind the public inputs not yet read with their witnesses,
the last one being the next step's when the kind is that step's; for each kind an accumulator
with a witness; and for each kind the exported certificates not yet read. -/
structure IdealWalk (I : IdealShape) where
  queue : CircuitKind → List (I.Pub × I.Wit)
  acc : ∀ kind, Option (I.Acc kind × I.Word kind)
  exports : ∀ kind, List (I.Cert kind)

/-- The extractor's result: the application's witnesses, two inputs of the state hash, of the
pending hash, of the accumulator hash of a kind or of the export hash of a kind, or nothing. -/
inductive IdealExtraction (T : Types) (I : IdealShape)
  | history (ws : List T.Witness)
  | state (a b : HashInput T)
  | pending (a b : Option (I.PendDigest × I.Pub))
  | accumulator (kind : CircuitKind) (a b : I.Acc kind)
  | exported (kind : CircuitKind) (a b : Option (I.ExpDigest × I.Stmt))
  | stuck

/-- A result is valid for a claim with the state collisions `Col` when it is the witnesses of a
run on the schedule of the claim's length from `z_0` to `z_n`, two hash inputs that `Col` relates, or two
different inputs with one hash for the pending hash, the accumulator hash of a kind or the
export hash of a kind. `stuck` is not valid. -/
def IdealExtraction.Valid {P : Type} (R : IdealState T I)
    (Col : HashInput T → HashInput T → Prop) (c : Claim T P) : IdealExtraction T I → Prop
  | .history ws =>
    ws.length = c.steps ∧ R.ScheduledRun base c.z0 ws ∧ ws.foldl R.scheme.step c.z0 = c.zn
  | .state a b => Col a b
  | .pending a b => a ≠ b ∧ R.pendHash a = R.pendHash b
  | .accumulator kind a b => a ≠ b ∧ R.accHash kind a = R.accHash kind b
  | .exported kind a b => a ≠ b ∧ R.expHash kind a = R.expHash kind b
  | .stuck => False

namespace IdealScheme

variable [DecidableEq I.Pub] [DecidableEq I.PendDigest] [DecidableEq I.AccDigest]
  [DecidableEq I.ExpDigest] [∀ kind, DecidableEq (I.Acc kind)] (R : IdealScheme T I)
  (ext : ∀ kind, I.Cert kind → I.Word kind → List I.Wit × I.Word kind)

/-- **One step of the extractor below a step past the base**, at the public input `x` and the
witness `w` of a step of `kind`, on the extractor's position with that step's entry removed.
With `k` the kind of the instance the step folded, the pending queue of `k` must end in that
instance's public input on the pending digest before the step. After a light step the queue
has to do so as it is. After a refresh step the statements of the unread exports of `k` must end
in the statement the step exports, on the export digest of `k` before it; the queue of `k` must
be empty and the accumulator of `k` must be the new one of the last unread export `C`; then the
extractor `ext` of `C` gives the queue of `k` and the witness of the old accumulator of `C`. A
hash input that is not the expected one ends the extraction with the two inputs. -/
def back (kind : CircuitKind) (x : I.Pub) (w : I.Wit) (s : IdealWalk I) :
    IdealExtraction T I ⊕ IdealWalk I :=
  let U := (R.read kind x w).1.running
  let k := R.previous U
  let top : Option (I.PendDigest × I.Pub) := some (R.pend U k, R.pub (R.read kind x w).1.fresh)
  match kind with
  | .light =>
    if chainTop R.pendHash ((s.queue k).map Prod.fst) = top then .inr s
    else .inl (.pending (chainTop R.pendHash ((s.queue k).map Prod.fst)) top)
  | .refresh =>
    if chainTop (R.expHash k) ((s.exports k).map (R.stmt k)) =
        some (R.exp U k, R.exported x w) then
      if chainTop R.pendHash ((s.queue k).map Prod.fst) = none then
        match (s.exports k).getLast?, s.acc k with
        | some C, some (a, W) =>
          if a = I.new k C then
            if chainTop R.pendHash (((I.inputs k C).zip (ext k C W).1).map Prod.fst) = top then
              .inr ⟨Function.update s.queue k ((I.inputs k C).zip (ext k C W).1),
                Function.update s.acc k (some (I.old k C, (ext k C W).2)),
                Function.update s.exports k (s.exports k).dropLast⟩
            else .inl (.pending
              (chainTop R.pendHash (((I.inputs k C).zip (ext k C W).1).map Prod.fst)) top)
          else .inl (.accumulator k a (I.new k C))
        | _, _ => .inl .stuck
      else .inl (.pending (chainTop R.pendHash ((s.queue k).map Prod.fst)) none)
    else .inl (.exported k (chainTop (R.expHash k) ((s.exports k).map (R.stmt k)))
      (some (R.exp U k, R.exported x w)))

/-- **The extractor's walk** from step `i` down, with `ws` the witnesses `ω_i, …, ω_{n−1}`
found so far, the claimed state `zi` and the running instance `U` at step `i`. The step's
entry is the last of the pending queue of the kind `previous U`, and its reading's output
preimage must be `(vk, i, z_0, z_i, U)`: if not, the two preimages end the walk. The first
step ends it with the witnesses. Below any other step the position moves by `back`. -/
def walk : ℕ → T.State → T.State → T.Running → IdealWalk I → List T.Witness →
    IdealExtraction T I
  | 0, _, _, _, _, ws => .history ws
  | i + 1, z0, zi, U, s, ws =>
    match (s.queue (R.previous U)).getLast? with
    | none => .stuck
    | some (x, w) =>
      haveI := R.scheme.decEq
      if (R.read (R.previous U) x w).1.next (R.read (R.previous U) x w).2 =
          ⟨R.scheme.key, i + 1, z0, zi, U⟩ then
        if i = 0 then .history ((R.read (R.previous U) x w).1.witness :: ws)
        else
          match R.back ext (R.previous U) x w
            ⟨Function.update s.queue (R.previous U) (s.queue (R.previous U)).dropLast, s.acc,
              s.exports⟩ with
          | .inl e => e
          | .inr s' => walk i z0 (R.read (R.previous U) x w).1.zi
              (R.read (R.previous U) x w).1.running s'
              ((R.read (R.previous U) x w).1.witness :: ws)
      else .state ⟨R.scheme.key, i + 1, z0, zi, U⟩
        ((R.read (R.previous U) x w).1.next (R.read (R.previous U) x w).2)

/-- **Where the extractor starts**, at the last running instance `U` and fresh instance `u`:
all exports unread; for a kind with a tail certificate and a decider's witness, the public
inputs of `tailInputs` with the witnesses that the certificate's extractor gives them, and the
certificate's old accumulator with its witness; for a kind with no tail certificate, no public
input and the accumulator the decider reads. -/
def start (U : T.Running) (u : T.Fresh) (f : IdealFinal I) : IdealWalk I where
  queue kind :=
    match f.tail kind, f.last kind with
    | some C, some (_, W) =>
      (R.tailInputs U u f kind).filterMap fun x =>
        ((I.inputs kind C).zip (ext kind C W).1).find? fun e => e.1 = x
    | _, _ => []
  acc kind :=
    match f.tail kind, f.last kind with
    | some C, some (_, W) => some (I.old kind C, (ext kind C W).2)
    | some _, none => none
    | none, l => l
  exports := f.exports

/-- **The extractor of the ideal scheme**, given the extractor `ext` of one certificate:
nothing after `0` steps, and otherwise the walk from step `n` at `z_n` and `U_n` from `start`.
It reads the claim and calls `ext` on certificates of the final proof. -/
def extraction {P : Type} (c : Claim T (P × IdealFinal I)) : IdealExtraction T I :=
  match c.proof with
  | none => .history []
  | some p =>
    R.walk ext c.steps c.z0 c.zn p.running (R.start ext p.running p.fresh p.decider.2) []

end IdealScheme

/-! ## The ideal scheme on the compiled accumulation step -/

open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.Code
  ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}

/-- A certificate of a compiled step as its verifier reads it: the statement, the new
accumulator and the proof. -/
abbrev _root_.ProtogaLattice.Protocols.HashAccumulation.CompiledStep.Entry
    (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ) : Type :=
  Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof

variable (Zs : CircuitKind → CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- **The certificates of the ideal scheme on compiled steps**, with digests of the types `PD`,
`AD` and `ED` and at least one old place: a public input is a step circuit's, a witness is its
assignment, an accumulator of a kind is an instance of that kind's compiled step with an
accumulator witness, and a certificate is a statement, a new accumulator and a proof. Its old
accumulator is the statement's first. -/
abbrev idealShape (PD AD ED : Type) (hl : 0 < l₂) : IdealShape where
  Pub := Fin κ → F
  Wit := Fin k → F
  PendDigest := PD
  AccDigest := AD
  ExpDigest := ED
  Acc kind := AccInstance (Zs kind).acc.Digest K m κ ν
  Word _ := AccWitness K k ν
  Cert kind := (Zs kind).Entry
  inputs _ C := List.ofFn C.1.xs
  old _ C := C.1.olds ⟨0, hl⟩
  new _ C := C.2.1

variable {Zs} {PD AD ED : Type} {hl : 0 < l₂}

section Extractor

variable [DecidableEq F] [DecidableEq K]

/-- **The extractor of one certificate, a function of the trace.** `stepExtract` on the outcome
that the certificate names, with the challenges that the trace's answers give its transcript,
from the word of the new accumulator's witness: the fresh witnesses in order and the witness of
the first old accumulator. Where `stepExtract` returns none, no witness and the given one. -/
def idealExtract (hl : 0 < l₂) (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (tr : List (PermQuery (Block F r c) × Block F r c)) (kind : CircuitKind)
    (C : (Zs kind).Entry) (W : AccWitness K k ν) : List (Fin k → F) × AccWitness K k ν :=
  match stepExtract C₀ (Zs kind).coords ec
      ((Zs kind).outcome (traceAnswer tr) tr C.1 C.2.1 C.2.2) W.word with
  | some found => (List.ofFn found.1, found.2 ⟨0, hl⟩)
  | none => ([], W)

/-- The calls of the final verifier for one kind: the compiled verifier on each certificate of
`IdealFinal.checked` in turn, every one of which it runs, and the decider on the accumulator it
reads if there is one. -/
noncomputable def kindCheckM (f : IdealFinal (idealShape Zs PD AD ED hl))
    (kind : CircuitKind) : BlockComp F r c Bool :=
  ((Zs kind).verifyAll (f.checked kind)).bind fun b =>
    (match f.last kind with
      | some aW => (Zs kind).decideM aW.1 aW.2
      | none => .pure true).bind fun d => .pure (b && d)

/-- **The calls of the minimal final verifier**: for each kind, at most `bound kind` exported
certificates and the tail certificate, each checked by the compiled verifier of the kind, and
the decider. More exports of a kind than its bound are rejected before any call. -/
noncomputable def idealCheckM (bound : CircuitKind → ℕ)
    (f : IdealFinal (idealShape Zs PD AD ED hl)) : BlockComp F r c Bool :=
  if (f.exports .light).length ≤ bound .light ∧
      (f.exports .refresh).length ≤ bound .refresh then
    (kindCheckM f .light).bind fun b =>
      (kindCheckM f .refresh).bind fun b' => .pure (b && b')
  else .pure false

end Extractor

variable {P : Type}

/-- The certificate part of a claim's final proof, and for a claim with no proof the empty one,
on which the final verifier makes no call. -/
def idealFinal (claim : Claim T (P × IdealFinal (idealShape Zs PD AD ED hl))) :
    IdealFinal (idealShape Zs PD AD ED hl) :=
  match claim.proof with
  | none => ⟨fun _ => [], fun _ => [], fun _ => none, fun _ => none⟩
  | some p => p.decider.2

section Verifier

variable [DecidableEq F] [DecidableEq K]

/-- The calls of the minimal final verifier on a claim. -/
noncomputable def idealClaimCheckM (bound : CircuitKind → ℕ)
    (claim : Claim T (P × IdealFinal (idealShape Zs PD AD ED hl))) : BlockComp F r c Bool :=
  idealCheckM bound (idealFinal claim)

/-- **The minimal final verifier of the ideal scheme of variant R**, on the permutation `O`:
the verifier of Construction 2 with the decider `decide` on the first part of the final proof,
for each kind the compiled verifier on each of at most `bound kind` exported certificates and
on the tail certificate and one decider, the openings of the digests of the last running
instance (`IdealFinal.Opens`), and a step count below `limit`. It compares no two exported
certificates. A scheme whose state hash reads the step count as an element of `ℤ_q` takes
`limit = q`: without the last check a claim of `n + q` steps carries the hash of a claim of
`n`. -/
def IdealAccepts (R : IdealState T (idealShape Zs PD AD ED hl))
    (decide : ℕ → T.Running → P → Prop) (O : Block F r c → Block F r c)
    (bound : CircuitKind → ℕ) (limit : ℕ)
    (claim : Claim T (P × IdealFinal (idealShape Zs PD AD ED hl))) : Prop :=
  R.scheme.Accepts (fun n U p => decide n U p.1) claim ∧
    (idealClaimCheckM bound claim).run O = true ∧
    (∀ p, claim.proof = some p → p.decider.2.Opens R p.running p.fresh) ∧
    claim.steps < limit

variable [DecidableEq PD] [DecidableEq AD] [DecidableEq ED]

/-- **The extractor of the ideal scheme as a function of the trace and the claim alone**: the
walk of `IdealScheme.extraction` with `idealExtract` on the trace for each certificate. It
reads no permutation, makes no query and reruns no prover. -/
def idealExtractionOf (R : IdealScheme T (idealShape Zs PD AD ED hl))
    (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (tr : List (PermQuery (Block F r c) × Block F r c))
    (claim : Claim T (P × IdealFinal (idealShape Zs PD AD ED hl))) :
    IdealExtraction T (idealShape Zs PD AD ED hl) :=
  R.extraction (idealExtract hl C₀ ec tr) claim

end Verifier

end ProtogaLattice.Protocols.IVC
