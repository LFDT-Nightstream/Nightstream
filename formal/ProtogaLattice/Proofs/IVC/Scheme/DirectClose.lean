import ProtogaLattice.Spec.IVC.Scheme.DirectClose
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotIdealAbstract
import ProtogaLattice.Proofs.Accumulation.Hash.SpotDecider.Sound

/-!
# Knowledge soundness of the ideal direct close at the abstract level

Decision record: `paper/decisions/DR-044-direct-close.md`. Paper: ePrint 2023/1646, Section 6.3,
Theorem 6.5, for the walk, and Chiesa and Orrù, ePrint 2025/536, Theorem 6.2, for the shape of
the spot-check decider's bound.

The extractor of the direct close is the walk of `IdealScheme.walk` from another start. The
steps that no refresh step certified come with their assignments in the clear, so the walk
reads them off the final proof. A certified step's assignment comes from the certificate of a
later refresh step, as in `Proofs.IVC.Scheme.TwoSlotIdealAbstract`. The witness of the last
accumulator of a kind is the codeword of the message that the spot-check decider read. Off the
decider's bad event that codeword is within the radius of the word read under the accumulator's
root from the trace of the adversary followed by the verifier's calls, and the accumulator's
claim holds of it (`CompiledStep.near_of_spotDecideM`). That is `CompiledStep.AccNear`, the
hypothesis on the new accumulator in `Extracts`, so the chain goes on as it does from the full
decider.

* `IdealScheme.directStart_inv`, `IdealScheme.directExtraction_valid`: **the extraction of a
  claim that the direct close accepts is valid**, for any certificates.
* `run_directKindCheckM`, `run_directCheckM`, the `mem_trace` lemmas, `directKindCalls`,
  `directCalls`, `queryBound_directCheckM`: the result and the calls of the ideal direct close.
* `directExports`: the certificates of a kind that the ideal direct close checks.
* `direct_good_of_not_bad`: off both kinds' bad events every exported certificate is good and
  each spot opening's witness is near its accumulator.
* `directExtractionOf_valid`: off those events the extraction of an accepted claim is valid.
* `directError`, `directError_eq`, `directClose_knowledgeSound_trace`: **knowledge soundness of
  the ideal direct close**, with each kind's step error once and each kind's spot-check error
  once.
-/

namespace ProtogaLattice.Protocols.IVC

open ProtogaLattice.Protocols.TwoSlot

variable {T : Types} {I : IdealShape} {Open : CircuitKind → Type}

namespace IdealScheme

variable [DecidableEq I.Pub] [DecidableEq I.PendDigest] [DecidableEq I.AccDigest]
  [DecidableEq I.ExpDigest] [∀ kind, DecidableEq (I.Acc kind)] (R : IdealScheme T I)
  {ext : ∀ kind, I.Cert kind → I.Word kind → List I.Wit × I.Word kind}
  {Sat : CircuitKind → I.Pub → I.Wit → Prop}
  {Rel : ∀ kind, I.Acc kind → I.Word kind → Prop} {Good : ∀ kind, I.Cert kind → Prop}
  {word : ∀ kind, Open kind → I.Word kind}

omit [DecidableEq I.Pub] [DecidableEq I.PendDigest] [DecidableEq I.AccDigest]
  [DecidableEq I.ExpDigest] [∀ kind, DecidableEq (I.Acc kind)] in
/-- **The walk of the direct close starts with what it has to know.** At a final proof whose
digests open at the last running instance `U`, whose uncertified steps satisfy their circuits,
whose exported certificates open the export digests and are good, and whose accumulators'
openings name witnesses, the position `DirectClose.start` has `IdealWalk.Inv` at `U` and the
last step's public input. -/
theorem directStart_inv {U : T.Running} {f : DirectClose I Open}
    {E : ∀ kind, List (I.Cert kind)} (hopen : f.Opens R.toIdealState U)
    (hsat : ∀ kind, ∀ e ∈ f.tail (R.previous U) kind, Sat kind e.1 e.2)
    (hexp : ∀ kind, chainDigest (R.expHash kind) ((E kind).map (R.stmt kind)) = R.exp U kind)
    (hC : ∀ kind, ∀ C ∈ E kind, Good kind C)
    (hL : ∀ kind a W, f.acc kind = some (a, W) → Rel kind a (word kind W)) :
    IdealWalk.Inv R Sat Rel Good U f.last.1 (f.start word (R.previous U) E) := by
  refine ⟨hsat, fun kind hk => ?_, ⟨f.last.2, ?_, ?_⟩, fun kind d hd => ?_, hexp, hC⟩
  · simp only [DirectClose.start, DirectClose.tail, hk, ↓reduceIte, List.append_nil]
    exact hopen.pending kind
  · simp [DirectClose.start, DirectClose.tail]
  · simp only [DirectClose.start, DirectClose.tail, ↓reduceIte, List.dropLast_concat]
    exact hopen.pending _
  · obtain ⟨a, W, hW, ha⟩ := hopen.acc kind d hd
    exact ⟨a, word kind W, by simp only [DirectClose.start, hW, Option.map_some], ha,
      hL kind a W hW⟩

/-- **The extraction of a claim that the direct close accepts is valid**, for any certificates.
Take the hypotheses of `walk_valid`, a claim that passes `DirectCloseClaim.Checks`, and a final
proof whose last running instance satisfies `G`, whose exported certificates `E` open the
export digests and are good, and whose accumulators' openings name witnesses. Then the
extraction is the witnesses of a valid run from `z_0` to `z_n`, two hash inputs that `Col`
relates, or two different inputs with one hash for the pending hash, the accumulator hash of a
kind or the export hash of a kind. -/
theorem directExtraction_valid {top : T.Running → Prop} {limit : ℕ}
    (c : DirectCloseClaim T I Open) (E : ∀ kind, List (I.Cert kind))
    (Col : HashInput T → HashInput T → Prop) (G : T.Running → Prop)
    (hbind : ∀ kind x w, Sat kind x w → R.Binds kind x w)
    (hext : ∀ kind C W, Good kind C → Rel kind (I.new kind C) W →
      List.Forall₂ (Sat kind) (I.inputs kind C) (ext kind C W).1 ∧
        Rel kind (I.old kind C) (ext kind C W).2)
    (good : ∀ kind x w, Sat kind x w → G (R.read kind x w).1.running)
    (col : ∀ j zi U kind x w, 1 ≤ j → j ≤ c.steps → G U → Sat kind x w →
      (⟨R.scheme.key, j, c.z0, zi, U⟩ : HashInput T) ≠
        (R.read kind x w).1.next (R.read kind x w).2 →
      R.scheme.hash ⟨R.scheme.key, j, c.z0, zi, U⟩ =
        R.scheme.hash ((R.read kind x w).1.next (R.read kind x w).2) →
      Col ⟨R.scheme.key, j, c.z0, zi, U⟩ ((R.read kind x w).1.next (R.read kind x w).2))
    (checks : c.Checks R.toIdealState Sat top limit)
    (final : ∀ p, c.proof = some p → G p.running ∧
      (∀ kind, chainDigest (R.expHash kind) ((E kind).map (R.stmt kind)) =
        R.exp p.running kind) ∧
      (∀ kind, ∀ C ∈ E kind, Good kind C) ∧
      ∀ kind a W, p.close.acc kind = some (a, W) → Rel kind a (word kind W)) :
    (R.directExtraction ext word c E).Valid R.toIdealState Col c.statement := by
  unfold directExtraction
  cases proof : c.proof with
  | none =>
    simp only [DirectCloseClaim.Checks, proof] at checks
    exact ⟨checks.2.1.symm, True.intro, checks.2.2.symm⟩
  | some p =>
    obtain ⟨hG, hexp, hC, hL⟩ := final p proof
    simp only [DirectCloseClaim.Checks, proof] at checks
    obtain ⟨-, positive, out, -, hopen, hsat⟩ := checks
    exact R.walk_valid c.statement Col G hbind hext good col c.steps c.zn p.running _ []
      le_rfl hG (fun _ => ⟨_, R.directStart_inv hopen hsat hexp hC hL, out⟩)
      (fun zero => absurd zero (by omega)) (by simp [DirectCloseClaim.statement]) (fun _ => trivial) rfl

end IdealScheme

open Finset Equiv ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

open ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  [Fintype K] [DecidableEq K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  {Zs : CircuitKind → CompiledStep F K c m κ k ν lam l₂ s t ρ}
  {Ds : CircuitKind → SpotDecider F c} {PD AD ED : Type} {hl : 0 < l₂}

/-! ### The calls of the ideal direct close -/

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The check of one kind accepts exactly when the compiled verifier accepts every exported
certificate of the kind and the spot-check decider accepts the kind's accumulator, if there is
one. -/
theorem run_directKindCheckM (O : Block F r c → Block F r c) (kind : CircuitKind)
    (E : List (Zs kind).Entry)
    (acc : Option (AccInstance (Zs kind).acc.Digest K m κ ν × SpotOpenings Zs Ds kind)) :
    (directKindCheckM kind E acc).run O = true ↔
      (∀ C ∈ E, ((Zs kind).verify C.1 C.2.1 C.2.2).run O = true) ∧
        ∀ a W, acc = some (a, W) → ((Zs kind).spotDecideM (Ds kind) a W).run O = true := by
  unfold directKindCheckM
  rcases acc with _ | ⟨a, W⟩ <;>
    simp [OracleComp.run_bind, OracleComp.run_pure', (Zs kind).run_verifyAll]

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The calls of the check of one kind hold the calls of the compiled verifier on each exported
certificate of the kind. -/
theorem mem_trace_directKindCheckM_exports (O : Block F r c → Block F r c) {kind : CircuitKind}
    {E : List (Zs kind).Entry}
    {acc : Option (AccInstance (Zs kind).acc.Digest K m κ ν × SpotOpenings Zs Ds kind)}
    {C : (Zs kind).Entry} (h : C ∈ E) {p : Block F r c × Block F r c}
    (hp : p ∈ ((Zs kind).verify C.1 C.2.1 C.2.2).trace O) :
    p ∈ (directKindCheckM kind E acc).trace O := by
  simp only [directKindCheckM, OracleComp.trace_bind, List.mem_append]
  exact Or.inl ((Zs kind).mem_trace_verifyAll O h hp)

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The calls of the check of one kind hold the calls of its spot-check decider. -/
theorem mem_trace_directKindCheckM_acc (O : Block F r c → Block F r c) {kind : CircuitKind}
    {E : List (Zs kind).Entry}
    {acc : Option (AccInstance (Zs kind).acc.Digest K m κ ν × SpotOpenings Zs Ds kind)}
    {a : AccInstance (Zs kind).acc.Digest K m κ ν} {W : SpotOpenings Zs Ds kind}
    (h : acc = some (a, W)) {p : Block F r c × Block F r c}
    (hp : p ∈ ((Zs kind).spotDecideM (Ds kind) a W).trace O) :
    p ∈ (directKindCheckM kind E acc).trace O := by
  simp only [directKindCheckM, h, OracleComp.trace_bind, List.mem_append]
  exact Or.inr (Or.inl hp)

variable (Zs Ds) in
/-- The calls of the check of one kind at rate `r` with at most `bound` exported certificates:
`verifyCalls` for each of them, and one spot-check decider. -/
def directKindCalls (r bound : ℕ) (kind : CircuitKind) : ℕ :=
  bound * (Zs kind).verifyCalls r + (Zs kind).spotCalls (Ds kind) r

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The check of one kind with at most `bound` exported certificates calls the permutation at
most `directKindCalls r bound` times. -/
theorem queryBound_directKindCheckM (hr : 0 < r) (hw : ∀ kind, 0 < (Zs kind).acc.width)
    (hmid : ∀ kind, 0 < (Zs kind).midSize) (kind : CircuitKind) {E : List (Zs kind).Entry}
    (acc : Option (AccInstance (Zs kind).acc.Digest K m κ ν × SpotOpenings Zs Ds kind))
    {bound : ℕ} (hL : E.length ≤ bound) :
    (directKindCheckM (r := r) kind E acc).QueryBound (directKindCalls Zs Ds r bound kind) := by
  unfold directKindCheckM
  have hall : ((Zs kind).verifyAll (r := r) E).QueryBound (bound * (Zs kind).verifyCalls r) :=
    ((Zs kind).queryBound_verifyAll hr (hw kind) (hmid kind) _).mono
      (Nat.mul_le_mul_right _ hL)
  have hlast : (match acc with
      | some aW => (Zs kind).spotDecideM (r := r) (Ds kind) aW.1 aW.2
      | none => .pure true).QueryBound ((Zs kind).spotCalls (Ds kind) r) := by
    cases acc with
    | none => exact .pure _ _
    | some aW => exact queryBound_spotDecideM _ _ _ _
  exact hall.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun b (_ : True) =>
    (hlast.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun d (_ : True) =>
      OracleComp.QueryBound.pure _ 0).mono (Nat.le_refl _)

variable (Zs Ds) in
/-- **The calls of the ideal direct close** at rate `r` with at most `bound kind` exported
certificates of each kind: for each kind, `verifyCalls` for each exported certificate and one
spot-check decider. It has no decider that reads a word and no tail certificate. -/
def directCalls (r : ℕ) (bound : CircuitKind → ℕ) : ℕ :=
  directKindCalls Zs Ds r (bound .light) .light +
    directKindCalls Zs Ds r (bound .refresh) .refresh

variable {P : Type}

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- **The calls of the ideal direct close accept a claim with a proof exactly when** each kind
has at most its bound of exported certificates and the check of each kind accepts. -/
theorem run_directCheckM (O : Block F r c → Block F r c) (bound : CircuitKind → ℕ)
    {claim : DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry)}
    {p : DirectCloseProof T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds)}
    (hp : claim.1.proof = some p) :
    (directCheckM bound claim).run O = true ↔
      (∀ kind, (claim.2 kind).length ≤ bound kind) ∧
        ∀ kind, (directKindCheckM kind (claim.2 kind) (p.close.acc kind)).run O = true := by
  have hall : ∀ q : CircuitKind → Prop, (∀ kind, q kind) ↔ q .light ∧ q .refresh := fun q =>
    ⟨fun h => ⟨h _, h _⟩, fun h kind => by cases kind <;> [exact h.1; exact h.2]⟩
  rw [hall, hall]
  by_cases hL : (claim.2 .light).length ≤ bound .light ∧
      (claim.2 .refresh).length ≤ bound .refresh
  · simp only [directCheckM, hp, hL, and_self, ↓reduceIte, OracleComp.run_bind,
      OracleComp.run_pure', Bool.and_eq_true, true_and]
  · simp [directCheckM, hp, hL]

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The calls of the ideal direct close, when each kind has at most its bound of exported
certificates, hold the calls of the check of each kind. -/
theorem mem_trace_directCheckM_kind (O : Block F r c → Block F r c) {bound : CircuitKind → ℕ}
    {claim : DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry)}
    {p : DirectCloseProof T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds)}
    (hp : claim.1.proof = some p) (hL : ∀ kind, (claim.2 kind).length ≤ bound kind)
    (kind : CircuitKind) {q : Block F r c × Block F r c}
    (hq : q ∈ (directKindCheckM kind (claim.2 kind) (p.close.acc kind)).trace O) :
    q ∈ (directCheckM bound claim).trace O := by
  simp only [directCheckM, hp, hL, and_self, ↓reduceIte, OracleComp.trace_bind,
    List.mem_append]
  cases kind
  exacts [Or.inl hq, Or.inr (Or.inl hq)]

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- **The ideal direct close calls the permutation at most `directCalls r bound` times**, on
every claim: a claim with no proof, or with more exports of a kind than its bound, costs no
call. -/
theorem queryBound_directCheckM (hr : 0 < r) (hw : ∀ kind, 0 < (Zs kind).acc.width)
    (hmid : ∀ kind, 0 < (Zs kind).midSize) (bound : CircuitKind → ℕ)
    (claim : DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry)) :
    (directCheckM (r := r) bound claim).QueryBound (directCalls Zs Ds r bound) := by
  unfold directCheckM
  cases claim.1.proof with
  | none => exact .pure _ _
  | some p =>
    dsimp only
    by_cases hL : (claim.2 .light).length ≤ bound .light ∧
        (claim.2 .refresh).length ≤ bound .refresh
    · rw [ite_eq_left hL]
      exact ((queryBound_directKindCheckM hr hw hmid .light _ hL.1).bind
        (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun b (_ : True) =>
          (queryBound_directKindCheckM hr hw hmid .refresh _ hL.2).bind
            (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun b' (_ : True) =>
              OracleComp.QueryBound.pure _ 0).mono (Nat.le_refl _)
    · rw [ite_eq_right hL]
      exact .pure _ _

/-! ### The certificates the first-fail adversary ranges over -/

/-- The certificates of `kind` that the ideal direct close checks on a claim: the exported
ones, and none for a claim with no proof. -/
def directExports (kind : CircuitKind)
    (claim : DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry)) : List (Zs kind).Entry :=
  match claim.1.proof with
  | none => []
  | some _ => claim.2 kind

/-! ### Knowledge soundness -/

section Sound

variable [DecidableEq PD] [DecidableEq AD] [DecidableEq ED]
  (R : IdealScheme T (idealShape Zs PD AD ED hl)) {top : T.Running → Prop}
  {C₀ : Code.LinearCode F k (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin c → F)}
  {A : OracleComp (PermQuery (Block F r c)) (Block F r c)
    (DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry))}

omit [Fintype K] [DecidableEq PD] [DecidableEq AD] [DecidableEq ED] in
/-- **Off both kinds' bad events every exported certificate is good and each spot opening's
witness is near its accumulator**, on a permutation where the calls of the ideal direct close
accept the adversary's claim, on the trace of the adversary followed by those calls. The bad
events are, for each kind, that of its exported certificates with one adversary
(`CompiledStep.PicksFirstBad`) and that of its spot-check decider inside the adversary followed
by the check (`CompiledStep.SpotBadOn`). Nearness is `CompiledStep.AccNear` at the codeword of
the opening's message: the hypothesis on the new accumulator in `Extracts`. -/
theorem direct_good_of_not_bad
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (htag : ∀ kind, (Ds kind).tag ∈ roots)
    (had : ∀ kind, 0 < (Zs kind).acc.digest) (har : ∀ kind, (Zs kind).acc.digest ≤ r)
    (haa : ∀ kind, (Zs kind).acc.arity * (Zs kind).acc.digest ≤ r) (hr : 0 < r)
    (hn : ∀ kind, 0 < (Ds kind).queries)
    {bound : CircuitKind → ℕ} {σ : Perm (Block F r c)}
    {p : DirectCloseProof T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds)}
    (hp : (A.run (answer σ)).1.proof = some p)
    (hrun : (directCheckM bound (A.run (answer σ))).run σ = true)
    (hgood : ∀ kind, ¬ (Zs kind).PicksFirstBad C₀ ec roots A (directCheckM bound)
      (directExports kind) (bound kind) σ)
    (hspot : ∀ kind, ¬ (Zs kind).SpotBadOn (Ds kind) roots (logGame A (directCheckM bound)) σ) :
    (∀ kind, ∀ C ∈ (A.run (answer σ)).2 kind,
      (Zs kind).EntryGood C₀ ec σ ((logGame A (directCheckM bound)).trace (answer σ)) C) ∧
      ∀ kind a W, p.close.acc kind = some (a, W) →
        (Zs kind).AccNear ((logGame A (directCheckM bound)).trace (answer σ)) a W.witness := by
  obtain ⟨hlen, hkind⟩ := (run_directCheckM σ bound hp).mp hrun
  have hin : ∀ q ∈ (directCheckM bound (A.run (answer σ))).trace σ,
      ((Sum.inl q.1, q.2) : PermQuery (Block F r c) × Block F r c) ∈
        (logGame A (directCheckM bound)).trace (answer σ) := fun q hq =>
    mem_trace_logGame (answer σ) hq
  have htake : ∀ kind, (directExports kind (A.run (answer σ))).take (bound kind) =
      (A.run (answer σ)).2 kind := fun kind => by
    rw [directExports, hp]
    exact List.take_of_length_le (hlen kind)
  refine ⟨fun kind C hC => ?_, fun kind a W hW => ?_⟩
  · refine entryGood_of_not_picksFirstBad (hfl kind) (hfn kind) (hal kind) (han kind)
      (hgood kind) (fun o ho q hq => ?_) (by rw [htake]; exact hC)
      (((run_directKindCheckM σ kind _ _).mp (hkind kind)).1 C hC)
    rw [htake] at ho
    exact hin q (mem_trace_directCheckM_kind σ hp hlen kind
      (mem_trace_directKindCheckM_exports σ ho hq))
  · have hbad := hspot kind
    simp only [SpotBadOn, not_or] at hbad
    exact near_of_spotDecideM (htag kind) (hal kind) (han kind) (had kind) (har kind)
      (haa kind) hr (hn kind) (((run_directKindCheckM σ kind _ _).mp (hkind kind)).2 a W hW)
      (fun q hq => hin q (mem_trace_directCheckM_kind σ hp hlen kind
        (mem_trace_directKindCheckM_acc σ hW hq))) hbad.1 hbad.2

omit [Fintype K] in
/-- **Off both kinds' bad events the extraction of a claim that the ideal direct close accepts
is valid.** Let every satisfying assignment of a step circuit read as `IdealScheme.Binds` says.
On a permutation where the ideal direct close accepts the adversary's claim and neither kind
has the bad event of its exported certificates or of its spot-check decider, the extractor on
the trace of the adversary followed by the verifier's calls returns the witnesses of a valid
run, two hash inputs that `Col` relates, or two different inputs with one hash for the pending
hash, the accumulator hash of a kind or the export hash of a kind. -/
theorem directExtractionOf_valid (Col : HashInput T → HashInput T → Prop)
    (G : T.Running → Prop) {limit : ℕ}
    (hbind : ∀ kind (x : Fin κ → F) (w : Fin k → F),
      (Zs kind).step.system.Sat x w → R.Binds kind x w)
    (good : ∀ kind (x : Fin κ → F) (w : Fin k → F),
      (Zs kind).step.system.Sat x w → G (R.read kind x w).1.running)
    (htop : ∀ U, top U → G U)
    (col : ∀ j z0 zi U kind (x : Fin κ → F) (w : Fin k → F), 1 ≤ j → j < limit → G U →
      (Zs kind).step.system.Sat x w →
      (⟨R.scheme.key, j, z0, zi, U⟩ : HashInput T) ≠
        (R.read kind x w).1.next (R.read kind x w).2 →
      R.scheme.hash ⟨R.scheme.key, j, z0, zi, U⟩ =
        R.scheme.hash ((R.read kind x w).1.next (R.read kind x w).2) →
      Col ⟨R.scheme.key, j, z0, zi, U⟩ ((R.read kind x w).1.next (R.read kind x w).2))
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (htag : ∀ kind, (Ds kind).tag ∈ roots)
    (had : ∀ kind, 0 < (Zs kind).acc.digest) (har : ∀ kind, (Zs kind).acc.digest ≤ r)
    (haa : ∀ kind, (Zs kind).acc.arity * (Zs kind).acc.digest ≤ r) (hr : 0 < r)
    (hn : ∀ kind, 0 < (Ds kind).queries)
    {bound : CircuitKind → ℕ} {σ : Perm (Block F r c)}
    (hacc : DirectCloseIdealAccepts R.toIdealState top σ bound limit (A.run (answer σ)))
    (hgood : ∀ kind, ¬ (Zs kind).PicksFirstBad C₀ ec roots A (directCheckM bound)
      (directExports kind) (bound kind) σ)
    (hspot : ∀ kind, ¬ (Zs kind).SpotBadOn (Ds kind) roots (logGame A (directCheckM bound)) σ) :
    (directExtractionOf R C₀ ec ((logGame A (directCheckM bound)).trace (answer σ))
      (A.run (answer σ))).Valid R.toIdealState Col (A.run (answer σ)).1.statement := by
  obtain ⟨checks, hexp, hrun⟩ := hacc
  have htr : ∀ e ∈ (logGame A (directCheckM bound)).trace (answer σ),
      e.2 = answer σ e.1 := fun e he => OracleComp.eq_of_mem_trace he
  refine R.directExtraction_valid
    (Sat := fun kind (x : Fin κ → F) (w : Fin k → F) => (Zs kind).step.system.Sat x w)
    (Rel := fun kind => (Zs kind).AccNear ((logGame A (directCheckM bound)).trace (answer σ)))
    (Good := fun kind => (Zs kind).EntryGood C₀ ec σ
      ((logGame A (directCheckM bound)).trace (answer σ)))
    _ _ Col G hbind (fun kind C W hC hW => idealExtract_sat htr hC hW) good
    (fun j zi U kind x w one le => col j _ zi U kind x w one (lt_of_le_of_lt le checks.1))
    checks fun p proof => ?_
  obtain ⟨hC, hL⟩ := direct_good_of_not_bad hfl hfn hal han htag had har haa hr hn proof hrun
    hgood hspot
  have hG : G p.running := by
    have h := checks.2
    simp only [proof] at h
    exact htop _ h.2.2.1
  exact ⟨hG, hexp p proof, hC, hL⟩

variable (Zs Ds) in
/-- **The error of the ideal direct close at `n` queries**: for each kind,
`CompiledStep.chainFirstError` at that kind's bound, which is the kind's step error once at
`n + bound kind · verifyCalls r` queries with the tree escapes at the kind's two digests, and
`CompiledStep.spotError` of the kind's spot-check decider at `n` queries. No term is multiplied
by the number of certificates or steps. -/
noncomputable def directError (r : ℕ) (roots : Finset (Fin c → F)) (err : CircuitKind → ℕ → ℝ)
    (bound : CircuitKind → ℕ) (n : ℕ) : ℝ :=
  ((Zs .light).chainFirstError r roots (err .light) (bound .light) n +
      (((Zs .light).spotError (Ds .light) r #roots n : ℚ) : ℝ)) +
    ((Zs .refresh).chainFirstError r roots (err .refresh) (bound .refresh) n +
      (((Zs .refresh).spotError (Ds .refresh) r #roots n : ℚ) : ℝ))

omit [DecidableEq F] [Fintype K] [DecidableEq K] in
/-- The closed form of `directError`: each kind's step error once, its two tree escapes and its
spot-check error. -/
theorem directError_eq (r : ℕ) (roots : Finset (Fin c → F)) (err : CircuitKind → ℕ → ℝ)
    (bound : CircuitKind → ℕ) (n : ℕ) :
    directError Zs Ds r roots err bound n =
      (err .light (n + bound .light * (Zs .light).verifyCalls r) +
          (treeEscapeShare F r c roots (Zs .light).fresh.digest n : ℝ) +
          (treeEscapeShare F r c roots (Zs .light).acc.digest n : ℝ) +
          (((Zs .light).spotError (Ds .light) r #roots n : ℚ) : ℝ)) +
        (err .refresh (n + bound .refresh * (Zs .refresh).verifyCalls r) +
          (treeEscapeShare F r c roots (Zs .refresh).fresh.digest n : ℝ) +
          (treeEscapeShare F r c roots (Zs .refresh).acc.digest n : ℝ) +
          (((Zs .refresh).spotError (Ds .refresh) r #roots n : ℚ) : ℝ)) :=
  rfl

omit [Fintype K] in
open Classical in
/-- **Knowledge soundness of the ideal direct close, at the abstract level, with the extractor
of the trace alone.**

The hypotheses on the step circuits and the state hash are those of
`ideal_knowledgeSound_trace`: `hstep`, `hbind`, `good` and `col`. In place of its `top`, the
check `top` of the last running instance gives `G` (`htop`). The spot-check deciders add: their
tags are among `roots`, a node's children fit the rate, each opens at least one position, and
the values that name positions are distinct and below `|F|`.

Against an adversary of at most `Q` permutation queries that outputs a claim with each kind's
exported certificates, the share of the permutations on which the ideal direct close accepts
and the extraction from the trace of the adversary followed by the verifier's calls is not
valid is at most `directError` at `Q + directCalls r bound` queries, at any number of steps:
for each kind the step's error once, the tree escapes at the kind's two digests, and the error
of the kind's spot-check decider.

Scope. The verifier reads every exported certificate, so its work grows with the run: this is
the scheme of the proof, not the deployed one. It asks nothing of the lattice accumulators and
runs no fold verifier. -/
theorem directClose_knowledgeSound_trace (Col : HashInput T → HashInput T → Prop)
    (G : T.Running → Prop) {limit : ℕ}
    (hbind : ∀ kind (x : Fin κ → F) (w : Fin k → F),
      (Zs kind).step.system.Sat x w → R.Binds kind x w)
    (good : ∀ kind (x : Fin κ → F) (w : Fin k → F),
      (Zs kind).step.system.Sat x w → G (R.read kind x w).1.running)
    (htop : ∀ U, top U → G U)
    (col : ∀ j z0 zi U kind (x : Fin κ → F) (w : Fin k → F), 1 ≤ j → j < limit → G U →
      (Zs kind).step.system.Sat x w →
      (⟨R.scheme.key, j, z0, zi, U⟩ : HashInput T) ≠
        (R.read kind x w).1.next (R.read kind x w).2 →
      R.scheme.hash ⟨R.scheme.key, j, z0, zi, U⟩ =
        R.scheme.hash ((R.read kind x w).1.next (R.read kind x w).2) →
      Col ⟨R.scheme.key, j, z0, zi, U⟩ ((R.read kind x w).1.next (R.read kind x w).2))
    {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (Zs kind).SoundWithin C₀ ec r (err kind))
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (htag : ∀ kind, (Ds kind).tag ∈ roots)
    (hfr : ∀ kind, (Zs kind).fresh.digest ≤ r) (had : ∀ kind, 0 < (Zs kind).acc.digest)
    (har : ∀ kind, (Zs kind).acc.digest ≤ r)
    (haa : ∀ kind, (Zs kind).acc.arity * (Zs kind).acc.digest ≤ r) (hr : 0 < r)
    (hw : ∀ kind, 0 < (Zs kind).acc.width) (hmid : ∀ kind, 0 < (Zs kind).midSize)
    (hn : ∀ kind, 0 < (Ds kind).queries)
    (hval : ∀ kind, Function.Injective (Zs kind).val)
    (hlt : ∀ kind x, (Zs kind).val x < Fintype.card F)
    {Q : ℕ} (hA : A.QueryBound Q) (bound : CircuitKind → ℕ) :
    (#{σ : Perm (Block F r c) |
        DirectCloseIdealAccepts R.toIdealState top σ bound limit (A.run (answer σ)) ∧
        ¬ (directExtractionOf R C₀ ec ((logGame A (directCheckM bound)).trace (answer σ))
          (A.run (answer σ))).Valid R.toIdealState Col (A.run (answer σ)).1.statement} : ℝ) ≤
      directError Zs Ds r roots err bound (Q + directCalls Zs Ds r bound) *
        (Fintype.card (Block F r c)).factorial := by
  have hG : ∀ o, (directCheckM (Zs := Zs) (Ds := Ds) (PD := PD) (AD := AD) (ED := ED)
      (hl := hl) (T := T) (r := r) bound o).QueryBound (directCalls Zs Ds r bound) := fun o =>
    queryBound_directCheckM hr hw hmid bound _
  have hlight := card_picksFirstBad_le (hstep .light) roots (hfr .light) (har .light) hr
    (hw .light) (hmid .light) hA hG (directExports .light) (bound .light)
  have hrefresh := card_picksFirstBad_le (hstep .refresh) roots (hfr .refresh) (har .refresh)
    hr (hw .refresh) (hmid .refresh) hA hG (directExports .refresh) (bound .refresh)
  have hspot : ∀ kind, (#{σ : Perm (Block F r c) |
      (Zs kind).SpotBadOn (Ds kind) roots (logGame A (directCheckM bound)) σ} : ℝ) ≤
      (((Zs kind).spotError (Ds kind) r #roots (Q + directCalls Zs Ds r bound) : ℚ) : ℝ) *
        (Fintype.card (Block F r c)).factorial := fun kind => by
    have h := (Rat.cast_le (K := ℝ)).mpr (card_spotBadOn_le (Z := Zs kind) (D := Ds kind) hr
      (har kind) (hn kind) (hval kind) (hlt kind) roots (logGame_queryBound hA hG))
    push_cast at h
    exact h
  have hsub : (univ.filter fun σ : Perm (Block F r c) =>
      DirectCloseIdealAccepts R.toIdealState top σ bound limit (A.run (answer σ)) ∧
        ¬ (directExtractionOf R C₀ ec ((logGame A (directCheckM bound)).trace (answer σ))
          (A.run (answer σ))).Valid R.toIdealState Col (A.run (answer σ)).1.statement) ⊆
      ((univ.filter fun σ : Perm (Block F r c) =>
          (Zs .light).PicksFirstBad C₀ ec roots A (directCheckM bound) (directExports .light)
            (bound .light) σ) ∪
        univ.filter fun σ : Perm (Block F r c) =>
          (Zs .light).SpotBadOn (Ds .light) roots (logGame A (directCheckM bound)) σ) ∪
      ((univ.filter fun σ : Perm (Block F r c) =>
          (Zs .refresh).PicksFirstBad C₀ ec roots A (directCheckM bound)
            (directExports .refresh) (bound .refresh) σ) ∪
        univ.filter fun σ : Perm (Block F r c) =>
          (Zs .refresh).SpotBadOn (Ds .refresh) roots (logGame A (directCheckM bound)) σ) := by
    intro σ hσ
    obtain ⟨hacc, hbad⟩ := (mem_filter.mp hσ).2
    by_contra hnot
    simp only [mem_union, mem_filter, mem_univ, true_and, not_or] at hnot
    refine hbad (directExtractionOf_valid R Col G hbind good htop col hfl hfn hal han htag had
      har haa hr hn hacc (fun kind => ?_) fun kind => ?_)
    · cases kind
      exacts [hnot.1.1, hnot.2.1]
    · cases kind
      exacts [hnot.1.2, hnot.2.2]
  have hcard := (card_le_card hsub).trans ((card_union_le _ _).trans
    (Nat.add_le_add (card_union_le _ _) (card_union_le _ _)))
  have hcast := (Nat.cast_le (α := ℝ)).mpr hcard
  push_cast at hcast
  have hl := hspot .light
  have hr' := hspot .refresh
  rw [directError, add_mul, add_mul, add_mul]
  linarith

end Sound

end ProtogaLattice.Protocols.IVC
