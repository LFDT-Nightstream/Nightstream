import ProtogaLattice.Proofs.IVC.Scheme.DirectClose
import ProtogaLattice.Proofs.Accumulation.Hash.SpotDecider.Coins

/-!
# Knowledge soundness of the ideal direct close at given positions

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 10.

`Proofs.IVC.Scheme.DirectClose` bounds the ideal direct close whose spot-check decider draws its
positions from a sponge over the accumulated message. Here the claim comes with a list of field
elements a kind, and the decider's checks run at the positions that the list names
(`CompiledStep.coinDecideM`). No sponge runs, so the bound has no squeeze term. In its place the
claim is spot-checked against the word under a root that is fixed on the adversary's trace
(`CompiledStep.SpotAnchored`): that is a condition of the event, and the game that draws the
positions is what gives it (`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComposed`).

* `coinKindCheckM`, `coinCheckM`, `CoinIdealAccepts`: **the ideal direct close at given
  positions.**
* `run_coinKindCheckM`, `run_coinCheckM`, the `mem_trace` lemmas, `coinKindCalls`,
  `coinCloseCalls`, `queryBound_coinCheckM`: its result and its calls.
* `coinExports`: the certificates of a kind that it checks.
* `coin_good_of_not_bad`: off both kinds' bad events every exported certificate is good and
  each anchored spot opening's witness is near its accumulator.
* `coinExtractionOf_valid`: off those events the extraction of an accepted claim is valid.
* `coinError`, `coinClose_knowledgeSound_trace`: **knowledge soundness at given positions**,
  with each kind's step error once and each kind's tree escapes, and no term of a squeeze.
-/

namespace ProtogaLattice.Protocols.IVC

open ProtogaLattice.Protocols.TwoSlot

open Finset Equiv ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

open ProtogaLattice.RoK.PermQuery

variable {T : Types} {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  [Fintype K] [DecidableEq K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  {Zs : CircuitKind → CompiledStep F K c m κ k ν lam l₂ s t ρ}
  {Ds : CircuitKind → SpotDecider F c} {PD AD ED : Type} {hl : 0 < l₂}

/-! ### The ideal direct close at given positions -/

omit [Fintype F] [Fintype K] in
/-- The calls of the ideal direct close at given positions for one kind: the compiled verifier
on each exported certificate in turn, and the decider's checks at the positions of `l` on the
kind's accumulator if there is one. -/
noncomputable def coinKindCheckM (kind : CircuitKind) (E : List (Zs kind).Entry)
    (acc : Option (AccInstance (Zs kind).acc.Digest K m κ ν × SpotOpenings Zs Ds kind))
    (l : List F) : BlockComp F r c Bool :=
  ((Zs kind).verifyAll E).bind fun b =>
    (match acc with
      | some aW => (Zs kind).coinDecideM (Ds kind) aW.1 aW.2 l
      | none => .pure true).bind fun d => .pure (b && d)

omit [Fintype F] [Fintype K] in
/-- **The calls of the ideal direct close at given positions** on a claim with each kind's
exported certificates and each kind's list of elements: none for a claim with no proof;
otherwise, for each kind, the compiled verifier on each of at most `bound kind` certificates
and the decider's checks at the kind's list. No sponge runs. -/
noncomputable def coinCheckM (bound : CircuitKind → ℕ)
    (claim : (DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry)) × (CircuitKind → List F)) : BlockComp F r c Bool :=
  match claim.1.1.proof with
  | none => .pure true
  | some p =>
    if (claim.1.2 .light).length ≤ bound .light ∧
        (claim.1.2 .refresh).length ≤ bound .refresh then
      (coinKindCheckM .light (claim.1.2 .light) (p.close.acc .light) (claim.2 .light)).bind
        fun b =>
          (coinKindCheckM .refresh (claim.1.2 .refresh) (p.close.acc .refresh)
            (claim.2 .refresh)).bind fun b' => .pure (b && b')
    else .pure false

omit [Fintype F] [Fintype K] in
/-- **The ideal direct close at given positions**, on the permutation `O`: the checks of
`DirectCloseClaim.Checks`, the statements of each kind's exported certificates open that kind's
export digest in the last running instance, the compiled verifier accepts each of at most
`bound kind` of them, and the decider's checks hold of each kind's accumulator at the positions
of the kind's list. -/
def CoinIdealAccepts (R : IdealState T (idealShape Zs PD AD ED hl))
    (top : T.Running → Prop) (O : Block F r c → Block F r c) (bound : CircuitKind → ℕ)
    (limit : ℕ)
    (claim : (DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry)) × (CircuitKind → List F)) : Prop :=
  claim.1.1.Checks R (fun kind x w => (Zs kind).step.system.Sat x w) top limit ∧
    (∀ p, claim.1.1.proof = some p → ∀ kind,
      chainDigest (R.expHash kind) ((claim.1.2 kind).map (R.stmt kind)) = R.exp p.running kind) ∧
    (coinCheckM bound claim).run O = true

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The check of one kind accepts exactly when the compiled verifier accepts every exported
certificate of the kind and the decider's checks at the positions of `l` hold of the kind's
accumulator, if there is one. -/
theorem run_coinKindCheckM (O : Block F r c → Block F r c) (kind : CircuitKind)
    (E : List (Zs kind).Entry)
    (acc : Option (AccInstance (Zs kind).acc.Digest K m κ ν × SpotOpenings Zs Ds kind))
    (l : List F) :
    (coinKindCheckM kind E acc l).run O = true ↔
      (∀ C ∈ E, ((Zs kind).verify C.1 C.2.1 C.2.2).run O = true) ∧
        ∀ a W, acc = some (a, W) → ((Zs kind).coinDecideM (Ds kind) a W l).run O = true := by
  unfold coinKindCheckM
  rcases acc with _ | ⟨a, W⟩ <;>
    simp [OracleComp.run_bind, OracleComp.run_pure', (Zs kind).run_verifyAll]

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The calls of the check of one kind hold the calls of the compiled verifier on each exported
certificate of the kind. -/
theorem mem_trace_coinKindCheckM_exports (O : Block F r c → Block F r c) {kind : CircuitKind}
    {E : List (Zs kind).Entry}
    {acc : Option (AccInstance (Zs kind).acc.Digest K m κ ν × SpotOpenings Zs Ds kind)}
    {l : List F} {C : (Zs kind).Entry} (h : C ∈ E) {p : Block F r c × Block F r c}
    (hp : p ∈ ((Zs kind).verify C.1 C.2.1 C.2.2).trace O) :
    p ∈ (coinKindCheckM kind E acc l).trace O := by
  simp only [coinKindCheckM, OracleComp.trace_bind, List.mem_append]
  exact Or.inl ((Zs kind).mem_trace_verifyAll O h hp)

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The calls of the check of one kind hold the calls of its decider's checks. -/
theorem mem_trace_coinKindCheckM_acc (O : Block F r c → Block F r c) {kind : CircuitKind}
    {E : List (Zs kind).Entry}
    {acc : Option (AccInstance (Zs kind).acc.Digest K m κ ν × SpotOpenings Zs Ds kind)}
    {l : List F} {a : AccInstance (Zs kind).acc.Digest K m κ ν} {W : SpotOpenings Zs Ds kind}
    (h : acc = some (a, W)) {p : Block F r c × Block F r c}
    (hp : p ∈ ((Zs kind).coinDecideM (Ds kind) a W l).trace O) :
    p ∈ (coinKindCheckM kind E acc l).trace O := by
  simp only [coinKindCheckM, h, OracleComp.trace_bind, List.mem_append]
  exact Or.inr (Or.inl hp)

variable (Zs Ds) in
omit [DecidableEq F] [Fintype F] [Fintype K] [DecidableEq K] in
/-- The calls of the check of one kind at rate `r` with at most `bound` exported certificates:
`verifyCalls` for each of them, and the paths of the decider's positions. -/
def coinKindCalls (r bound : ℕ) (kind : CircuitKind) : ℕ :=
  bound * (Zs kind).verifyCalls r + (Zs kind).coinCalls (Ds kind) r

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The check of one kind with at most `bound` exported certificates calls the permutation at
most `coinKindCalls r bound` times. -/
theorem queryBound_coinKindCheckM (hr : 0 < r) (hw : ∀ kind, 0 < (Zs kind).acc.width)
    (hmid : ∀ kind, 0 < (Zs kind).midSize) (kind : CircuitKind) {E : List (Zs kind).Entry}
    (acc : Option (AccInstance (Zs kind).acc.Digest K m κ ν × SpotOpenings Zs Ds kind))
    (l : List F) {bound : ℕ} (hL : E.length ≤ bound) :
    (coinKindCheckM (r := r) kind E acc l).QueryBound (coinKindCalls Zs Ds r bound kind) := by
  unfold coinKindCheckM
  have hall : ((Zs kind).verifyAll (r := r) E).QueryBound (bound * (Zs kind).verifyCalls r) :=
    ((Zs kind).queryBound_verifyAll hr (hw kind) (hmid kind) _).mono
      (Nat.mul_le_mul_right _ hL)
  have hlast : (match acc with
      | some aW => (Zs kind).coinDecideM (r := r) (Ds kind) aW.1 aW.2 l
      | none => .pure true).QueryBound ((Zs kind).coinCalls (Ds kind) r) := by
    cases acc with
    | none => exact .pure _ _
    | some aW => exact queryBound_coinDecideM _ _ _ _ _
  exact hall.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun b (_ : True) =>
    (hlast.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun d (_ : True) =>
      OracleComp.QueryBound.pure _ 0).mono (Nat.le_refl _)

variable (Zs Ds) in
omit [DecidableEq F] [Fintype F] [Fintype K] [DecidableEq K] in
/-- **The calls of the ideal direct close at given positions** at rate `r` with at most
`bound kind` exported certificates of each kind. -/
def coinCloseCalls (r : ℕ) (bound : CircuitKind → ℕ) : ℕ :=
  coinKindCalls Zs Ds r (bound .light) .light + coinKindCalls Zs Ds r (bound .refresh) .refresh

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- **The calls accept a claim with a proof exactly when** each kind has at most its bound of
exported certificates and the check of each kind accepts. -/
theorem run_coinCheckM (O : Block F r c → Block F r c) (bound : CircuitKind → ℕ)
    {claim : (DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry)) × (CircuitKind → List F)}
    {p : DirectCloseProof T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds)}
    (hp : claim.1.1.proof = some p) :
    (coinCheckM bound claim).run O = true ↔
      (∀ kind, (claim.1.2 kind).length ≤ bound kind) ∧
        ∀ kind, (coinKindCheckM kind (claim.1.2 kind) (p.close.acc kind) (claim.2 kind)).run O =
          true := by
  have hall : ∀ q : CircuitKind → Prop, (∀ kind, q kind) ↔ q .light ∧ q .refresh := fun q =>
    ⟨fun h => ⟨h _, h _⟩, fun h kind => by cases kind <;> [exact h.1; exact h.2]⟩
  rw [hall, hall]
  by_cases hL : (claim.1.2 .light).length ≤ bound .light ∧
      (claim.1.2 .refresh).length ≤ bound .refresh
  · simp only [coinCheckM, hp, hL, and_self, ↓reduceIte, OracleComp.run_bind,
      OracleComp.run_pure', Bool.and_eq_true, true_and]
  · simp [coinCheckM, hp, hL]

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- The calls, when each kind has at most its bound of exported certificates, hold the calls of
the check of each kind. -/
theorem mem_trace_coinCheckM_kind (O : Block F r c → Block F r c) {bound : CircuitKind → ℕ}
    {claim : (DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry)) × (CircuitKind → List F)}
    {p : DirectCloseProof T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds)}
    (hp : claim.1.1.proof = some p) (hL : ∀ kind, (claim.1.2 kind).length ≤ bound kind)
    (kind : CircuitKind) {q : Block F r c × Block F r c}
    (hq : q ∈ (coinKindCheckM kind (claim.1.2 kind) (p.close.acc kind) (claim.2 kind)).trace O) :
    q ∈ (coinCheckM bound claim).trace O := by
  simp only [coinCheckM, hp, hL, and_self, ↓reduceIte, OracleComp.trace_bind,
    List.mem_append]
  cases kind
  exacts [Or.inl hq, Or.inr (Or.inl hq)]

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- **The ideal direct close at given positions calls the permutation at most
`coinCloseCalls r bound` times**, on every claim. -/
theorem queryBound_coinCheckM (hr : 0 < r) (hw : ∀ kind, 0 < (Zs kind).acc.width)
    (hmid : ∀ kind, 0 < (Zs kind).midSize) (bound : CircuitKind → ℕ)
    (claim : (DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry)) × (CircuitKind → List F)) :
    (coinCheckM (r := r) bound claim).QueryBound (coinCloseCalls Zs Ds r bound) := by
  unfold coinCheckM
  cases claim.1.1.proof with
  | none => exact .pure _ _
  | some p =>
    dsimp only
    by_cases hL : (claim.1.2 .light).length ≤ bound .light ∧
        (claim.1.2 .refresh).length ≤ bound .refresh
    · rw [ite_eq_left hL]
      exact ((queryBound_coinKindCheckM hr hw hmid .light _ _ hL.1).bind
        (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun b (_ : True) =>
          (queryBound_coinKindCheckM hr hw hmid .refresh _ _ hL.2).bind
            (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun b' (_ : True) =>
              OracleComp.QueryBound.pure _ 0).mono (Nat.le_refl _)
    · rw [ite_eq_right hL]
      exact .pure _ _

omit [DecidableEq F] [Fintype F] [Fintype K] [DecidableEq K] in
/-- The certificates of `kind` that the ideal direct close at given positions checks on a
claim. -/
def coinExports (kind : CircuitKind)
    (claim : (DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry)) × (CircuitKind → List F)) : List (Zs kind).Entry :=
  directExports kind claim.1

/-! ### Knowledge soundness -/

section Sound

variable [DecidableEq PD] [DecidableEq AD] [DecidableEq ED]
  (R : IdealScheme T (idealShape Zs PD AD ED hl)) {top : T.Running → Prop}
  {C₀ : Code.LinearCode F k (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin c → F)}
  {A : OracleComp (PermQuery (Block F r c)) (Block F r c)
    ((DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry)) × (CircuitKind → List F))}

omit [Fintype K] [DecidableEq PD] [DecidableEq AD] [DecidableEq ED] in
/-- **Off both kinds' bad events every exported certificate is good and each anchored spot
opening's witness is near its accumulator**, on a permutation where the calls at the given
positions accept the adversary's claim, on the trace of the adversary followed by those calls.
The bad events are, for each kind, that of its exported certificates with one adversary
(`CompiledStep.PicksFirstBad`) and an escape of the accumulators' tree
(`CompiledStep.coinEsc`). `anchored` says that each opening is spot-checked against the word
under a root fixed on the adversary's own trace. -/
theorem coin_good_of_not_bad
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (had : ∀ kind, 0 < (Zs kind).acc.digest) (har : ∀ kind, (Zs kind).acc.digest ≤ r)
    (haa : ∀ kind, (Zs kind).acc.arity * (Zs kind).acc.digest ≤ r)
    {bound : CircuitKind → ℕ} {σ : Perm (Block F r c)}
    {p : DirectCloseProof T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds)}
    (hp : (A.run (answer σ)).1.1.proof = some p)
    (hrun : (coinCheckM bound (A.run (answer σ))).run σ = true)
    (hgood : ∀ kind, ¬ (Zs kind).PicksFirstBad C₀ ec roots A (coinCheckM bound)
      (coinExports kind) (bound kind) σ)
    (hesc : ∀ kind, ¬ TraceEscapes ((Zs kind).coinEsc roots) []
      ((logGame A (coinCheckM bound)).trace (answer σ)))
    (anchored : ∀ kind a W, p.close.acc kind = some (a, W) →
      (Zs kind).SpotAnchored (Ds kind) (A.trace (answer σ)) a W.msg
        ((A.run (answer σ)).2 kind)) :
    (∀ kind, ∀ C ∈ (A.run (answer σ)).1.2 kind,
      (Zs kind).EntryGood C₀ ec σ ((logGame A (coinCheckM bound)).trace (answer σ)) C) ∧
      ∀ kind a W, p.close.acc kind = some (a, W) →
        (Zs kind).AccNear ((logGame A (coinCheckM bound)).trace (answer σ)) a W.witness := by
  obtain ⟨hlen, hkind⟩ := (run_coinCheckM σ bound hp).mp hrun
  have hin : ∀ q ∈ (coinCheckM bound (A.run (answer σ))).trace σ,
      ((Sum.inl q.1, q.2) : PermQuery (Block F r c) × Block F r c) ∈
        (logGame A (coinCheckM bound)).trace (answer σ) := fun q hq =>
    mem_trace_logGame (answer σ) hq
  have htake : ∀ kind, (coinExports kind (A.run (answer σ))).take (bound kind) =
      (A.run (answer σ)).1.2 kind := fun kind => by
    rw [coinExports, directExports, hp]
    exact List.take_of_length_le (hlen kind)
  have split : (logGame A (coinCheckM bound)).trace (answer σ) =
      A.trace (answer σ) ++
        ((coinCheckM bound (A.run (answer σ))).mapQuery Sum.inl).trace (answer σ) :=
    OracleComp.trace_bind _ _ _
  refine ⟨fun kind C hC => ?_, fun kind a W hW => ?_⟩
  · refine entryGood_of_not_picksFirstBad (hfl kind) (hfn kind) (hal kind) (han kind)
      (hgood kind) (fun o ho q hq => ?_) (by rw [htake]; exact hC)
      (((run_coinKindCheckM σ kind _ _ _).mp (hkind kind)).1 C hC)
    rw [htake] at ho
    exact hin q (mem_trace_coinCheckM_kind σ hp hlen kind
      (mem_trace_coinKindCheckM_exports σ ho hq))
  · have hE := hesc kind
    have htr : ∀ e ∈ (logGame A (coinCheckM bound)).trace (answer σ), e.2 = answer σ e.1 :=
      fun e he => OracleComp.eq_of_mem_trace he
    have hcalls : ∀ q ∈ ((Zs kind).coinDecideM (Ds kind) a W
        ((A.run (answer σ)).2 kind)).trace σ,
        ((Sum.inl q.1, q.2) : PermQuery (Block F r c) × Block F r c) ∈
          (logGame A (coinCheckM bound)).trace (answer σ) := fun q hq =>
      hin q (mem_trace_coinCheckM_kind σ hp hlen kind (mem_trace_coinKindCheckM_acc σ hW hq))
    rw [split] at hE htr hcalls ⊢
    exact near_of_coinDecideM (hal kind) (han kind) (had kind) (har kind) (haa kind) htr hE
      (((run_coinKindCheckM σ kind _ _ _).mp (hkind kind)).2 a W hW) hcalls (anchored kind a W hW)

omit [Fintype K] in
/-- **Off both kinds' bad events the extraction of a claim that the ideal direct close accepts
at given positions is valid**, when each of its spot openings is anchored on the adversary's
trace. The extractor is that of `directExtractionOf`: it reads no position. -/
theorem coinExtractionOf_valid (Col : HashInput T → HashInput T → Prop)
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
    (had : ∀ kind, 0 < (Zs kind).acc.digest) (har : ∀ kind, (Zs kind).acc.digest ≤ r)
    (haa : ∀ kind, (Zs kind).acc.arity * (Zs kind).acc.digest ≤ r)
    {bound : CircuitKind → ℕ} {σ : Perm (Block F r c)}
    (hacc : CoinIdealAccepts R.toIdealState top σ bound limit (A.run (answer σ)))
    (hgood : ∀ kind, ¬ (Zs kind).PicksFirstBad C₀ ec roots A (coinCheckM bound)
      (coinExports kind) (bound kind) σ)
    (hesc : ∀ kind, ¬ TraceEscapes ((Zs kind).coinEsc roots) []
      ((logGame A (coinCheckM bound)).trace (answer σ)))
    (anchored : ∀ p, (A.run (answer σ)).1.1.proof = some p →
      ∀ kind a W, p.close.acc kind = some (a, W) →
        (Zs kind).SpotAnchored (Ds kind) (A.trace (answer σ)) a W.msg
          ((A.run (answer σ)).2 kind)) :
    (directExtractionOf R C₀ ec ((logGame A (coinCheckM bound)).trace (answer σ))
      (A.run (answer σ)).1).Valid R.toIdealState Col (A.run (answer σ)).1.1.statement := by
  obtain ⟨checks, hexp, hrun⟩ := hacc
  have htr : ∀ e ∈ (logGame A (coinCheckM bound)).trace (answer σ),
      e.2 = answer σ e.1 := fun e he => OracleComp.eq_of_mem_trace he
  refine R.directExtraction_valid
    (Sat := fun kind (x : Fin κ → F) (w : Fin k → F) => (Zs kind).step.system.Sat x w)
    (Rel := fun kind => (Zs kind).AccNear ((logGame A (coinCheckM bound)).trace (answer σ)))
    (Good := fun kind => (Zs kind).EntryGood C₀ ec σ
      ((logGame A (coinCheckM bound)).trace (answer σ)))
    _ _ Col G hbind (fun kind C W hC hW => idealExtract_sat htr hC hW) good
    (fun j zi U kind x w one le => col j _ zi U kind x w one (lt_of_le_of_lt le checks.1))
    checks fun p proof => ?_
  obtain ⟨hC, hL⟩ := coin_good_of_not_bad hfl hfn hal han had har haa proof hrun hgood hesc
    (anchored p proof)
  have hG : G p.running := by
    have h := checks.2
    simp only [proof] at h
    exact htop _ h.2.2.1
  exact ⟨hG, hexp p proof, hC, hL⟩

variable (Zs) in
omit [DecidableEq F] [Fintype K] [DecidableEq K] in
/-- **The error of the ideal direct close at given positions, at `n` queries**: for each kind,
`CompiledStep.chainFirstError` at that kind's bound and the escapes of the kind's accumulator
tree (`CompiledStep.coinEscBound`). It has no term of a squeeze: the positions are not drawn
from the permutation. -/
noncomputable def coinError (r : ℕ) (roots : Finset (Fin c → F)) (err : CircuitKind → ℕ → ℝ)
    (bound : CircuitKind → ℕ) (n : ℕ) : ℝ :=
  ((Zs .light).chainFirstError r roots (err .light) (bound .light) n +
      ((permEscapeSum ((Zs .light).coinEscBound r #roots) (Fintype.card (Block F r c)) 0 n :
        ℚ) : ℝ)) +
    ((Zs .refresh).chainFirstError r roots (err .refresh) (bound .refresh) n +
      ((permEscapeSum ((Zs .refresh).coinEscBound r #roots) (Fintype.card (Block F r c)) 0 n :
        ℚ) : ℝ))

omit [Fintype K] in
open Classical in
/-- **Knowledge soundness of the ideal direct close at given positions, with the extractor of
the trace alone.**

The hypotheses on the step circuits and the state hash are those of
`directClose_knowledgeSound_trace`, less those of a sponge for the positions.

Against an adversary of at most `Q` permutation queries that outputs a claim with each kind's
exported certificates and each kind's list of elements, count the permutations on which the
ideal direct close accepts at the positions of the lists, each spot opening is spot-checked
against the word under a root fixed on the adversary's trace (`CompiledStep.SpotAnchored`), and
the extraction from the trace of the adversary followed by the verifier's calls is not valid.
Their share is at most `coinError` at `Q + coinCloseCalls r bound` queries.

Scope. The anchoring is in the event. It is what a draw of the positions after the root gives,
and nothing here says that the lists were drawn. -/
theorem coinClose_knowledgeSound_trace (Col : HashInput T → HashInput T → Prop)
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
    (hfr : ∀ kind, (Zs kind).fresh.digest ≤ r) (had : ∀ kind, 0 < (Zs kind).acc.digest)
    (har : ∀ kind, (Zs kind).acc.digest ≤ r)
    (haa : ∀ kind, (Zs kind).acc.arity * (Zs kind).acc.digest ≤ r) (hr : 0 < r)
    (hw : ∀ kind, 0 < (Zs kind).acc.width) (hmid : ∀ kind, 0 < (Zs kind).midSize)
    {Q : ℕ} (hA : A.QueryBound Q) (bound : CircuitKind → ℕ) :
    (#{σ : Perm (Block F r c) |
        CoinIdealAccepts R.toIdealState top σ bound limit (A.run (answer σ)) ∧
        (∀ p, (A.run (answer σ)).1.1.proof = some p →
          ∀ kind a W, p.close.acc kind = some (a, W) →
            (Zs kind).SpotAnchored (Ds kind) (A.trace (answer σ)) a W.msg
              ((A.run (answer σ)).2 kind)) ∧
        ¬ (directExtractionOf R C₀ ec ((logGame A (coinCheckM bound)).trace (answer σ))
          (A.run (answer σ)).1).Valid R.toIdealState Col
            (A.run (answer σ)).1.1.statement} : ℝ) ≤
      coinError Zs r roots err bound (Q + coinCloseCalls Zs Ds r bound) *
        (Fintype.card (Block F r c)).factorial := by
  have hG : ∀ o, (coinCheckM (Zs := Zs) (Ds := Ds) (PD := PD) (AD := AD) (ED := ED)
      (hl := hl) (T := T) (r := r) bound o).QueryBound (coinCloseCalls Zs Ds r bound) := fun o =>
    queryBound_coinCheckM hr hw hmid bound _
  have hlight := card_picksFirstBad_le (hstep .light) roots (hfr .light) (har .light) hr
    (hw .light) (hmid .light) hA hG (coinExports .light) (bound .light)
  have hrefresh := card_picksFirstBad_le (hstep .refresh) roots (hfr .refresh) (har .refresh)
    hr (hw .refresh) (hmid .refresh) hA hG (coinExports .refresh) (bound .refresh)
  have hescape : ∀ kind, (#{σ : Perm (Block F r c) |
      TraceEscapes ((Zs kind).coinEsc roots) []
        ((logGame A (coinCheckM bound)).trace (answer σ))} : ℝ) ≤
      ((permEscapeSum ((Zs kind).coinEscBound r #roots) (Fintype.card (Block F r c)) 0
        (Q + coinCloseCalls Zs Ds r bound) : ℚ) : ℝ) *
        (Fintype.card (Block F r c)).factorial := fun kind => by
    have h := (Rat.cast_le (K := ℝ)).mpr (card_coinEscapes_le (Z := Zs kind) (har kind) roots
      (logGame_queryBound hA hG))
    push_cast at h
    refine le_trans (Nat.cast_le.mpr (card_le_card fun σ hσ => ?_)) h
    simp only [mem_filter, mem_univ, true_and] at hσ ⊢
    exact (permEscapes_iff_traceEscapes _ _ [] σ).mpr hσ
  have hsub : (univ.filter fun σ : Perm (Block F r c) =>
      CoinIdealAccepts R.toIdealState top σ bound limit (A.run (answer σ)) ∧
        (∀ p, (A.run (answer σ)).1.1.proof = some p →
          ∀ kind a W, p.close.acc kind = some (a, W) →
            (Zs kind).SpotAnchored (Ds kind) (A.trace (answer σ)) a W.msg
              ((A.run (answer σ)).2 kind)) ∧
        ¬ (directExtractionOf R C₀ ec ((logGame A (coinCheckM bound)).trace (answer σ))
          (A.run (answer σ)).1).Valid R.toIdealState Col
            (A.run (answer σ)).1.1.statement) ⊆
      ((univ.filter fun σ : Perm (Block F r c) =>
          (Zs .light).PicksFirstBad C₀ ec roots A (coinCheckM bound) (coinExports .light)
            (bound .light) σ) ∪
        univ.filter fun σ : Perm (Block F r c) =>
          TraceEscapes ((Zs .light).coinEsc roots) []
            ((logGame A (coinCheckM bound)).trace (answer σ))) ∪
      ((univ.filter fun σ : Perm (Block F r c) =>
          (Zs .refresh).PicksFirstBad C₀ ec roots A (coinCheckM bound)
            (coinExports .refresh) (bound .refresh) σ) ∪
        univ.filter fun σ : Perm (Block F r c) =>
          TraceEscapes ((Zs .refresh).coinEsc roots) []
            ((logGame A (coinCheckM bound)).trace (answer σ))) := by
    intro σ hσ
    obtain ⟨hacc, hanch, hbad⟩ := (mem_filter.mp hσ).2
    by_contra hnot
    simp only [mem_union, mem_filter, mem_univ, true_and, not_or] at hnot
    refine hbad (coinExtractionOf_valid R Col G hbind good htop col hfl hfn hal han had har haa
      hacc (fun kind => ?_) (fun kind => ?_) hanch)
    · cases kind
      exacts [hnot.1.1, hnot.2.1]
    · cases kind
      exacts [hnot.1.2, hnot.2.2]
  have hcard := (card_le_card hsub).trans ((card_union_le _ _).trans
    (Nat.add_le_add (card_union_le _ _) (card_union_le _ _)))
  have hcast := (Nat.cast_le (α := ℝ)).mpr hcard
  push_cast at hcast
  have hl := hescape .light
  have hr' := hescape .refresh
  rw [coinError, add_mul, add_mul, add_mul]
  linarith

end Sound

end ProtogaLattice.Protocols.IVC
