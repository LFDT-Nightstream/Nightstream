import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseCoin

/-!
# The accumulator digests of the last running instance of a claim whose extraction is a history

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 23.

`DirectClose.Opens` asks an accumulator of a kind only when the last running instance holds a
digest for that kind. Nothing in the checks of the direct close says that the running instance
holds one. What says it is the walk of the extractor: each step's circuit binds the side state
of the running instance it writes to the one it reads (`IdealState.Appends`,
`IdealState.Refreshes`), the first step writes the default, and the schedule fixes which steps
are refresh steps. So on a walk that ends in a history, which kinds hold a digest after `n`
steps is a function of `n` and the cap alone.

* `TwoSlot.accumulated`: **which kinds hold an accumulator digest after `i + 1` steps.**
* `TwoSlot.accumulated_mono`, `TwoSlot.accumulated_light`, `TwoSlot.accumulated_refresh`,
  `TwoSlot.accumulated_light_iff`: at cap `64` the light kind holds one from step `66` and no
  earlier, and the refresh kind from step `4291`.
* `IdealScheme.Written`: a digest is the new digest of the statement that a satisfied refresh
  circuit exports for a kind.
* `IdealScheme.back_ne_history`: one step of the extractor below a step never ends in a
  history.
* `IdealScheme.walk_accumulated`: **on a walk that ends in a history, the running instance at
  step `i + 1` has the schedule after `i` folds and holds a digest exactly for the kinds of
  `accumulated`, each one `Written`.**
* `IdealScheme.directExtraction_accumulated`: the same of a claim that passes the checks of
  the direct close, with the accumulator of the final proof under each digest.
* `coinExtractionOf_accumulated`: off both kinds' bad events, for the ideal direct close at
  given positions on the compiled steps.
* `coinClose_accumulated_trace`: **the count over the permutations**: accepted, anchored, and
  the extraction not valid or a history with digests that are not those of `accumulated`, on
  at most `coinError` of them.

The hypothesis `blank` says that the default running instance holds no accumulator digest. The
content of an accumulator is bound through the accumulator hash alone: two accumulators with
one digest are a collision of that hash, which the walk does not exclude here.
-/

namespace ProtogaLattice.Protocols.TwoSlot

/-- **Which kinds hold an accumulator digest after `i + 1` steps** of a run on the schedule at
the cap `cap`. The first step writes none. Step `i + 2` writes one for the kind of step `i + 1`
when it is a refresh step, and keeps the others. -/
def accumulated (cap : ℕ) : ℕ → CircuitKind → Bool
  | 0, _ => false
  | i + 1, kind =>
    (decide ((afterFolds cap (i + 1)).previous = .refresh) &&
        decide ((afterFolds cap i).previous = kind)) ||
      accumulated cap i kind

/-- A kind that holds a digest keeps one. -/
theorem accumulated_mono (cap : ℕ) (kind : CircuitKind) {i j : ℕ} (le : i ≤ j)
    (held : accumulated cap i kind = true) : accumulated cap j kind = true := by
  induction le with
  | refl => exact held
  | step _ ih => rw [accumulated, ih, Bool.or_true]

/-- At cap `64` the schedule after `k ≤ 64` folds is light with `k` folds in the light slot. -/
theorem afterFolds_light : ∀ k, k ≤ 64 → afterFolds 64 k = ⟨.light, ⟨k, 0⟩⟩
  | 0, _ => rfl
  | k + 1, le => by
    rw [afterFolds, afterFolds_light k (by omega)]
    have small : k < 64 := by omega
    simp [Schedule.advance, Schedule.kind, Schedule.activeDepth, Slots.get, Slots.replace, small]

/-- At cap `64` no kind holds a digest after at most `65` steps. -/
theorem accumulated_early (kind : CircuitKind) : ∀ i, i < 65 → accumulated 64 i kind = false
  | 0, _ => rfl
  | i + 1, lt => by
    rw [accumulated, accumulated_early kind i (by omega), afterFolds_light (i + 1) (by omega)]
    rfl

/-- At cap `64` fold `65` is the first refresh: the schedule after it. -/
theorem afterFolds_65 : afterFolds 64 65 = ⟨.refresh, ⟨0, 0⟩⟩ := by
  rw [afterFolds, afterFolds_light 64 le_rfl]
  rfl

/-- **At cap `64` the light kind holds an accumulator digest after `n ≥ 66` steps.** -/
theorem accumulated_light {i : ℕ} (le : 65 ≤ i) : accumulated 64 i .light = true := by
  refine accumulated_mono 64 .light le ?_
  rw [accumulated, afterFolds_65, afterFolds_light 64 le_rfl]
  rfl

/-- **At cap `64` the light kind holds an accumulator digest exactly after `n ≥ 66` steps.** -/
theorem accumulated_light_iff (i : ℕ) : accumulated 64 i .light = true ↔ 65 ≤ i := by
  refine ⟨fun held => ?_, accumulated_light⟩
  by_contra short
  rw [accumulated_early .light i (by omega)] at held
  cases held

/-- `n` folds of the schedule from `s`, with each state's kind evaluated before the next
fold. -/
def foldsFrom (cap : ℕ) : ℕ → Schedule → Schedule
  | 0, s => s
  | n + 1, s =>
    if s.kind cap = .refresh then foldsFrom cap n (s.advance cap)
    else foldsFrom cap n (s.advance cap)

theorem foldsFrom_afterFolds (cap : ℕ) :
    ∀ n k, foldsFrom cap n (afterFolds cap k) = afterFolds cap (k + n)
  | 0, _ => rfl
  | n + 1, k => by
    rw [foldsFrom, ite_self,
      show (afterFolds cap k).advance cap = afterFolds cap (k + 1) from rfl,
      foldsFrom_afterFolds cap n (k + 1)]
    congr 1
    omega

/-- At cap `64` folds `4289` and `4290` are refresh steps: the second refreshes the refresh
slot. -/
theorem afterFolds_4290 :
    (afterFolds 64 4289).previous = .refresh ∧ (afterFolds 64 4290).previous = .refresh := by
  have before := foldsFrom_afterFolds 64 4289 0
  have after := foldsFrom_afterFolds 64 4290 0
  rw [Nat.zero_add] at before after
  rw [← before, ← after]
  decide +kernel

/-- **At cap `64` the refresh kind holds an accumulator digest after `n ≥ 4291` steps.** -/
theorem accumulated_refresh {i : ℕ} (le : 4290 ≤ i) : accumulated 64 i .refresh = true := by
  refine accumulated_mono 64 .refresh le ?_
  rw [accumulated, afterFolds_4290.1, afterFolds_4290.2]
  rfl

end ProtogaLattice.Protocols.TwoSlot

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
/-- **A digest that a refresh step wrote for a kind**: the new digest of the statement that a
refresh circuit exports at a public input and a witness with `Sat`, whose reading folds a fresh
instance of that kind. -/
def Written (Sat : CircuitKind → I.Pub → I.Wit → Prop) (kind : CircuitKind)
    (d : I.AccDigest) : Prop :=
  ∃ x w, Sat .refresh x w ∧ R.previous (R.read .refresh x w).1.running = kind ∧
    (R.exported x w).new = d

/-- One step of the extractor below a step never ends in a history. -/
theorem back_ne_history {kind : CircuitKind} {x : I.Pub} {w : I.Wit} {s : IdealWalk I}
    {ws : List T.Witness} : R.back ext kind x w s ≠ .inl (.history ws) := by
  intro h
  cases kind <;> simp only [back] at h <;> repeat' split at h
  all_goals simp at h

omit [DecidableEq I.Pub] [DecidableEq I.PendDigest] [DecidableEq I.AccDigest]
  [DecidableEq I.ExpDigest] [∀ kind, DecidableEq (I.Acc kind)] in
/-- What a step's circuit binds of the accumulator digests: a light step keeps them, and a
refresh step writes the exported statement's new digest for the kind of the instance it
folds. -/
theorem hacc_step {kind : CircuitKind} {x : I.Pub} {w : I.Wit} {U : T.Running}
    (hb : match kind with
      | .light => R.Appends (R.read kind x w).1.running U (R.read kind x w).1.fresh
      | .refresh => R.Refreshes (R.read kind x w).1.running U (R.read kind x w).1.fresh
          (R.exported x w)) :
    (kind = .light → R.hacc U = R.hacc (R.read kind x w).1.running) ∧
      (kind = .refresh → R.hacc U = Function.update (R.hacc (R.read kind x w).1.running)
        (R.previous (R.read kind x w).1.running) (some (R.exported x w).new)) := by
  cases kind with
  | light => exact ⟨fun _ => hb.2.1, fun h => by cases h⟩
  | refresh => exact ⟨fun h => (by cases h), fun _ => hb.2.2.2.1⟩

/-- **On a walk that ends in a history, the running instance at step `i + 1` holds the digests
that the schedule places.** Let every satisfying witness of a step circuit read as `Binds`
says, let `ext` turn a witness of a good certificate's new accumulator into satisfying
witnesses of its public inputs and a witness of its old accumulator, and let the default
running instance hold no accumulator digest. From step `i + 1` at a running instance `U` and a
position with `IdealWalk.Inv`, if the walk returns a history, then the schedule of `U` is the
one after `i` folds, `U` holds an accumulator digest for a kind exactly when
`accumulated cap i` says so, and each digest it holds is `Written` for its kind. -/
theorem walk_accumulated (hbind : ∀ kind x w, Sat kind x w → R.Binds kind x w)
    (hext : ∀ kind C W, Good kind C → Rel kind (I.new kind C) W →
      List.Forall₂ (Sat kind) (I.inputs kind C) (ext kind C W).1 ∧
        Rel kind (I.old kind C) (ext kind C W).2)
    (blank : ∀ kind, R.hacc R.scheme.default kind = none) (z0 : T.State) :
    ∀ (i : ℕ) (zi : T.State) (U : T.Running) (s : IdealWalk I) (ws ws' : List T.Witness),
      (∃ y, IdealWalk.Inv R Sat Rel Good U y s) →
      R.walk ext (i + 1) z0 zi U s ws = .history ws' →
      R.schedule U = afterFolds R.cap i ∧
        ∀ kind, (R.hacc U kind).isSome = accumulated R.cap i kind ∧
          ∀ d, R.hacc U kind = some d → R.Written Sat kind d := by
  intro i
  induction i with
  | zero =>
    rintro zi U s ws ws' ⟨y, inv⟩ history
    obtain ⟨w, hlast, -⟩ := inv.top
    have hsat : Sat (R.previous U) y w := inv.sat _ _ (List.mem_of_getLast? hlast)
    obtain ⟨⟨-, -, -, cases⟩, -, -, -, -⟩ := hbind _ _ _ hsat
    unfold walk at history
    rw [hlast] at history
    simp only at history
    split_ifs at history with same
    have index : (R.read (R.previous U) y w).1.iteration + 1 = 0 + 1 :=
      congrArg HashInput.iteration same
    have running : (R.read (R.previous U) y w).2.runningNext = U :=
      congrArg HashInput.running same
    rcases cases with ⟨-, -, default⟩ | ⟨later, -, -⟩
    · have based : U = R.scheme.default := running.symm.trans default
      subst based
      refine ⟨R.schedule_default, fun kind => ⟨?_, fun d held => ?_⟩⟩
      · rw [blank kind]
        rfl
      · rw [blank kind] at held
        cases held
    · omega
  | succ j ih =>
    rintro zi U s ws ws' ⟨y, inv⟩ history
    obtain ⟨w, hlast, hdrop⟩ := inv.top
    have hsat : Sat (R.previous U) y w := inv.sat _ _ (List.mem_of_getLast? hlast)
    obtain ⟨⟨-, -, -, cases⟩, -, hb, -, advances⟩ := hbind _ _ _ hsat
    unfold walk at history
    rw [hlast] at history
    simp only at history
    split_ifs at history with same zero
    · exact absurd zero (by simp)
    · have index : (R.read (R.previous U) y w).1.iteration + 1 = j + 1 + 1 :=
        congrArg HashInput.iteration same
      have running : (R.read (R.previous U) y w).2.runningNext = U :=
        congrArg HashInput.running same
      rcases cases with ⟨first, -, -⟩ | ⟨later, -, -⟩
      · omega
      have hb' := hb later
      rw [running] at hb'
      have advanced := advances later
      rw [running] at advanced
      have stepped := R.back_inv (ext := ext) hext
        (s := ⟨Function.update s.queue (R.previous U) (s.queue (R.previous U)).dropLast, s.acc,
          s.exports⟩)
        (fun k e he => by
          by_cases hk : k = R.previous U
          · subst hk
            simp only [Function.update_self] at he
            exact inv.sat _ e (List.mem_of_mem_dropLast he)
          · simp only [Function.update_of_ne hk] at he
            exact inv.sat k e he)
        (fun k => by
          by_cases hk : k = R.previous U
          · subst hk
            simpa only [Function.update_self] using hdrop
          · simpa only [Function.update_of_ne hk] using inv.pending k hk)
        inv.acc inv.exports inv.good hb'
      generalize hres : R.back ext (R.previous U) y w _ = res at stepped history
      cases res with
      | inl e =>
        subst history
        exact absurd hres R.back_ne_history
      | inr s' =>
        obtain ⟨before, digests⟩ := ih _ _ s' _ ws' ⟨_, stepped⟩ history
        have schedule : R.schedule U = afterFolds R.cap (j + 1) := by
          rw [advanced, before]
          rfl
        have previous : R.previous U = (afterFolds R.cap (j + 1)).previous := by
          rw [R.previous_schedule, schedule]
        have folded : R.previous (R.read (R.previous U) y w).1.running =
            (afterFolds R.cap j).previous := by
          rw [R.previous_schedule, before]
        obtain ⟨light, refresh⟩ := R.hacc_step hb'
        refine ⟨schedule, fun kind => ?_⟩
        rcases hkind : R.previous U with _ | _
        · rw [light hkind]
          refine ⟨?_, (digests kind).2⟩
          rw [(digests kind).1, accumulated, ← previous, hkind]
          rfl
        · rw [refresh hkind]
          by_cases same' : kind = R.previous (R.read (R.previous U) y w).1.running
          · subst same'
            rw [Function.update_self]
            refine ⟨?_, fun d held => ?_⟩
            · rw [accumulated, ← previous, hkind, ← folded]
              simp [hkind]
            · obtain rfl := Option.some.inj held
              have sat : Sat .refresh y w := hkind ▸ hsat
              exact ⟨y, w, sat, by rw [hkind], rfl⟩
          · rw [Function.update_of_ne same']
            refine ⟨?_, (digests kind).2⟩
            rw [(digests kind).1, accumulated, ← folded]
            have other : decide (R.previous (R.read (R.previous U) y w).1.running = kind) =
                false := decide_eq_false fun h => same' h.symm
            rw [other, Bool.and_false, Bool.false_or]

/-- **The digests of the last running instance of a claim that the direct close accepts, when
the extraction is a history.** Take the hypotheses of `walk_accumulated`, a claim that passes
`DirectCloseClaim.Checks` with a final proof whose exported certificates `E` open the export
digests and are good and whose accumulators' openings name witnesses. If the extraction is a
history, the last running instance `U_n` has the schedule after `n − 1` folds, and for each
kind: `U_n` holds an accumulator digest exactly when `accumulated cap (n − 1)` says so, the
digest is `Written` for the kind, and the final proof holds an accumulator with that
digest. -/
theorem directExtraction_accumulated {top : T.Running → Prop} {limit : ℕ}
    (c : DirectCloseClaim T I Open) (E : ∀ kind, List (I.Cert kind))
    (hbind : ∀ kind x w, Sat kind x w → R.Binds kind x w)
    (hext : ∀ kind C W, Good kind C → Rel kind (I.new kind C) W →
      List.Forall₂ (Sat kind) (I.inputs kind C) (ext kind C W).1 ∧
        Rel kind (I.old kind C) (ext kind C W).2)
    (blank : ∀ kind, R.hacc R.scheme.default kind = none)
    (checks : c.Checks R.toIdealState Sat top limit)
    {p : DirectCloseProof T I Open} (proof : c.proof = some p)
    (hexp : ∀ kind, chainDigest (R.expHash kind) ((E kind).map (R.stmt kind)) =
      R.exp p.running kind)
    (hC : ∀ kind, ∀ C ∈ E kind, Good kind C)
    (hL : ∀ kind a W, p.close.acc kind = some (a, W) → Rel kind a (word kind W))
    {ws : List T.Witness} (history : R.directExtraction ext word c E = .history ws) :
    R.schedule p.running = afterFolds R.cap (c.steps - 1) ∧
      ∀ kind, (R.hacc p.running kind).isSome = accumulated R.cap (c.steps - 1) kind ∧
        ∀ d, R.hacc p.running kind = some d → R.Written Sat kind d ∧
          ∃ a W, p.close.acc kind = some (a, W) ∧ R.accHash kind a = d := by
  simp only [DirectCloseClaim.Checks, proof] at checks
  obtain ⟨-, positive, -, -, hopen, hsat⟩ := checks
  obtain ⟨n, steps⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.pos_iff_ne_zero.mp positive)
  unfold directExtraction at history
  simp only [proof] at history
  rw [steps] at history
  obtain ⟨schedule, digests⟩ := R.walk_accumulated hbind hext blank c.z0 n c.zn p.running _ []
    ws ⟨_, R.directStart_inv hopen hsat hexp hC hL⟩ history
  rw [steps, Nat.succ_sub_one]
  exact ⟨schedule, fun kind => ⟨(digests kind).1, fun d held =>
    ⟨(digests kind).2 d held, hopen.acc kind d held⟩⟩⟩

end IdealScheme

open Finset Equiv ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

open ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  [Fintype K] [DecidableEq K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  {Zs : CircuitKind → CompiledStep F K c m κ k ν lam l₂ s t ρ}
  {Ds : CircuitKind → SpotDecider F c} {PD AD ED : Type} {hl : 0 < l₂}

section Sound

variable [DecidableEq PD] [DecidableEq AD] [DecidableEq ED]
  (R : IdealScheme T (idealShape Zs PD AD ED hl)) {top : T.Running → Prop}
  {C₀ : Code.LinearCode F k (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin c → F)}
  {A : OracleComp (PermQuery (Block F r c)) (Block F r c)
    ((DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry)) × (CircuitKind → List F))}

/-- **The last running instance holds the digests that the schedule places, and the final
proof holds an accumulator under each**: for a claim with a final proof `p` of `n` steps, the
schedule of `U_n` is the one after `n − 1` folds, and for each kind `U_n` holds an accumulator
digest exactly when `accumulated cap (n − 1)` says so, the digest is the new digest of the
statement that a satisfied refresh circuit exports for the kind, and `p` holds an accumulator
with that digest. -/
def Accumulated
    (claim : DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds)) : Prop :=
  ∀ p, claim.proof = some p →
    R.schedule p.running = afterFolds R.cap (claim.steps - 1) ∧
      ∀ kind, (R.hacc p.running kind).isSome = accumulated R.cap (claim.steps - 1) kind ∧
        ∀ d, R.hacc p.running kind = some d →
          R.Written (fun kind (x : Fin κ → F) (w : Fin k → F) =>
            (Zs kind).step.system.Sat x w) kind d ∧
          ∃ a W, p.close.acc kind = some (a, W) ∧ R.accHash kind a = d

omit [Fintype K] in
/-- **Off both kinds' bad events, a claim that the ideal direct close accepts at given
positions and whose extraction is a history is `Accumulated`**, when each of its spot openings
is anchored on the adversary's trace and the default running instance holds no accumulator
digest. The hypotheses on the trees and the bad events are those of
`coinExtractionOf_valid`. -/
theorem coinExtractionOf_accumulated {limit : ℕ}
    (hbind : ∀ kind (x : Fin κ → F) (w : Fin k → F),
      (Zs kind).step.system.Sat x w → R.Binds kind x w)
    (blank : ∀ kind, R.hacc R.scheme.default kind = none)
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
          ((A.run (answer σ)).2 kind))
    {ws : List T.Witness}
    (history : directExtractionOf R C₀ ec ((logGame A (coinCheckM bound)).trace (answer σ))
      (A.run (answer σ)).1 = .history ws) :
    Accumulated R (A.run (answer σ)).1.1 := by
  obtain ⟨checks, hexp, hrun⟩ := hacc
  have htr : ∀ e ∈ (logGame A (coinCheckM bound)).trace (answer σ),
      e.2 = answer σ e.1 := fun e he => OracleComp.eq_of_mem_trace he
  intro p proof
  obtain ⟨hC, hL⟩ := coin_good_of_not_bad hfl hfn hal han had har haa proof hrun hgood hesc
    (anchored p proof)
  exact R.directExtraction_accumulated
    (Sat := fun kind (x : Fin κ → F) (w : Fin k → F) => (Zs kind).step.system.Sat x w)
    (Rel := fun kind => (Zs kind).AccNear ((logGame A (coinCheckM bound)).trace (answer σ)))
    (Good := fun kind => (Zs kind).EntryGood C₀ ec σ
      ((logGame A (coinCheckM bound)).trace (answer σ)))
    _ _ hbind (fun kind C W hC hW => idealExtract_sat htr hC hW) blank checks proof
    (hexp p proof) hC hL history

omit [Fintype K] in
open Classical in
/-- **The count over the permutations.** Against an adversary of at most `Q` permutation
queries that outputs a claim with each kind's exported certificates and each kind's list of
elements, count the permutations on which the ideal direct close accepts at the positions of
the lists, each spot opening is anchored on the adversary's trace, and the extraction from the
trace of the adversary followed by the verifier's calls is not valid, or is a history while
the claim is not `Accumulated`. Their share is at most `coinError` at
`Q + coinCloseCalls r bound` queries: the bound of `coinClose_knowledgeSound_trace`, for an
event that holds its event. The hypotheses are those of that theorem and `blank`. -/
theorem coinClose_accumulated_trace (Col : HashInput T → HashInput T → Prop)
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
    (blank : ∀ kind, R.hacc R.scheme.default kind = none)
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
        ¬ ((directExtractionOf R C₀ ec ((logGame A (coinCheckM bound)).trace (answer σ))
            (A.run (answer σ)).1).Valid R.toIdealState Col
              (A.run (answer σ)).1.1.statement ∧
          ∀ ws, directExtractionOf R C₀ ec ((logGame A (coinCheckM bound)).trace (answer σ))
            (A.run (answer σ)).1 = .history ws → Accumulated R (A.run (answer σ)).1.1)} : ℝ) ≤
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
        ¬ ((directExtractionOf R C₀ ec ((logGame A (coinCheckM bound)).trace (answer σ))
            (A.run (answer σ)).1).Valid R.toIdealState Col
              (A.run (answer σ)).1.1.statement ∧
          ∀ ws, directExtractionOf R C₀ ec ((logGame A (coinCheckM bound)).trace (answer σ))
            (A.run (answer σ)).1 = .history ws → Accumulated R (A.run (answer σ)).1.1)) ⊆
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
    have light : ∀ kind, ¬ (Zs kind).PicksFirstBad C₀ ec roots A (coinCheckM bound)
        (coinExports kind) (bound kind) σ := fun kind => by
      cases kind
      exacts [hnot.1.1, hnot.2.1]
    have escapes : ∀ kind, ¬ TraceEscapes ((Zs kind).coinEsc roots) []
        ((logGame A (coinCheckM bound)).trace (answer σ)) := fun kind => by
      cases kind
      exacts [hnot.1.2, hnot.2.2]
    exact hbad ⟨coinExtractionOf_valid R Col G hbind good htop col hfl hfn hal han had har haa
        hacc light escapes hanch,
      fun ws history => coinExtractionOf_accumulated R hbind blank hfl hfn hal han had har haa
        hacc light escapes hanch history⟩
  have hcard := (card_le_card hsub).trans ((card_union_le _ _).trans
    (Nat.add_le_add (card_union_le _ _) (card_union_le _ _)))
  have hcast := (Nat.cast_le (α := ℝ)).mpr hcard
  push_cast at hcast
  have hl' := hescape .light
  have hr' := hescape .refresh
  rw [coinError, add_mul, add_mul, add_mul]
  linarith

end Sound

end ProtogaLattice.Protocols.IVC
