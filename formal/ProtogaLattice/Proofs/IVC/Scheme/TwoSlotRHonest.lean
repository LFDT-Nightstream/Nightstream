import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotR
import ProtogaLattice.Proofs.Folding.TwoSlot.SchedulePending

/-!
# Variant R: the honest prover's books follow the state

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).
Bookkeeping for the honest prover of `Spec.IVC.Scheme.TwoSlotR`: no circuit, no certificate's
correctness and no completeness statement.

* `ofFn_family`: a list of `width` members is its own family.
* `ProverState.Tracks`: the fresh instance has the kind the schedule expects and the public
  input of its assignment, both depths are within the cap, and each kind's book has as many
  pending instances as its slot's depth, with the pending, accumulator and export digests of
  the side state.
* `latticeFold_schedule`, `fold_light`, `fold_refresh`: the honest fold by kind.
* `first_tracks`, `advance_tracks`, `run_tracks`: **the honest prover's books follow the state
  along every run.**
* `length_refresh_set`: **at a refresh fold the honest prover certifies exactly `cap + 1` step
  instances**, so at a certificate width of `cap + 1` no member is repeated.
* `refreshChecks_of_tracks`: at a refresh fold, the statement of a certificate on the family of
  the pending instances with the folded one, and on the book's accumulator, passes
  `RefreshChecks`.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

/-- A list of `width` members is its own family. -/
theorem ofFn_family {α : Type} {width : ℕ} {l : List α} (h : l.length = width) (d : α) :
    List.ofFn (family width l d) = l := by
  refine List.ext_getElem (by rw [List.length_ofFn, h]) fun i hi hi' => ?_
  rw [List.getElem_ofFn, family, show min i (l.length - 1) = i by omega,
    List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi', Option.getD_some]

namespace VariantR

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.Code

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
  [Fact (NonSquare q r)] [NeZero N]

/-- **The honest prover's books follow the state.** The fresh instance has the kind of the
circuit that ran last and the public input of its assignment. Both depths are within the cap.
Each kind's book has as many pending instances as that kind's slot has depth; their public
inputs open the kind's pending digest; the kind's accumulator digest is the digest of the
book's accumulator, and there is none when the book has none; and the statements of the book's
certificates open the kind's export digest. -/
structure ProverState.Tracks (ps : R.ProverState) : Prop where
  kind : ps.fresh.kind = ps.running.1.schedule.previous
  fresh : pub ps.fresh = (R.entryOf ps.fresh.kind ps.z).1
  within : ps.running.1.schedule.within X.cap
  count : ∀ kind, (ps.book kind).pending.length = ps.running.1.schedule.depths.get kind
  pending : ∀ kind, chainDigest R.pendHash ((ps.book kind).pending.map Prod.fst) =
    ps.running.2.pend.get kind
  acc : ∀ kind, ps.running.2.hacc.get kind =
    (ps.book kind).acc.map fun aW => R.accHash kind aW.1
  exports : ∀ kind, chainDigest (R.expHash kind) ((ps.book kind).exports.map R.stmt) =
    ps.running.2.exp.get kind

variable (H : TwoSlot.Prover X.shape) (G : R.Certifier) (lay : ∀ kind, R.Layout kind)
  (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)

/-- The honest lattice fold advances the schedule. -/
theorem latticeFold_schedule (ps : R.ProverState) :
    (R.latticeFold H ps).2.1.schedule = ps.running.1.schedule.advance X.cap := by
  simp only [latticeFold, Prover.fold]
  split <;> rfl

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The honest fold at a light step: the blank statement, and the folded instance joins the
book of its kind. -/
theorem fold_light {ps : R.ProverState} (h : ps.running.1.schedule.kind X.cap = .light) :
    R.fold G O ps = (R.blankStmt,
      Function.update ps.book ps.running.1.schedule.previous
        ⟨(ps.book ps.running.1.schedule.previous).pending ++
            [R.entryOf ps.running.1.schedule.previous ps.z],
          (ps.book ps.running.1.schedule.previous).acc,
          (ps.book ps.running.1.schedule.previous).exports⟩) := by
  simp only [fold, h]

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The honest fold at a refresh step: the statement of the certificate over the pending
instances of the refreshed kind with the folded one, and that kind's book after it. -/
theorem fold_refresh {ps : R.ProverState} (h : ps.running.1.schedule.kind X.cap = .refresh) :
    R.fold G O ps =
      (R.stmt ((ps.book ps.running.1.schedule.previous).certify G O
          ((ps.book ps.running.1.schedule.previous).pending ++
            [R.entryOf ps.running.1.schedule.previous ps.z])).1,
      Function.update ps.book ps.running.1.schedule.previous
        ((ps.book ps.running.1.schedule.previous).certify G O
          ((ps.book ps.running.1.schedule.previous).pending ++
            [R.entryOf ps.running.1.schedule.previous ps.z])).2) := by
  simp only [fold, h]

/-- The books are empty and follow the state after the base step. -/
theorem first_tracks (z0 : X.shape.State) (ω : X.shape.Witness) :
    (R.first H lay z0 ω).Tracks R where
  kind := rfl
  fresh := rfl
  within := fun slot => by cases slot <;> exact Nat.zero_le _
  count := fun kind => by cases kind <;> rfl
  pending := fun kind => by cases kind <;> rfl
  acc := fun kind => by cases kind <;> rfl
  exports := fun kind => by
    show chainDigest (R.expHash kind) [] = R.init.exp.get kind
    cases kind <;> simp only [chainDigest, List.foldl_nil, init, Slots.get]

/-- **A step of the honest prover keeps the books following the state.** -/
theorem advance_tracks (z0 : X.shape.State) (i : ℕ) {ps : R.ProverState} (h : ps.Tracks R)
    (ω : X.shape.Witness) : (R.advance H G lay O z0 i ps ω).Tracks R := by
  have hsched := R.latticeFold_schedule H ps
  have hpub : pub ps.fresh = (R.entryOf ps.running.1.schedule.previous ps.z).1 := by
    rw [← h.kind]
    exact h.fresh
  cases hkind : ps.running.1.schedule.kind X.cap with
  | light =>
    refine ⟨?_, rfl, ?_, fun kind => ?_, fun kind => ?_, fun kind => ?_, fun kind => ?_⟩
    · show ps.running.1.schedule.kind X.cap = (R.latticeFold H ps).2.1.schedule.previous
      rw [hsched]
      rfl
    · show (R.latticeFold H ps).2.1.schedule.within X.cap
      rw [hsched]
      exact Schedule.bounded _ _ h.within
    · show ((R.fold G O ps).2 kind).pending.length =
        (R.latticeFold H ps).2.1.schedule.depths.get kind
      rw [hsched, R.fold_light G O hkind]
      dsimp only
      by_cases hk : kind = ps.running.1.schedule.previous
      · subst hk
        rw [Function.update_self, Schedule.advance_light hkind, List.length_append, h.count]
        rfl
      · rw [Function.update_of_ne hk, Schedule.unchanged _ _ _ hk, h.count]
    · show chainDigest R.pendHash (((R.fold G O ps).2 kind).pending.map Prod.fst) =
        (R.next ps.running.1 ps.running.2 ps.fresh (R.fold G O ps).1).pend.get kind
      rw [R.next_light hkind, R.fold_light G O hkind]
      dsimp only
      by_cases hk : kind = ps.running.1.schedule.previous
      · subst hk
        rw [Function.update_self, Slots.selected, List.map_append, List.map_singleton,
          chainDigest_concat, h.pending, hpub]
      · rw [Function.update_of_ne hk, Slots.inactive _ _ _ _ hk, h.pending]
    · show (R.next ps.running.1 ps.running.2 ps.fresh (R.fold G O ps).1).hacc.get kind =
        ((R.fold G O ps).2 kind).acc.map fun aW => R.accHash kind aW.1
      rw [R.next_light hkind, R.fold_light G O hkind]
      dsimp only
      by_cases hk : kind = ps.running.1.schedule.previous
      · subst hk
        rw [Function.update_self, h.acc]
      · rw [Function.update_of_ne hk, h.acc]
    · show chainDigest (R.expHash kind) (((R.fold G O ps).2 kind).exports.map R.stmt) =
        (R.next ps.running.1 ps.running.2 ps.fresh (R.fold G O ps).1).exp.get kind
      rw [R.next_light hkind, R.fold_light G O hkind]
      dsimp only
      by_cases hk : kind = ps.running.1.schedule.previous
      · subst hk
        rw [Function.update_self, h.exports]
      · rw [Function.update_of_ne hk, h.exports]
  | refresh =>
    refine ⟨?_, rfl, ?_, fun kind => ?_, fun kind => ?_, fun kind => ?_, fun kind => ?_⟩
    · show ps.running.1.schedule.kind X.cap = (R.latticeFold H ps).2.1.schedule.previous
      rw [hsched]
      rfl
    · show (R.latticeFold H ps).2.1.schedule.within X.cap
      rw [hsched]
      exact Schedule.bounded _ _ h.within
    · show ((R.fold G O ps).2 kind).pending.length =
        (R.latticeFold H ps).2.1.schedule.depths.get kind
      rw [hsched, R.fold_refresh G O hkind]
      dsimp only
      by_cases hk : kind = ps.running.1.schedule.previous
      · subst hk
        rw [Function.update_self, Schedule.advance_refresh hkind]
        rfl
      · rw [Function.update_of_ne hk, Schedule.unchanged _ _ _ hk, h.count]
    · show chainDigest R.pendHash (((R.fold G O ps).2 kind).pending.map Prod.fst) =
        (R.next ps.running.1 ps.running.2 ps.fresh (R.fold G O ps).1).pend.get kind
      rw [R.next_refresh hkind, R.fold_refresh G O hkind]
      dsimp only
      by_cases hk : kind = ps.running.1.schedule.previous
      · subst hk
        rw [Function.update_self, Slots.selected]
        rfl
      · rw [Function.update_of_ne hk, Slots.inactive _ _ _ _ hk, h.pending]
    · show (R.next ps.running.1 ps.running.2 ps.fresh (R.fold G O ps).1).hacc.get kind =
        ((R.fold G O ps).2 kind).acc.map fun aW => R.accHash kind aW.1
      rw [R.next_refresh hkind, R.fold_refresh G O hkind]
      dsimp only
      by_cases hk : kind = ps.running.1.schedule.previous
      · subst hk
        rw [Function.update_self, Slots.selected]
        rfl
      · rw [Function.update_of_ne hk, Slots.inactive _ _ _ _ hk, h.acc]
    · show chainDigest (R.expHash kind) (((R.fold G O ps).2 kind).exports.map R.stmt) =
        (R.next ps.running.1 ps.running.2 ps.fresh (R.fold G O ps).1).exp.get kind
      rw [R.next_refresh hkind, R.fold_refresh G O hkind]
      dsimp only
      by_cases hk : kind = ps.running.1.schedule.previous
      · subst hk
        rw [Function.update_self, Slots.selected]
        show chainDigest _ ((_ ++ [_]).map _) = _
        rw [List.map_append, List.map_singleton, chainDigest_concat, h.exports]
        rfl
      · rw [Function.update_of_ne hk, Slots.inactive _ _ _ _ hk, h.exports]

/-- **The honest prover's books follow the state along every run.** -/
theorem run_tracks (z0 : X.shape.State) :
    ∀ (ωs : List X.shape.Witness) (i : ℕ) (ps : R.ProverState), ps.Tracks R →
      (R.run H G lay O z0 i ps ωs).Tracks R
  | [], _, _, h => h
  | ω :: ωs, i, _, h => run_tracks z0 ωs (i + 1) _ (R.advance_tracks H G lay O z0 i h ω)

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **At a refresh fold the honest prover certifies exactly `cap + 1` step instances**: the
pending ones of the refreshed kind and the one it folds. -/
theorem length_refresh_set {ps : R.ProverState} (h : ps.Tracks R)
    (hkind : ps.running.1.schedule.kind X.cap = .refresh) :
    ((ps.book ps.running.1.schedule.previous).pending ++
      [R.entryOf ps.running.1.schedule.previous ps.z]).length = X.cap + 1 := by
  rw [List.length_append, List.length_singleton, h.count]
  have hge := (Schedule.kind_refresh_iff _ X.cap).mp hkind
  have hle : ps.running.1.schedule.activeDepth ≤ X.cap := h.within _
  show ps.running.1.schedule.activeDepth + 1 = X.cap + 1
  omega

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The statement of the honest certificate of a refresh fold passes the refresh circuit's
checks**, at a certificate width of `cap + 1`: for a certificate that holds the family of the
pending instances of the refreshed kind with the folded one, and the book's accumulator in its
first old place when the book has one, the statement's pending digest is the pending digest
with the folded instance's public input appended, and its old digest is the kind's accumulator
digest. -/
theorem refreshChecks_of_tracks {ps : R.ProverState} (h : ps.Tracks R)
    (hkind : ps.running.1.schedule.kind X.cap = .refresh)
    (hwidth : (R.steps ps.running.1.schedule.previous).fresh.width = X.cap + 1)
    {C : R.Cert ps.running.1.schedule.previous}
    (hxs : C.1.xs =
      family _ (((ps.book ps.running.1.schedule.previous).pending ++
        [R.entryOf ps.running.1.schedule.previous ps.z]).map Prod.fst) 0)
    (hold : ∀ aW, (ps.book ps.running.1.schedule.previous).acc = some aW →
      R.certOld C = aW.1) :
    R.RefreshChecks ps.running ps.fresh (R.stmt C) := by
  have hpub : pub ps.fresh = (R.entryOf ps.running.1.schedule.previous ps.z).1 := by
    rw [← h.kind]
    exact h.fresh
  refine ⟨?_, fun d hd => ?_⟩
  · show chainDigest R.pendHash (R.certInputs C) = _
    rw [certInputs, hxs, ofFn_family (by
      rw [List.length_map, R.length_refresh_set h hkind, hwidth]), List.map_append,
      List.map_singleton, chainDigest_concat, h.pending, hpub]
  · rw [h.acc] at hd
    cases hacc : (ps.book ps.running.1.schedule.previous).acc with
    | none => rw [hacc] at hd; simp at hd
    | some aW =>
      rw [hacc, Option.map_some, Option.some.injEq] at hd
      show R.accHash _ (R.certOld C) = d
      rw [hold aW hacc, hd]

end VariantR

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
