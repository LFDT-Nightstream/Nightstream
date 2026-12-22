import ProtogaLattice.Implementation.Compression.Key.Binding
import ProtogaLattice.Proofs.Transcript.FiatShamir.Permutation
import ProtogaLattice.Spec.Security.Oracle.Oracle

/-!
# DR-008 duplex separation for the two fresh-only wire kinds
-/

namespace ProtogaLattice.Exec.IVC.Lane.DirectFile

open Finset Circuit CompressionKey CompressedArgument CompressedTranscript Fin.CommRing

local notation "Q" => Params.v1Modulus

/-! ### Diverged sponge states -/

/-- Two sponge states at the same positions with different permutation states. -/
def Diverged (st st' : Duplex.State Q) : Prop :=
  st.absorbPos = st'.absorbPos ∧ st.squeezePos = st'.squeezePos ∧ st.block ≠ st'.block

theorem Diverged.ne {st st' : Duplex.State Q} (h : Diverged st st') : st ≠ st' :=
  fun heq => h.2.2 (congrArg RoK.DState.block heq)

private theorem diverged_mk {blk blk' : Duplex.Block Q} (hb : blk ≠ blk') (a s : Fin 13) :
    Diverged ⟨blk, a, s⟩ ⟨blk', a, s⟩ :=
  ⟨rfl, rfl, hb⟩

private theorem diverged_cases {st st' : Duplex.State Q} (h : Diverged st st') :
    ∃ (blk blk' : Duplex.Block Q) (a s : Fin 13),
      blk ≠ blk' ∧ st = ⟨blk, a, s⟩ ∧ st' = ⟨blk', a, s⟩ := by
  obtain ⟨blk, a, s⟩ := st
  obtain ⟨blk', a', s'⟩ := st'
  obtain ⟨ha, hs, hb⟩ := h
  dsimp only at ha hs hb
  subst ha hs
  exact ⟨blk, blk', a, s, hb, rfl, rfl⟩

private theorem permute_ne {blk blk' : Duplex.Block Q} (h : blk ≠ blk') :
    (Duplex.v1 (q := Q)).permute blk ≠ (Duplex.v1 (q := Q)).permute blk' :=
  fun heq => h (Poseidon2.Pinned.bijective.1 heq)

private theorem addAt_of_lt (blk : Duplex.Block Q) (a s : Fin 13) (x : Fin Q)
    (hlt : a.val < 12) :
    RoK.Duplex.addAt (⟨blk, a, s⟩ : Duplex.State Q) x =
      ⟨(Function.update blk.1 ⟨a.val, hlt⟩ (blk.1 ⟨a.val, hlt⟩ + x), blk.2),
        ⟨a.val + 1, Nat.succ_lt_succ hlt⟩, s⟩ := by
  unfold RoK.Duplex.addAt
  exact dite_eq_left hlt

private theorem addAt_of_not_lt (blk : Duplex.Block Q) (a s : Fin 13) (x : Fin Q)
    (hlt : ¬ a.val < 12) :
    RoK.Duplex.addAt (⟨blk, a, s⟩ : Duplex.State Q) x = ⟨blk, a, s⟩ := by
  unfold RoK.Duplex.addAt
  exact dite_eq_right hlt

private theorem addAt_mk_diverged {blk blk' : Duplex.Block Q} (hb : blk ≠ blk') (a s : Fin 13)
    (x : Fin Q) :
    Diverged (RoK.Duplex.addAt (⟨blk, a, s⟩ : Duplex.State Q) x)
      (RoK.Duplex.addAt (⟨blk', a, s⟩ : Duplex.State Q) x) := by
  by_cases hlt : a.val < 12
  · rw [addAt_of_lt blk a s x hlt, addAt_of_lt blk' a s x hlt]
    refine diverged_mk (fun heq => hb ?_) _ _
    have hfst := congrArg Prod.fst heq
    have hsnd := congrArg Prod.snd heq
    have h2 : blk.2 = blk'.2 := hsnd
    have h1 : blk.1 = blk'.1 := by
      funext j
      have hj : Function.update blk.1 ⟨a.val, hlt⟩ (blk.1 ⟨a.val, hlt⟩ + x) j =
          Function.update blk'.1 ⟨a.val, hlt⟩ (blk'.1 ⟨a.val, hlt⟩ + x) j := congrFun hfst j
      by_cases hji : j = ⟨a.val, hlt⟩
      · subst hji
        rw [Function.update_self, Function.update_self] at hj
        exact add_right_cancel hj
      · rwa [Function.update_of_ne hji, Function.update_of_ne hji] at hj
    exact Prod.ext h1 h2
  · rw [addAt_of_not_lt blk a s x hlt, addAt_of_not_lt blk' a s x hlt]
    exact diverged_mk hb a s

private theorem addAt_mk_ne (blk : Duplex.Block Q) (a s : Fin 13) (hlt : a.val < 12)
    {x x' : Fin Q} (hx : x ≠ x') :
    Diverged (RoK.Duplex.addAt (⟨blk, a, s⟩ : Duplex.State Q) x)
      (RoK.Duplex.addAt (⟨blk, a, s⟩ : Duplex.State Q) x') := by
  rw [addAt_of_lt blk a s x hlt, addAt_of_lt blk a s x' hlt]
  refine diverged_mk (fun heq => hx ?_) _ _
  have hfst := congrArg Prod.fst heq
  have hj : Function.update blk.1 ⟨a.val, hlt⟩ (blk.1 ⟨a.val, hlt⟩ + x) ⟨a.val, hlt⟩ =
      Function.update blk.1 ⟨a.val, hlt⟩ (blk.1 ⟨a.val, hlt⟩ + x') ⟨a.val, hlt⟩ :=
    congrFun hfst _
  rw [Function.update_self, Function.update_self] at hj
  exact add_left_cancel hj

private theorem absorbV_mk (blk : Duplex.Block Q) (a s : Fin 13) (x : Fin Q) :
    absorbV (⟨blk, a, s⟩ : Duplex.State Q) x =
      if a = Fin.last 12 then
        RoK.Duplex.addAt (⟨(Duplex.v1 (q := Q)).permute blk, 0, s⟩ : Duplex.State Q) x
      else RoK.Duplex.addAt (⟨blk, a, s⟩ : Duplex.State Q) x :=
  rfl

theorem absorbV_diverged {st st' : Duplex.State Q} (h : Diverged st st') (x : Fin Q) :
    Diverged (absorbV st x) (absorbV st' x) := by
  obtain ⟨blk, blk', a, s, hb, rfl, rfl⟩ := diverged_cases h
  rw [absorbV_mk, absorbV_mk]
  by_cases hlast : a = Fin.last 12
  · rw [ite_eq_left hlast, ite_eq_left hlast]
    exact addAt_mk_diverged (permute_ne hb) 0 s x
  · rw [ite_eq_right hlast, ite_eq_right hlast]
    exact addAt_mk_diverged hb a s x

/-- Absorbing different elements into one state gives diverged states. -/
theorem absorbV_ne (st : Duplex.State Q) {x x' : Fin Q} (hx : x ≠ x') :
    Diverged (absorbV st x) (absorbV st x') := by
  obtain ⟨blk, a, s⟩ := st
  rw [absorbV_mk, absorbV_mk]
  by_cases hlast : a = Fin.last 12
  · rw [ite_eq_left hlast, ite_eq_left hlast]
    exact addAt_mk_ne _ 0 s (by decide) hx
  · rw [ite_eq_right hlast, ite_eq_right hlast]
    have hval : a.val ≠ 12 := fun hv => hlast (Fin.ext hv)
    exact addAt_mk_ne blk a s (by omega) hx

theorem foldl_absorbV_diverged (xs : List (Fin Q)) :
    ∀ {st st' : Duplex.State Q}, Diverged st st' →
      Diverged (xs.foldl absorbV st) (xs.foldl absorbV st') := by
  induction xs with
  | nil => exact fun h => h
  | cons x xs ih => exact fun h => ih (absorbV_diverged h x)

theorem absorbS_diverged {st st' : Duplex.State Q} (h : Diverged st st') (xs : List (Fin Q)) :
    Diverged (absorbS st xs) (absorbS st' xs) := by
  obtain ⟨ha, _, hb⟩ := foldl_absorbV_diverged xs h
  exact ⟨ha, rfl, hb⟩

private theorem readAt_mk_diverged {blk blk' : Duplex.Block Q} (hb : blk ≠ blk') (a s : Fin 13) :
    Diverged (RoK.Duplex.readAt (⟨blk, a, s⟩ : Duplex.State Q)).2
      (RoK.Duplex.readAt (⟨blk', a, s⟩ : Duplex.State Q)).2 := by
  unfold RoK.Duplex.readAt
  by_cases hlt : s.val < 12
  · rw [dite_eq_left hlt, dite_eq_left hlt]
    exact diverged_mk hb a _
  · rw [dite_eq_right hlt, dite_eq_right hlt]
    exact diverged_mk hb a s

private theorem squeezeV_mk (blk : Duplex.Block Q) (a s : Fin 13) :
    squeezeV (⟨blk, a, s⟩ : Duplex.State Q) =
      if s = Fin.last 12 then
        RoK.Duplex.readAt (⟨(Duplex.v1 (q := Q)).permute blk, 0, 0⟩ : Duplex.State Q)
      else RoK.Duplex.readAt (⟨blk, a, s⟩ : Duplex.State Q) :=
  rfl

theorem squeezeV_diverged {st st' : Duplex.State Q} (h : Diverged st st') :
    Diverged (squeezeV st).2 (squeezeV st').2 := by
  obtain ⟨blk, blk', a, s, hb, rfl, rfl⟩ := diverged_cases h
  rw [squeezeV_mk, squeezeV_mk]
  by_cases hlast : s = Fin.last 12
  · rw [ite_eq_left hlast, ite_eq_left hlast]
    exact readAt_mk_diverged (permute_ne hb) 0 0
  · rw [ite_eq_right hlast, ite_eq_right hlast]
    exact readAt_mk_diverged hb a s

/-- Absorbing different single elements into one state gives diverged states. -/
theorem absorbS_singleton_ne (st : Duplex.State Q) {x x' : Fin Q} (hx : x ≠ x') :
    Diverged (absorbS st [x]) (absorbS st [x']) := by
  obtain ⟨ha, _, hb⟩ := absorbV_ne st hx
  show Diverged { absorbV st x with squeezePos := Fin.last 12 }
    { absorbV st x' with squeezePos := Fin.last 12 }
  exact ⟨ha, rfl, hb⟩

theorem squeezeVs_diverged (k : ℕ) :
    ∀ {st st' : Duplex.State Q}, Diverged st st' →
      Diverged (squeezeVs st k).2 (squeezeVs st' k).2 := by
  induction k with
  | zero => exact fun h => h
  | succ k ih => exact fun h => ih (squeezeV_diverged h)

/-- Every sequence of sponge operations keeps two diverged states diverged. -/
theorem opsV_diverged (ops : List (RoK.SpongeOp (Fin Q))) :
    ∀ {st st' : Duplex.State Q}, Diverged st st' →
      Diverged (opsV st ops).2 (opsV st' ops).2 := by
  induction ops with
  | nil => exact fun h => h
  | cons op ops ih =>
    intro st st' h
    cases op with
    | absorb xs => exact ih (absorbS_diverged h xs)
    | squeeze k => exact ih (squeezeVs_diverged k h)

theorem vk1_start_eq (p : Profile) (key : KeyRecord) (runs : List (List Word))
    (a b : Word) (w : Bytes) :
    startVersion .vk1 p key runs a w = startVersion .vk1 p key runs b w := rfl

/-- The operation pattern, and so the domain tag, does not depend on the wire kind's value. -/
theorem freshOnlyOps_pattern (key : KeyRecord) (runs : List (List Word)) (kind kind' : Word)
    (commitment : Bytes) (rest : List Operation) :
    (freshOnlyOps key runs kind commitment ++ rest).map Operation.pattern =
      (freshOnlyOps key runs kind' commitment ++ rest).map Operation.pattern := by
  simp only [freshOnlyOps, startOps, List.map_append, List.map_cons, List.map_nil, Operation.pattern,
    List.length_cons, List.length_nil]

/-- The absorbed operations determine the wire kind. -/
theorem freshOnlyOps_sponge_injective (key : KeyRecord) (runs : List (List Word)) {kind kind' : Word}
    (commitment : Bytes)
    (h : (freshOnlyOps key runs kind commitment).map Operation.sponge =
      (freshOnlyOps key runs kind' commitment).map Operation.sponge) : kind = kind' := by
  simp only [freshOnlyOps, startOps, List.map_append, List.map_cons, List.map_nil, Operation.sponge,
    List.append_cancel_right_eq, List.append_cancel_left_eq, List.cons.injEq, RoK.SpongeOp.absorb.injEq, and_true] at h
  exact h

/-- **Wire-kind separation.** Different wire kinds give diverged sponge states after the v2
fresh-only start, for the same key, runs and commitment. -/
theorem freshOnlyStart_diverged (p : Profile) (key : KeyRecord) (runs : List (List Word))
    {kind kind' : Word} (hk : kind ≠ kind') (commitment : Bytes) :
    Diverged (freshOnlyStart p key runs kind commitment)
      (freshOnlyStart p key runs kind' commitment) := by
  unfold freshOnlyStart startVersion freshOnlyKeyTag
  dsimp only
  rw [freshOnlyOps_pattern key runs kind kind' commitment]
  simp only [runFrom, freshOnlyOps, startOps, List.map_append, List.map_cons, List.map_nil,
    Operation.sponge, opsV_append, opsV]
  exact absorbS_diverged (absorbS_singleton_ne _ hk) _

/-- **Kind-16 and kind-17 transcripts never merge.** After every common continuation of the
transcript the two sponge states are diverged, so in particular different. -/
theorem freshOnly_never_merges (p : Profile) (key : KeyRecord) (runs : List (List Word))
    {kind kind' : Word} (hk : kind ≠ kind') (commitment : Bytes) (ops : List Operation) :
    Diverged (runFrom (freshOnlyStart p key runs kind commitment) ops).2
      (runFrom (freshOnlyStart p key runs kind' commitment) ops).2 :=
  opsV_diverged _ (freshOnlyStart_diverged p key runs hk commitment)

/-- Wire kinds 16 and 17 are different words. -/
theorem wire_kind_16_ne_17 : (Fin.ofNat Q 16 : Word) ≠ Fin.ofNat Q 17 := by decide

/-! ### The swap in the random-oracle model -/

/-- For different oracle points `t ≠ t'`, the answer at `t'` lands in a set chosen from the answer
at `t`, of at most `b` answers, on at most a `b / |F|` fraction of the oracles. -/
theorem rom_swap_le {T F : Type*} [Fintype T] [DecidableEq T] [Fintype F] [DecidableEq F]
    {t t' : T} (hne : t ≠ t') (acc : F → Finset F) (b : ℕ) (hb : ∀ u, (acc u).card ≤ b) :
    #{O : T → F | O t' ∈ acc (O t)} * Fintype.card F ≤ b * Fintype.card (T → F) := by
  have hquery : (RoK.OracleComp.query t' fun u : F => RoK.OracleComp.pure u).QueryBound 1 :=
    .query fun u => .pure u 0
  have h := RoK.card_escapes_le
    (fun (s : T) (O : T → F) => if s = t' then acc (O t) else ∅)
    (fun s O v => by
      by_cases hs : s = t'
      · subst hs
        simp only [ite_true, Function.update_of_ne hne]
      · simp only [ite_eq_right hs])
    (b := b) (fun s O => by
      by_cases hs : s = t'
      · simp only [ite_eq_left hs, hb]
      · simp only [ite_eq_right hs, card_empty, Nat.zero_le])
    hquery
  rw [one_mul] at h
  refine le_trans (Nat.mul_le_mul_right _ (card_le_card fun O hO => ?_)) h
  rw [mem_filter] at hO ⊢
  refine ⟨hO.1, Or.inl ?_⟩
  simp only [ite_true]
  exact hO.2

end ProtogaLattice.Exec.IVC.Lane.DirectFile
