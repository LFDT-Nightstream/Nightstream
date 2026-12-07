import ProtogaLattice.Proofs.Compression.Akita.Terminal.Certificates.Validation

/-! # Terminal opening loss against a fixed reference family

Akita Lemma 10.28 and Proposition 10.29. A reference consists of five checked sibling pairs.
The counts use the same scalar strategy, group prefix function, and loaded matrix. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalReference
open CompressedArgument AkitaTerminalCertificates AkitaTerminalSourceTable AkitaTerminalCheck AkitaTerminalSources
  AkitaTensorSources AkitaTerminalDensity AkitaTerminalGroupDensity AkitaTerminalUniform AkitaTerminalPacking
  AkitaTerminalColumns AkitaTerminalInterpolation AkitaRecursiveExtension Compression.Lib Finset
attribute [local instance] Circuit.fact_nonSquare_v1

structure Reference (f : Fixed) (budget : Nat) where
  family : Family
  checked : ∀ k, (family k).Checked budget k
  shared : Shared family
  carried : (anchor family).pre.tPrefix = f.tPrefix
  digest : (anchor family).pre.tDigest = f.tDigest

def Reference.source {f : Fixed} {budget : Nat} (ref : Reference f budget) := fun k => (ref.family k).block k

theorem checked_path {f : Fixed} {budget : Nat} {C : Finset Ring} {p : ScalarPath}
    {leaf : Family} (cert : Leaf f budget C p.1 p.2 leaf) (ref : Reference f budget)
    (A : Matrix) (loaded : loadMatrix budget = some A) (safe : scan A ref.family [ref.family,leaf] = none) :
    CheckedAt ref.source f.tail f.head f.a f.b f.strategy budget p.1 p.2 := by
  have no := (scan_none ..).mp safe
  have thisLeaf := no leaf (by simp)
  have base := no ref.family (by simp)
  have eqBlock (k : Fin 5) : (leaf k).block k = ref.source k := by
    obtain ⟨B,key,res⟩ := AkitaRegisteredRadius.verified (leaf k) (ref.family k) budget k (cert.checked k) (ref.checked k)
      (((cert.shared).tPrefix k).trans (cert.prefixT.trans (ref.carried.symm.trans ((ref.shared).tPrefix k).symm)))
      (((cert.shared).tDigest k).trans (cert.tagT.trans (ref.digest.symm.trans ((ref.shared).tDigest k).symm)))
    cases Option.some.inj (loaded.symm.trans key)
    rcases res with bad | bad | bad | eqn | ⟨nz,rows,short,limit⟩
    · exact (thisLeaf.1 ⟨k,Or.inl bad⟩).elim
    · exact (base.1 ⟨k,Or.inl bad⟩).elim
    · exact ((thisLeaf.2 k).1 bad).elim
    · exact eqn
    · exact ((thisLeaf.2 k).2 ⟨nz,rows,short.trans limit⟩).elim
  obtain ⟨B,key,op⟩ := common_openings leaf budget cert.checked cert.shared
  cases Option.some.inj (loaded.symm.trans key)
  exact ⟨anchor leaf,(cert.checked 0).left,cert.point,fun k => (eqBlock k) ▸ (op.resolve_left thisLeaf.1).2.1 k,cert.replay⟩

theorem fixed_input {f : Fixed} {budget : Nat} {C : Finset Ring} {p : ScalarPath}
    {leaf : Family} (cert : Leaf f budget C p.1 p.2 leaf) : f.value = interp f.head f.a f.b := by
  obtain ⟨x,tail,r,point,_,read,carry,_⟩ := replay_evaluation _ _ (cert.checked 0).left.2.1
  obtain ⟨v,other,a,b,_⟩ := cert.replay
  cases same_replay other read
  have head := (List.cons.inj (point.symm.trans cert.point)).1
  exact cert.opening.symm.trans (carry.symm.trans (by rw [head,a,b]))

def Hit {f : Fixed} {budget : Nat} (C : Finset Ring) (ref : Reference f budget) (A : Matrix) (p : ScalarPath) : Prop :=
  Eligible f budget C p.1 p.2 ∧ ∀ leaf, Leaf f budget C p.1 p.2 leaf →
    ∃ v, scan A ref.family [ref.family,leaf] = some v ∧ Valid A v

theorem eligible_count (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : Nat) (ref : Reference f budget)
    (A : Matrix) (loaded : loadMatrix budget = some A)
    (wrong : f.value ≠ mle (f.head :: List.ofFn f.tail) (witnessTable ref.source)) :
    letI := Classical.decPred (fun p : ScalarPath => Eligible f budget C p.1 p.2)
    letI := Classical.decPred (Hit C ref A)
    ((S ×ˢ paths S).filter fun p => Eligible f budget C p.1 p.2).card ≤
      ((S ×ˢ paths S).filter (Hit C ref A)).card + 33*S.card^16 := by
  classical
  let grid := S ×ˢ paths S
  by_cases eqn : f.value = interp f.head f.a f.b
  · have falseOpening : interp f.head f.a f.b ≠ interp f.head (column f.tail ref.source false) (column f.tail ref.source true) := by
      rw [← AkitaTerminalSourceTable.opening,← eqn]
      exact wrong
    have sub : (grid.filter fun p => Eligible f budget C p.1 p.2) ⊆ grid.filter (Hit C ref A) ∪
        grid.filter (fun p => CheckedAt ref.source f.tail f.head f.a f.b f.strategy budget p.1 p.2) := by
      intro p hp
      obtain ⟨mem,leaf,cert⟩ := mem_filter.mp hp
      by_cases verified : CheckedAt ref.source f.tail f.head f.a f.b f.strategy budget p.1 p.2
      · exact mem_union.mpr (Or.inr (mem_filter.mpr ⟨mem,verified⟩))
      · apply mem_union.mpr
        left
        refine mem_filter.mpr ⟨mem,⟨leaf,cert⟩,fun other checked => ?_⟩
        cases h : scan A ref.family [ref.family,other] with
        | none => exact (verified (checked_path checked ref A loaded h)).elim
        | some v => exact ⟨v,rfl,scan_some _ _ _ _ h⟩
    exact (card_le_card sub).trans ((card_union_le ..).trans
      (Nat.add_le_add_left (checked_count S ref.source f.tail f.head f.a f.b f.strategy budget falseOpening) _))
  · have empty : (grid.filter fun p => Eligible f budget C p.1 p.2) = ∅ := by
      apply eq_empty_iff_forall_notMem.mpr
      intro p hp
      obtain ⟨_,l,cert⟩ := mem_filter.mp hp
      exact eqn (fixed_input cert)
    change (grid.filter _).card ≤ _
    rw [empty,card_empty]
    exact Nat.zero_le _

theorem accepted_count (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : Nat) (ref : Reference f budget)
    (A : Matrix) (loaded : loadMatrix budget = some A) (g : ScalarPath → GroupPrefix)
    (wrong : f.value ≠ mle (f.head :: List.ofFn f.tail) (witnessTable ref.source)) :
    letI := Classical.decPred (Hit C ref A)
    acceptedCount S C f budget g ≤
      (((S ×ˢ paths S).filter (Hit C ref A)).card + 33*S.card^16)*C.card^5 + S.card^17*C.card^4 := by
  classical
  exact (count_le S C f budget g).trans (Nat.add_le_add_right
    (Nat.mul_le_mul_right _ (eligible_count S C f budget ref A loaded wrong)) _)

theorem excess (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : Nat) (ref : Reference f budget)
    (A : Matrix) (loaded : loadMatrix budget = some A) (g : ScalarPath → GroupPrefix)
    (scalars : S.Nonempty) (rings : C.Nonempty)
    (wrong : f.value ≠ mle (f.head :: List.ofFn f.tail) (witnessTable ref.source)) :
    letI := Classical.decPred (Hit C ref A)
    (acceptedCount S C f budget g : ℚ) / ((S.card : ℚ)^17*(C.card : ℚ)^5) ≤
      (((S ×ˢ paths S).filter (Hit C ref A)).card : ℚ)/(S.card : ℚ)^17 + 33/S.card + 1/C.card := by
  classical
  have hs : (0 : ℚ) < S.card := by exact_mod_cast card_pos.mpr scalars
  have hc : (0 : ℚ) < C.card := by exact_mod_cast card_pos.mpr rings
  rw [div_le_iff₀ (mul_pos (pow_pos hs _) (pow_pos hc _))]
  have norm (hits : ℚ) :
      (hits/(S.card : ℚ)^17 + 33/S.card + 1/C.card)*((S.card : ℚ)^17*(C.card : ℚ)^5) =
      (hits+33*(S.card : ℚ)^16)*(C.card : ℚ)^5 + (S.card : ℚ)^17*(C.card : ℚ)^4 := by
    field_simp
  rw [norm]
  exact_mod_cast accepted_count S C f budget ref A loaded g wrong

def Accounted (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : Nat) (ref : Reference f budget)
    (A : Matrix) (g : ScalarPath → GroupPrefix) : Prop :=
  letI := Classical.decPred (Hit C ref A)
  (acceptedCount S C f budget g : ℚ) / ((S.card : ℚ)^17*(C.card : ℚ)^5) ≤
    (((S ×ˢ paths S).filter (Hit C ref A)).card : ℚ)/(S.card : ℚ)^17 + 33/S.card + 1/C.card

theorem entry_alternative (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : Nat) (ref : Reference f budget)
    (A : Matrix) (loaded : loadMatrix budget = some A) (g : ScalarPath → GroupPrefix)
    (entry : AkitaTerminalReplay.Entrance) (same : Matches f entry) (scalars : S.Nonempty) (rings : C.Nonempty) :
    entry.opening = mle entry.predecessor.openingPoint (witnessTable ref.source) ∨ Accounted S C f budget ref A g := by
  rw [same.point,← same.value]
  by_cases h : f.value = mle (f.head :: List.ofFn f.tail) (witnessTable ref.source)
  · exact Or.inl h
  · exact Or.inr (excess S C f budget ref A loaded g scalars rings h)

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalReference
