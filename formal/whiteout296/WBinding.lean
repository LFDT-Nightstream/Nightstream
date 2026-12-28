import WRoot
import NightstreamFPrime.Spec.Compression.Akita.TraceProver

/-! # Binding the two root payloads of direct create -/

namespace Whiteout.WBinding

open NightstreamFPrime.Spec (fieldModulus)
open NightstreamFPrime.Spec.Compression.Akita

run_cmd do
  let ns := Lean.mkPrivateNameCore `WRoot `Whiteout.WRoot
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private abbrev factor (g : Fin 2) := (root.fold g).factorBound

private abbrev source (g : Fin 2) := (root.fold g).sourceBound (root.shape g)

-- adapter/src/support/joint-19-21-21.json
-- root.params.groups.entries[*].profile.inner.matrix.security_route.Linf.coeff_linf_bound.
private def innerBound : Fin 2 → ℕ := ![32505732, 63364]

private theorem bounds : ∀ g,
    factor g = 62 ∧ source g = ![262143, 511] g ∧ (root.shape g).certifiedBase - 1 = 7 ∧
    (root.fold g).innerBound (root.shape g) = innerBound g := by decide

private theorem pair_bound : ∀ g,
    factor g * source g + factor g * source g = innerBound g := by decide

private theorem reference_bound : ∀ g,
    source g + factor g * ((root.shape g).sourceBase / 2) ≤ innerBound g := by decide

private abbrev Keys := (g : Fin 2) → Key (root.shape g)

private abbrev Payloads := (g : Fin 2) → (root.shape g).Payload

private abbrev References := (g : Fin 2) → Decommitment (root.shape g)

private def PairBad (key : Keys) (w w' : root.Weak) : Prop :=
  ∃ g, (tableCollision (key g) (innerBound g) (w.certified g) (w'.certified g)).isSome

private def ReferenceBad (key : Keys) (w : root.Weak) (ref : References) : Prop :=
  ∃ g, (collision (key g) (innerBound g) (w.certified g) (ref g)).isSome

variable {key : Keys} {payload : Payloads} {w w' : root.Weak}
  {t t' : Fin 2 → Table} {ref : References}

private theorem certified_eq {g : Fin 2} {k : Key (root.shape g)} {p : (root.shape g).Payload}
    {c c' : Certified (root.shape g)} {a b : Table}
    (left : c.Opens (factor g) (source g) k p a) (right : c'.Opens (factor g) (source g) k p b)
    (good : ¬ (tableCollision k (innerBound g) c c').isSome) : a = b := by
  by_contra different
  exact good (tableCollision_isSome left right (pair_bound g).le different)

section Statements

variable {E : Type} [CommRing E] [Module Zq E]
  {β : ∀ g, Module.Basis (Fin (root.planes g)) Zq E} {st : root.Statement E}

private theorem certified (opens : w.Opens β factor source st t) (registered : st.key = key)
    (initial : st.payload = payload) (g : Fin 2) :
    (w.certified g).Opens (factor g) (source g) (key g) (payload g) (t g) := by
  rw [← registered, ← initial]
  exact (opens.groups g).certified

private theorem tables_eq {E' : Type} [CommRing E'] [Module Zq E']
    {β' : ∀ g, Module.Basis (Fin (root.planes g)) Zq E'} {st' : root.Statement E'}
    (left : w.Opens β factor source st t) (right : w'.Opens β' factor source st' t')
    (leftKey : st.key = key) (rightKey : st'.key = key) (same : st.payload = st'.payload)
    (good : ¬ PairBad key w w') : t = t' :=
  funext fun g => certified_eq (certified left leftKey same g) (certified right rightKey rfl g)
    fun bad => good ⟨g, bad⟩

private theorem reference_eq (opens : w.Opens β factor source st t) (registered : st.key = key)
    (initial : st.payload = payload) (reference : ∀ g, (ref g).Opens (key g) (payload g) (t' g))
    (short : ∀ g i, vecNormInf ((ref g).source i) ≤ (root.shape g).sourceBase / 2)
    (good : ¬ ReferenceBad key w ref) : t = t' := by
  funext g
  by_contra different
  exact good ⟨g, collision_isSome (certified opens registered initial g) (reference g) (short g)
    (reference_bound g) different⟩

end Statements

private theorem short_digits : ∀ g, (root.shape g).sourceBase ^ (root.shape g).sourceDigits <
    fieldModulus := by decide

private theorem no_full_field (g : Fin 2) : ¬ (root.shape g).Honest :=
  fun full => (short_digits g).not_ge full.source.full

private theorem radix : ∀ g, Radix (root.shape g).sourceBase := by
  intro g
  fin_cases g <;> exact ⟨by decide, by decide, by decide⟩

private def Fits (table : Fin 2 → Table) : Prop :=
  ∀ g, (root.shape g).pad (table g) = table g ∧
    ∀ i, NightstreamFPrime.Spec.Compression.Akita.Encodable (root.shape g).sourceBase
      (root.shape g).sourceDigits ((root.shape g).pack (table g) i)

private theorem canonical_short (table : Fin 2 → Table) (key : Keys) (g : Fin 2)
    (i : Fin (root.shape g).blocks) :
    vecNormInf ((commit (key g) (table g)).2.source i) ≤ (root.shape g).sourceBase / 2 :=
  (decompose_balanced_of_radix (radix g) _ ((root.shape g).pack (table g) i)).vecNormInf_le

private theorem fits_of_cells
    (zero : ∀ g x, 2 ^ 21 ≤ x → t g x = 0)
    (small : ∀ g x, x < 2 ^ 21 →
      ![-524800, -4] g ≤ (t g x).valMinAbs ∧ (t g x).valMinAbs ≤ ![523775, 3] g) : Fits t := by
  have address {a b c d : ℕ} (ha : a < b) (hc : c < d) : a * d + c < b * d := by
    calc a * d + c < (a + 1) * d := by rw [Nat.add_mul, one_mul]; omega
         _ ≤ b * d := Nat.mul_le_mul_right _ ha
  intro g
  have capacity : (root.shape g).blocks *
      ((root.shape g).blockLength * (root.shape g).innerDegree) = 2 ^ 21 := by
    revert g
    decide
  have positive : 0 < (root.shape g).blockLength * (root.shape g).innerDegree := by
    revert g
    decide
  constructor
  · funext x
    unfold Shape.pad
    split
    · rfl
    next outside =>
      apply (zero _ _ _).symm
      rw [← capacity]
      exact (Nat.le_div_iff_mul_le positive).mp (Nat.le_of_not_gt outside)
  · intro i j k below
    rw [Shape.pack, coeff_ofCoeffs _ below]
    have inside :
        (i * (root.shape g).blockLength + j) * (root.shape g).innerDegree + k < 2 ^ 21 := by
      rw [← capacity, ← Nat.mul_assoc]
      exact address (address i.isLt j.isLt) below
    have bound := small g _ inside
    fin_cases g <;> exact bound

private theorem bounded : ∀ g, (root.shape g).Bounded := by
  intro g
  fin_cases g <;> exact ⟨⟨by decide, by decide, by decide, by decide⟩,
    le_rfl, by decide, by decide, pathFits_of (by decide) (by decide)⟩

private theorem canonical_opens (fits : Fits t) (key : Keys) (g : Fin 2) :
    (commit (key g) (t g)).2.Opens (key g) (commit (key g) (t g)).1 (t g) := by
  let s : Fin (root.shape g).blocks → (root.shape g).Source :=
    fun i => decompose (root.shape g).sourceBase ((root.shape g).pack (t g) i)
  have decoded : (root.shape g).decode s = t g := by
    refine Eq.trans ?_ ((decode_embed_pack (bounded g) (t g)).trans (fits g).1)
    funext cell
    unfold Shape.decode
    split
    · dsimp only [s]
      rw [gadget_embed (bounded g).digit, gadget_decompose_of_encodable (radix g) ((fits g).2 _)]
    · rfl
  have opened := commitSource_opens (bounded g) (key g) s
  rw [decoded] at opened
  exact opened

private theorem recommit {E : Type} [CommRing E] [Module Zq E]
    {β : ∀ g, Module.Basis (Fin (root.planes g)) Zq E} {st : root.Statement E}
    (opens : w.Opens β factor source st t) (registered : st.key = key)
    (initial : ∀ g, st.payload g = (commit (key g) (t' g)).1) (fits : Fits t')
    (good : ¬ ReferenceBad key w (fun g => (commit (key g) (t' g)).2)) :
    t = t' ∧ ∀ g, (commit (key g) (t g)).1 = st.payload g := by
  have same := reference_eq opens registered (funext initial) (canonical_opens fits key)
    (canonical_short t' key) good
  exact ⟨same, by rw [same]; exact fun g => (initial g).symm⟩

end Whiteout.WBinding
