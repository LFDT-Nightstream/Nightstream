import ProtogaLattice.Proofs.Compression.Akita.Terminal.Openings.Binding
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Transcript.ChallengeBounds

/-!
# Terminal source-block extraction from coordinate siblings
Akita, Proposition 10.29 (ePrint 2026/1983).
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFork

open AkitaTerminalCheck AkitaTerminalBinding CompressedArgument

def fullT (pre : Predecessor) (A : Matrix) (r : Response) (z : Z) (i : Fin 8) : Fin 5 → Ring :=
  Fin.lastCases (tLast pre A r z i) (fun j => pre.tPrefix j i)

def source (delta : Ring) (x y : Z) : Z :=
  fun j => AkitaTerminalPower.challengeInverse delta * (x j - y j)

def collision (a b : Bytes) : Prop := a ≠ b ∧ digest a = digest b

theorem fold_last (c : Fin 5 → Ring) (xs : Prefix) (last : Ring) :
    ∑ j, c j * Fin.lastCases last xs j = foldedPrefix c xs + c 4 * last := by
  rw [Fin.sum_univ_castSucc]
  simp [foldedPrefix]
  rfl

theorem fork_linear {m : Nat} (weights : Fin m → Ring) (x y : Fin m → Ring)
    (c d vals : Fin 5 → Ring) (k : Fin 5)
    (siblings : ∀ i, i ≠ k → c i = d i)
    (unit : IsUnit (RqC.toRq (c k - d k)))
    (left : ∑ i, c i * vals i = ∑ j, weights j * x j)
    (right : ∑ i, d i * vals i = ∑ j, weights j * y j) :
    ∑ j, weights j * (AkitaTerminalPower.challengeInverse (c k - d k) * (x j - y j)) = vals k := by
  have h : (∑ i, (c i - d i) * vals i) = (c k - d k) * vals k := by
    apply Finset.sum_eq_single k
    · intro i _ ne
      rw [siblings i ne, sub_self, zero_mul]
    · simp
  simp only [sub_mul,Finset.sum_sub_distrib,left,right] at h
  have inv := AkitaTerminalPower.challengeInverse_correct _ unit
  calc
    _ = AkitaTerminalPower.challengeInverse (c k - d k) *
        ((∑ j, weights j * x j) - ∑ j, weights j * y j) := by
      rw [mul_sub,Finset.mul_sum,Finset.mul_sum,← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro j _
      ring
    _ = vals k := by rw [h,← sub_mul,← mul_assoc,mul_comm _ (c k - d k),inv,one_mul]

theorem equations_extract (pre pre' : Predecessor) (p p' : Prepared) (A : Matrix)
    (r r' : Response) (xs ys : List ℤ) (k : Fin 5)
    (left : equations pre p A r xs) (right : equations pre' p' A r' ys)
    (sameT : pre.tPrefix = pre'.tPrefix) (tagT : pre.tDigest = pre'.tDigest)
    (sameE : r.ePrefix = r'.ePrefix) (tagE : r.eDigest = r'.eDigest)
    (pos : p.position = p'.position)
    (siblings : ∀ i, i ≠ k → r.challenges i = r'.challenges i)
    (unit : IsUnit (RqC.toRq (r.challenges k - r'.challenges k))) :
    collision (tBytes pre A r (ringZ xs)) (tBytes pre' A r' (ringZ ys)) ∨
    collision (bytes (eLast p r (ringZ xs))) (bytes (eLast p' r' (ringZ ys))) ∨
    let s := source (r.challenges k - r'.challenges k) (ringZ xs) (ringZ ys)
    (∀ i, matVec A s i = fullT pre A r (ringZ xs) i k) ∧
      eTarget p s = fullE p r (ringZ xs) k := by
  obtain ⟨_,ex,tx,ed,td,_⟩ := left
  obtain ⟨_,ey,ty,ed',td',_⟩ := right
  by_cases t : tBytes pre A r (ringZ xs) = tBytes pre' A r' (ringZ ys)
  · by_cases e : bytes (eLast p r (ringZ xs)) = bytes (eLast p' r' (ringZ ys))
    · right; right
      have et := congrArg (RqC.decode (q := Params.v1Modulus) (N := 64)) e
      simp only [bytes,RqC.decode_encode (by decide : Params.v1Modulus ≤ 2^64),Option.some.injEq] at et
      have tt := row_bytes_injective t
      have ft (i : Fin 8) : fullT pre A r (ringZ xs) i = fullT pre' A r' (ringZ ys) i := by
        unfold fullT
        rw [sameT,congrFun tt i]
      have fe : fullE p r (ringZ xs) = fullE p' r' (ringZ ys) := by unfold fullE; rw [sameE,et]
      constructor
      · intro i
        apply fork_linear _ _ _ _ _ _ k siblings unit
        · exact (fold_last ..).trans (tx i)
        · rw [ft i]
          exact (fold_last ..).trans (ty i)
      · apply fork_linear p.position _ _ _ _ _ k siblings unit
        · exact (fold_last ..).trans ex
        · rw [fe,pos]
          exact (fold_last ..).trans ey
    · exact Or.inr (Or.inl ⟨e,ed.trans (tagE.trans ed'.symm)⟩)
  · exact Or.inl ⟨t,td.trans (tagT.trans td'.symm)⟩

attribute [local irreducible] equations ringZ tBytes matVec payload loadMatrix AkitaTerminalReplay.verify

open AkitaTerminalReplay in
theorem verified_fork (e e' : Entrance) (plan plan' : List Run) (offset offset' budget : Nat)
    (p p' : Prepared) (r r' : Response) (k : Fin 5)
    (left : verify e plan offset budget = some r) (right : verify e' plan' offset' budget = some r')
    (prepared : eor e = some p) (prepared' : eor e' = some p') (pos : p.position = p'.position)
    (sameT : e.predecessor.tPrefix = e'.predecessor.tPrefix) (tagT : e.predecessor.tDigest = e'.predecessor.tDigest)
    (sameE : r.ePrefix = r'.ePrefix) (tagE : r.eDigest = r'.eDigest)
    (siblings : ∀ i, i ≠ k → r.challenges i = r'.challenges i)
    (different : r.challenges k ≠ r'.challenges k) :
    ∃ A xs ys, loadMatrix budget = some A ∧ payload r.zPayload = some xs ∧ payload r'.zPayload = some ys ∧
      (collision (tBytes e.predecessor A r (ringZ xs)) (tBytes e'.predecessor A r' (ringZ ys)) ∨
      collision (bytes (eLast p r (ringZ xs))) (bytes (eLast p' r' (ringZ ys))) ∨
      let s := source (r.challenges k - r'.challenges k) (ringZ xs) (ringZ ys)
      (∀ i, matVec A s i = fullT e.predecessor A r (ringZ xs) i k) ∧
        eTarget p s = fullE p r (ringZ xs) k) := by
  obtain ⟨_,u,ok,read,_,_,_,_,_,A,xs,key,xread,l⟩ := (verify_iff ..).mp left
  obtain ⟨_,v,ok',read',_,_,_,_,_,B,ys,key',yread,h⟩ := (verify_iff ..).mp right
  cases Option.some.inj (ok.symm.trans prepared)
  cases Option.some.inj (ok'.symm.trans prepared')
  cases Option.some.inj (key'.symm.trans key)
  have unit := AkitaTerminalChallengeBounds.difference_unit _ _ _ _ _ _ read read' k different
  exact ⟨A,xs,ys,key,xread,yread,equations_extract _ _ _ _ _ _ _ _ _ k l h sameT tagT sameE tagE pos siblings unit⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalFork
