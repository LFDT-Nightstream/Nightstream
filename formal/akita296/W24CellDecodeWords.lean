import W24CellPrefix

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 500000

namespace ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open Early.Transcript

attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

def scalarWord (y : Y) (k : Fin 75) : K :=
  coords.symm (y k ⟨0, by unfold width; split_ifs <;> decide⟩)

def decode (y : Y) : DirectBytes.Draws where
  alpha
    | 0 => fun i => coords.symm (y 0 i)
    | 1 => fun i => coords.symm (y 25 i)
  gamma g := scalarWord y ⟨1 + 25 * g.val, by omega⟩
  beta g := scalarWord y ⟨2 + 25 * g.val, by omega⟩
  fresh
    | 0 => fun i => scalarWord y ⟨3 + i.val, by have hi : i.val < 22 := i.isLt; omega⟩
    | 1 => fun i => scalarWord y ⟨28 + i.val, by have hi : i.val < 21 := i.isLt; omega⟩
  omega := scalarWord y 49
  mu := scalarWord y 50
  main i := scalarWord y ⟨51 + i.val, by omega⟩

private theorem draw_ext (x y : DirectBytes.Draws) (a : x.alpha = y.alpha)
    (g : x.gamma = y.gamma) (b : x.beta = y.beta) (f : x.fresh = y.fresh)
    (o : x.omega = y.omega) (m : x.mu = y.mu) (s : x.main = y.main) : x = y := by
  cases x
  cases y
  congr

theorem decode_expected (d : DirectBytes.Draws) : decode (expected d) = d := by
  apply draw_ext
  · funext g i
    fin_cases g <;> exact coords.symm_apply_apply _
  · funext g
    fin_cases g <;> exact coords.symm_apply_apply _
  · funext g
    fin_cases g <;> exact coords.symm_apply_apply _
  · funext g
    fin_cases g
    · change (_ : Fin 22 → K) = _
      funext i
      fin_cases i <;> exact coords.symm_apply_apply _
    · change (_ : Fin 21 → K) = _
      funext i
      fin_cases i <;> exact coords.symm_apply_apply _
  · exact coords.symm_apply_apply _
  · exact coords.symm_apply_apply _
  · funext i
    fin_cases i <;> exact coords.symm_apply_apply _

private theorem scalar_eq (y : Y) (k : Fin 75) (h : width k = 1)
    (eq : scalarAt (decode y) k = scalarWord y k) : expected (decode y) k = y k := by
  funext i
  unfold width at h
  unfold expected
  split_ifs at * <;> try contradiction
  rw [eq, scalarWord, Equiv.apply_symm_apply]
  apply congrArg (y k)
  apply Fin.ext
  have hi := i.isLt
  unfold width at hi
  change 0 = i.val
  split_ifs at hi
  omega

set_option maxHeartbeats 2000000 in
theorem expected_decode (y : Y) : expected (decode y) = y := by
  funext k
  fin_cases k <;> first | exact scalar_eq y _ rfl rfl | exact funext fun i => coords.apply_symm_apply _

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.decode_expected
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw.expected_decode
end
end ProtogaLattice.Akita.Fresh24.W24Link.PrefixLaw
