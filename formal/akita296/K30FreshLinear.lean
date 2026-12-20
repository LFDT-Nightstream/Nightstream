import K30FreshGrid

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

attribute [local irreducible] Nega.cf Code.Z Code.encode Lagrange.interpolate

theorem pack_grid (v : Unmix.Vector) : pack (grid v) = v := flatten_grid v

abbrev Word := Fin Height → Code.Row F Width
abbrev Samples := Fin Height → F
abbrev Values := Samples × Samples

def columns (w : Word) : Grid := fun i j => (w i).main.eval (node j)

def sample (w : Word) (x : F) : Values :=
  (fun i => (w i).main.eval x, fun i => (w i).quotient.eval x)

def encode (v : Unmix.Vector) : Word := fun i =>
  Code.encode node (by decide) (grid v i)

theorem columns_encode (v : Unmix.Vector) : columns (encode v) = grid v := by
  funext i j
  exact Code.encode_eval node (by decide) _ j

theorem project_encode (A : Key) (v : Unmix.Vector) : project A (columns (encode v)) = A *ᵥ v := by
  unfold project
  rw [columns_encode, pack_grid]

def rangeCheck (x : F) (y : Values) : Prop :=
  ∀ i, Code.test node x (y.1 i) (y.2 i)

theorem range_encode (v : Unmix.Vector) (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (x : F) : rangeCheck x (sample (encode v) x) := by
  intro i
  simp only [sample, encode]
  exact Code.encode_test node (by decide) (grid v i) ((short_grid v).mp short i) x

def recover (xs : Finset F) (ys : F → Values) : Grid :=
  fun i => Code.decode node xs (fun x => (ys x).1 i)

def reconstruct (xs : Finset F) (ys : F → Values) : Unmix.Vector := pack (recover xs ys)

def Fits (A : Key) (V : Image) (xs : Finset F) (ys : F → Values) : Prop :=
  ∃ w : Word, project A (columns w) = V ∧ ∀ x ∈ xs, sample w x = ys x

theorem recover_eq (xs : Finset F) (ys : F → Values)
    (large : Width ≤ xs.card) (w : Word) (agree : ∀ x ∈ xs, sample w x = ys x) :
    recover xs ys = columns w := by
  funext i j
  exact Code.decode_eq node (w i) xs (fun x => (ys x).1 i) large
    (fun x hx => congrArg (fun y => y.1 i) (agree x hx).symm) j

theorem reconstruct_short (A : Key) (V : Image) (xs : Finset F) (ys : F → Values)
    (large : 3 * Width ≤ xs.card) (fits : Fits A V xs ys)
    (checked : ∀ x ∈ xs, rangeCheck x (ys x)) :
    (negaNorm Params.v1Modulus 64).vecNorm (reconstruct xs ys) ≤ 1 ∧
      A *ᵥ reconstruct xs ys = V := by
  obtain ⟨w, image, agree⟩ := fits
  unfold reconstruct
  rw [recover_eq xs ys (by omega) w agree, short_pack]
  unfold project at image
  refine ⟨fun i j => Code.recover_ternary node (w i) xs large ?_ j, image⟩
  intro x hx
  have valid := checked x hx
  rw [← agree x hx] at valid
  exact valid i

open Polynomial

def interpolate (xs : Finset F) (ys : F → Samples) (i : Fin Height) : F[X] :=
  Lagrange.interpolate xs id (fun x => ys x i)

def LinearCheck (A : Key) (V : Image) (xs : Finset F) (ys : F → Values) : Prop :=
  (∀ i, (interpolate xs (fun x => (ys x).1) i).natDegree < Width) ∧
  (∀ i, (interpolate xs (fun x => (ys x).2) i).natDegree < 2 * Width) ∧
  project A (recover xs ys) = V

theorem fits_iff (A : Key) (V : Image) (xs : Finset F) (ys : F → Values)
    (large : 3 * Width ≤ xs.card) : Fits A V xs ys ↔ LinearCheck A V xs ys := by
  constructor
  · rintro ⟨w, image, agree⟩
    have eq (p : Polynomial F) (small : p.natDegree < xs.card) (f : F → F)
        (ok : ∀ x ∈ xs, p.eval x = f x) :
        p = Lagrange.interpolate xs id f :=
      Lagrange.eq_interpolate_of_eval_eq (s := xs) f (Set.injOn_id _)
        (degree_le_natDegree.trans_lt (WithBot.coe_lt_coe.mpr small)) ok
    refine ⟨fun i => ?_, fun i => ?_, (congrArg (project A)
      (recover_eq xs ys (by omega) w agree)).trans image⟩
    · unfold interpolate
      have deg := (w i).main_lt
      rw [← eq (w i).main (by omega) _ (fun x hx => congrArg (fun y => y.1 i) (agree x hx))]
      exact deg
    · unfold interpolate
      have deg := (w i).quotient_lt
      rw [← eq (w i).quotient (by omega) _ (fun x hx => congrArg (fun y => y.2 i) (agree x hx))]
      exact deg
  · rintro ⟨hd, hq, image⟩
    let w : Word := fun i => ⟨_, _, hd i, hq i⟩
    have agree (x : F) (hx : x ∈ xs) : sample w x = ys x := by
      exact Prod.ext
        (funext fun i => Lagrange.eval_interpolate_at_node (fun t => (ys t).1 i)
          (Set.injOn_id _) hx)
        (funext fun i => Lagrange.eval_interpolate_at_node (fun t => (ys t).2 i)
          (Set.injOn_id _) hx)
    rw [recover_eq xs ys (by omega) w agree] at image
    exact ⟨w, image, agree⟩

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.pack_grid
#audit_axioms ProtogaLattice.Akita.K30.Fresh.columns
#audit_axioms ProtogaLattice.Akita.K30.Fresh.sample
#audit_axioms ProtogaLattice.Akita.K30.Fresh.encode
#audit_axioms ProtogaLattice.Akita.K30.Fresh.columns_encode
#audit_axioms ProtogaLattice.Akita.K30.Fresh.project_encode
#audit_axioms ProtogaLattice.Akita.K30.Fresh.rangeCheck
#audit_axioms ProtogaLattice.Akita.K30.Fresh.range_encode
#audit_axioms ProtogaLattice.Akita.K30.Fresh.recover
#audit_axioms ProtogaLattice.Akita.K30.Fresh.reconstruct
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Fits
#audit_axioms ProtogaLattice.Akita.K30.Fresh.recover_eq
#audit_axioms ProtogaLattice.Akita.K30.Fresh.reconstruct_short
#audit_axioms ProtogaLattice.Akita.K30.Fresh.interpolate
#audit_axioms ProtogaLattice.Akita.K30.Fresh.LinearCheck
#audit_axioms ProtogaLattice.Akita.K30.Fresh.fits_iff
