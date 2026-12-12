import ProtogaLattice.Implementation.Nebula.Circuit.JointMask

/-!
# Joint routing with discarded terminal ROM outputs

DR-038. Under the switch constraints, `Waksman.select_sound` extends live outputs
to one permutation. Given a full network, matching source length and enough fuel,
`Waksman.select_complete` constructs the compact switch assignment.
-/

namespace ProtogaLattice.Exec.Memory.Joint

open ProtogaLattice.Protocols.Memory.Unified

local notation "K" => ZMod fieldModulus

namespace Waksman

def cost : ℕ → Mask → ℕ → ℕ
  | 0, _, _ => 0
  | fuel+1, m, n =>
    if n < 2 ∨ active m n = false then 0 else
      n / 2 + cost fuel (child m n 0) ((n+1)/2) + cost fuel (child m n 1) (n/2) +
        mergeCount m n

def select : ℕ → Mask → ℕ → List Expr → Stage
  | 0, _, _, xs => ⟨xs, []⟩
  | fuel+1, m, i, xs =>
    let n := xs.length
    if n < 2 ∨ active m n = false then ⟨xs, []⟩ else
      let f := split i xs
      let left := i + n / 2
      let top := select fuel (child m n 0) left f.top
      let right := left + cost fuel (child m n 0) ((n+1)/2)
      let bottom := select fuel (child m n 1) right f.bottom
      let out := selectMerge m (right + cost fuel (child m n 1) (n/2)) top.wires bottom.wires
      ⟨out.wires, f.rows ++ top.rows ++ bottom.rows ++ out.rows⟩

theorem select_sound {fuel i : ℕ} {xs : List Expr} {m : Mask} {E : Env}
    (h : ConstraintsHold E (select fuel m i xs).rows) :
    (xs.map (evalZ E)).Perm ((select fuel m i xs).wires.map (evalZ E)) := by
  induction fuel generalizing xs i m with
  | zero => exact .refl _
  | succ fuel ih =>
    by_cases skip : xs.length < 2 ∨ active m xs.length = false
    · simp only [select,skip,↓reduceIte,List.Perm.refl]
    simp only [select,ite_eq_right skip,holds_append] at h ⊢
    have input := split_sound h.1.1.1
    have hs := sizes input
    simp only [List.length_map] at hs
    have top := ih h.1.1.2
    have bot := ih h.1.2
    have ht := top.length_eq
    have hb := bot.length_eq
    simp only [List.length_map] at ht hb
    exact (layer_perm input).trans ((top.append bot).trans
      (layer_perm (selectMerge_sound (by omega) (by omega) h.2)).symm)

theorem select_complete {xs ys : List K} (h : Network xs ys)
    (fuel : ℕ) (m : Mask) (i : ℕ) (source : List Expr) (len : source.length = xs.length)
    (room : xs.length ≤ fuel) :
    Assign i (cost fuel m xs.length) fun E =>
      source.map (evalZ E) = xs → ConstraintsHold E (select fuel m i source).rows ∧
      Agree m ((select fuel m i source).wires.map (evalZ E)) ys := by
  induction h generalizing fuel m i source with
  | direct xs sm =>
    refine ⟨fun _ => 0, fun E _ eq => ?_⟩
    cases fuel <;> simp [select, show source.length < 2 by omega, ConstraintsHold, eq, Agree]
  | @split xs ys a b c d large fork top bottom endLayer ih₁ ih₂ =>
    cases fuel with
    | zero => omega
    | succ fuel =>
      have len' := (layer_perm fork).length_eq
      have htop := (route_iff.mp (network_sound top)).length_eq
      have hbottom := (route_iff.mp (network_sound bottom)).length_eq
      have outlen := (layer_perm endLayer).length_eq
      simp only [List.length_append] at len' outlen
      have sy : ys.length = xs.length := by omega
      obtain ⟨ta,tb⟩ := sizes fork
      obtain ⟨sa,sb⟩ := split_sizes i source
      by_cases skip : xs.length < 2 ∨ active m xs.length = false
      · refine ⟨fun _ => 0, fun E _ eq => ?_⟩
        simp only [select,len,skip,↓reduceIte,eq]
        exact ⟨by simp [ConstraintsHold],agree_inactive (skip.resolve_left (by omega)) sy.symm⟩
      let left := i + xs.length / 2
      let up := child m xs.length 0
      let down := child m xs.length 1
      let right := left + cost fuel up a.length
      let last := right + cost fuel down b.length
      have r1 := split_complete fork rfl i source
      have r2 := ih₁ fuel up left (split i source).top (by omega) (by omega)
      have r3 := ih₂ fuel down right (split i source).bottom (by omega) (by omega)
      have r4 := selectMerge_complete endLayer rfl m last
        (select fuel up left (split i source).top).wires
        (select fuel down right (split i source).bottom).wires
      rw [sy] at r4
      rw [cost, ite_eq_right skip, ← ta, ← congrArg (cost fuel (child m xs.length 1)) tb]
      have r := (r1.join r2).follow r3 (by unfold right left; omega)
      refine (r.follow r4 (by unfold last right left; omega)).map ?_
      intro E result inputs
      obtain ⟨⟨⟨first, l⟩, r⟩, out⟩ := result
      obtain ⟨hf,upper,lower⟩ := first inputs
      obtain ⟨hl,el⟩ := l upper
      obtain ⟨hr,er⟩ := r lower
      obtain ⟨ho,eo⟩ := out el er
      simp only [select,len,ite_eq_right skip,← ta,← congrArg (cost fuel (child m xs.length 1)) tb,
        holds_append]
      exact ⟨⟨⟨⟨hf,hl⟩,hr⟩,ho⟩,eo⟩

end Waksman

open Waksman

def prunedCount (start count n : ℕ) := cost n (outside start count) n

def prunedRows (offset start count : ℕ) (xs ys : List Expr) :=
  let stage := Waksman.select xs.length (outside start count) offset xs
  stage.rows ++ List.zipWith (· - ·) (keep start count stage.wires) (keep start count ys)

theorem keep_map {α β : Type} (start count : ℕ) (xs : List α) (f : α → β) :
    (keep start count xs).map f = keep start count (xs.map f) := by
  rw [keep,keep,List.map_append,List.map_take,List.map_drop]

theorem keep_sublist {α : Type} (start count : ℕ) (xs : List α) :
    (keep start count xs).Sublist xs := by
  have h := (List.drop_sublist count (xs.drop start)).append_left (xs.take start)
  rwa [List.drop_drop,List.take_append_drop] at h

theorem prunedRows_sound {offset start count : ℕ} {xs ys : List Expr} {env : Env}
    (len : xs.length = ys.length) (h : ConstraintsHold env (prunedRows offset start count xs ys)) :
    (keep start count (ys.map (evalZ env)) : Multiset K) ≤ (xs.map (evalZ env) : Multiset K) := by
  obtain ⟨rows, outputs⟩ := holds_append.mp h
  have perm := select_sound rows
  have size := perm.length_eq
  simp only [List.length_map] at size
  have eq := (match_iff (by simp [keep,← size,← len])).mp outputs
  rw [keep_map, keep_map] at eq
  rw [← eq, Multiset.coe_eq_coe.mpr perm]
  exact Multiset.coe_le.mpr (keep_sublist _ _ _).subperm

theorem prunedRows_complete {offset start count : ℕ} {xs ys : List Expr} {env : Env}
    (h : Network (xs.map (evalZ env)) (ys.map (evalZ env))) :
    ∃ route : Env, ∀ E : Env, (∀ i < prunedCount start count xs.length, E (offset + i) = route i) →
      xs.map (evalZ E) = xs.map (evalZ env) →
      keep start count (ys.map (evalZ E)) = keep start count (ys.map (evalZ env)) →
      ConstraintsHold E (prunedRows offset start count xs ys) := by
  have full := select_complete h xs.length (outside start count) offset xs (by simp) (by simp)
  rw [List.length_map] at full
  obtain ⟨route,assign⟩ := full
  refine ⟨route, fun E tag input output => ?_⟩
  obtain ⟨ok,eq⟩ := assign E tag input
  have same := (agree_keep eq).trans output.symm
  rw [← keep_map,← keep_map] at same
  have len := congrArg List.length same
  simp only [List.length_map] at len
  exact holds_append.mpr ⟨ok, (match_iff len).mpr same⟩

end ProtogaLattice.Exec.Memory.Joint
