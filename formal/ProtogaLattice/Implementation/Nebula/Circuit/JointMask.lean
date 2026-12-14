import ProtogaLattice.Implementation.Nebula.Circuit.JointRouting

/-!
# Live outputs of a Waksman merge

DR-038. If either output of a switch is used, both inputs are needed.
The unpaired wire and the final bypass pair pass through independently.
-/

namespace ProtogaLattice.Exec.Memory.Joint

open ProtogaLattice.Protocols.Memory.Unified

local notation "K" => ZMod fieldModulus

def keep {α : Type} (start count : ℕ) (xs : List α) :=
  xs.take start ++ xs.drop (start + count)

namespace Waksman

abbrev Mask := ℕ → Bool

def outside (start count : ℕ) : Mask := fun j => decide (j < start ∨ start + count ≤ j)

def active (m : Mask) (n : ℕ) := (List.range n).any m

def nextPair (m : Mask) : Mask := fun i => m (i+2)

def needed (m : Mask) := m 0 || m 1

def child (m : Mask) (n side : ℕ) : Mask := fun j =>
  if 2*j + 2 < n then m (2*j) || m (2*j + 1) else m (2*j + side)

theorem child_interval (n start count side j : ℕ) (bank : side < 2)
    (inside : start + count ≤ n) :
    let pairs := (n - 1) / 2
    let bypass := 2 * pairs + side
    let lo := min ((start + 1) / 2) pairs + (if bypass < start then 1 else 0)
    let hi := min ((start + count) / 2) pairs + (if bypass < start + count then 1 else 0)
    child (outside start count) n side j = outside (min lo hi) (hi - lo) j := by
  simp only [child, outside]
  apply Bool.eq_iff_iff.mpr
  split_ifs <;> simp <;> omega

theorem pair_interval (n start count j : ℕ) (paired : j < (n - 1) / 2) :
    let m := outside start count
    (m (2*j) || m (2*j+1)) = false ↔
      min ((start + 1) / 2) ((n - 1) / 2) ≤ j ∧ j < min ((start + count) / 2) ((n - 1) / 2) := by
  simp only [outside, Bool.or_eq_false_iff, decide_eq_false_iff_not]
  omega

def Agree (m : Mask) (xs ys : List K) : Prop :=
  xs.length = ys.length ∧ ∀ i, m i = true → xs[i]? = ys[i]?

variable {m : Mask} {xs ys : List K}

theorem agree_cons {x y : K} :
    Agree m (x :: xs) (y :: ys) ↔
      (m 0 = true → x = y) ∧ Agree (fun i => m (i+1)) xs ys := by
  unfold Agree
  constructor
  · rintro ⟨len,h⟩
    exact ⟨fun live => Option.some.inj (h 0 live), Nat.succ.inj len, fun i => h (i+1)⟩
  · rintro ⟨first,len,rest⟩
    refine ⟨by simp [len], ?_⟩
    rintro (_ | i)
    · exact fun live => congrArg some (first live)
    · exact rest i

theorem agree_inactive (h : active m xs.length = false) (len : xs.length = ys.length) :
    Agree m xs ys := by
  refine ⟨len,fun i live => ?_⟩
  have hi : xs.length ≤ i := by
    by_contra! lt
    have := List.any_eq_true.mpr ⟨i,List.mem_range.mpr lt,live⟩
    exact Bool.noConfusion (h.symm.trans this)
  rw [List.getElem?_eq_none hi,List.getElem?_eq_none (len ▸ hi)]

theorem agree_keep {start count : ℕ} (h : Agree (outside start count) xs ys) :
    keep start count xs = keep start count ys := by
  unfold keep
  congr 1
  · apply List.ext_getElem?
    intro i
    rw [List.getElem?_take,List.getElem?_take]
    split
    · apply h.2
      simp [outside, *]
    · rfl
  · apply List.ext_getElem?
    intro i
    rw [List.getElem?_drop,List.getElem?_drop]
    apply h.2
    simp [outside]

theorem next_child (m : Mask) (n side : ℕ) :
    (fun j => child m (n+2) side (j+1)) = child (nextPair m) n side := by
  funext j
  simp only [child,nextPair]
  have h : 2 * (j+1) + 2 < n + 2 ↔ 2*j + 2 < n := by omega
  simp only [h]
  rw [show 2 * (j+1) = 2*j+2 by omega,
    show 2*j+2+1 = 2*j+1+2 by omega,show 2*j+2+side = 2*j+side+2 by omega]

def mergeCount (m : Mask) : ℕ → ℕ
  | 0 | 1 | 2 => 0
  | n+3 => (if needed m then 1 else 0) + mergeCount (nextPair m) (n+1)

def selectMerge (m : Mask) (i : ℕ) : List Expr → List Expr → Stage
  | a :: as, b :: bs =>
    if as.isEmpty then ⟨[a,b], []⟩ else
    if needed m then
      let r := selectMerge (nextPair m) (i+1) as bs
      ⟨Expr.var i :: other i a b :: r.wires, gate i a b :: r.rows⟩
    else
      let r := selectMerge (nextPair m) i as bs
      ⟨a :: b :: r.wires, r.rows⟩
  | as, bs => ⟨as ++ bs, []⟩

theorem selectMerge_sound {as bs : List Expr} {i : ℕ} {E : Env}
    (lo : bs.length ≤ as.length) (hi : as.length ≤ bs.length + 1)
    (h : ConstraintsHold E (selectMerge m i as bs).rows) :
    Layer true ((selectMerge m i as bs).wires.map (evalZ E))
      (as.map (evalZ E)) (bs.map (evalZ E)) := by
  induction as generalizing m i bs with
  | nil =>
    have := List.eq_nil_of_length_eq_zero (show bs.length = 0 by simpa using lo)
    subst bs
    exact .empty
  | cons a as ih =>
    cases bs with
    | nil =>
      simp only [List.length_cons, List.length_nil] at hi
      obtain rfl := List.eq_nil_of_length_eq_zero (show as.length = 0 by omega)
      exact .odd _
    | cons b bs =>
      simp only [List.length_cons] at lo hi
      by_cases he : as = []
      · subst as
        simp only [List.length_nil] at lo
        obtain rfl := List.eq_nil_of_length_eq_zero (show bs.length = 0 by omega)
        exact .bypass _ _
      have ne : as.isEmpty = false := by simp [he]
      have nonempty {j : ℕ}
          (l : Layer true ((selectMerge (nextPair m) j as bs).wires.map (evalZ E))
            (as.map (evalZ E)) (bs.map (evalZ E))) :
          (selectMerge (nextPair m) j as bs).wires.map (evalZ E) ≠ [] := by
        intro z
        have hs := (sizes l).1
        rw [z,List.length_nil,List.length_map] at hs
        exact he (List.eq_nil_of_length_eq_zero (by omega))
      cases live : needed m with
      | false =>
        simp only [selectMerge, ne, live, Bool.false_eq_true, ↓reduceIte, List.map_cons] at h ⊢
        have l := ih (m := nextPair m) (i := i) (bs := bs) (by omega) (by omega) h
        exact .pair _ _ _ _ (fun _ => nonempty l) (by simp) rfl l
      | true =>
        simp only [selectMerge, ne, live, Bool.false_eq_true, ↓reduceIte, holds_cons, gate_iff,
          List.map_cons, other_eval] at h ⊢
        have l := ih (m := nextPair m) (i := i+1) (bs := bs) (by omega) (by omega) h.2
        have rev := gate_reverse h.1 (y := evalZ E a + evalZ E b - toZ (E i)) (by abel)
        exact .pair _ _ _ _ (fun _ => nonempty l) rev.1 rev.2 l

theorem mergeCount_step (m : Mask) {n : ℕ} (pos : 0 < n) :
    mergeCount m (n+2) = (if needed m then 1 else 0) + mergeCount (nextPair m) n := by
  cases n with
  | zero => omega
  | succ => rw [mergeCount]

theorem agree_nil (m : Mask) : Agree m [] [] := by simp [Agree]

theorem selectMerge_complete {bypass : Bool} {u v : List K}
    (h : Layer bypass xs u v) (hb : bypass = true) (m : Mask) (i : ℕ) (as bs : List Expr) :
    Assign i (mergeCount m xs.length) fun E =>
      Agree (child m xs.length 0) (as.map (evalZ E)) u →
      Agree (child m xs.length 1) (bs.map (evalZ E)) v →
      ConstraintsHold E (selectMerge m i as bs).rows ∧
      Agree m ((selectMerge m i as bs).wires.map (evalZ E)) xs := by
  induction h generalizing m i as bs with
  | empty =>
    refine ⟨fun _ => 0, fun E _ ha hb => ?_⟩
    have a := ha.1
    have b := hb.1
    simp only [List.length_map,List.length_nil,List.length_eq_zero_iff] at a b
    simp [a,b,selectMerge,ConstraintsHold,agree_nil]
  | odd a =>
    refine ⟨fun _ => 0, fun E _ ha hb => ?_⟩
    have b := hb.1
    simp only [List.length_map,List.length_nil,List.length_eq_zero_iff] at b
    subst bs
    obtain _ | ⟨x, _ | ⟨_,_⟩⟩ := as
    · simpa using ha.1
    · simp only [List.map_cons,agree_cons,List.length_cons,List.length_nil] at ha
      exact ⟨by simp [selectMerge,ConstraintsHold], (agree_cons.mpr ⟨ha.1,agree_nil _⟩)⟩
    · simpa using ha.1
  | bypass a b =>
    refine ⟨fun _ => 0, fun E _ ha hb => ?_⟩
    obtain _ | ⟨x, _ | ⟨_,_⟩⟩ := as
    · simpa using ha.1
    · obtain _ | ⟨y, _ | ⟨_,_⟩⟩ := bs
      · simpa using hb.1
      · rw [List.map_cons,agree_cons] at ha hb
        exact ⟨by simp [selectMerge,ConstraintsHold],
          agree_cons.mpr ⟨ha.1,agree_cons.mpr ⟨hb.1,agree_nil _⟩⟩⟩
      · simpa using hb.1
    · simpa using ha.1
  | @pair _ a b x y tail top bottom guard root total rest ih =>
    have pos := List.length_pos_iff.mpr (guard hb)
    have sizes' := sizes rest
    simp only [List.length_cons, mergeCount_step _ pos]
    cases as with
    | nil => exact ⟨fun _ => 0, fun E _ ha => by simpa using ha.1⟩
    | cons x' as =>
      cases bs with
      | nil => exact ⟨fun _ => 0, fun E _ _ hb => by simpa using hb.1⟩
      | cons y' bs =>
        have ne (E : Env) (h : Agree (child (nextPair m) tail.length 0)
            (as.map (evalZ E)) top) : as.isEmpty = false := by
          have len := h.1
          rw [List.length_map] at len
          exact List.isEmpty_eq_false_iff.mpr (List.length_pos_iff.mp (by omega))
        cases live : needed m with
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
          refine (ih hb (nextPair m) i as bs).map (fun E recd ha hb => ?_)
          rw [List.map_cons,agree_cons,next_child] at ha hb
          obtain ⟨ok,eq⟩ := recd ha.2 hb.2
          have both := Bool.or_eq_false_iff.mp live
          simp only [selectMerge,ne E ha.2,live,Bool.false_eq_true,↓reduceIte,List.map_cons,ok,
            true_and,agree_cons]
          exact ⟨by simp [both.1],by simp [both.2],eq⟩
        | true =>
          simp only [↓reduceIte]
          refine ((one_wire i a).join (ih hb (nextPair m) (i+1) as bs)).map (fun E pair ha hb => ?_)
          rw [List.map_cons,agree_cons,next_child] at ha hb
          obtain ⟨tag,next⟩ := pair
          obtain ⟨ok,eq⟩ := next ha.2 hb.2
          have head (side : ℕ) : child m (tail.length+2) side 0 = true := by
            simpa [child, pos, needed] using live
          have va : evalZ E (.var i) = a := tag
          have vb : x + y - a = b := by rw [total]; abel
          have rev := (gate_reverse root total).1
          simp only [selectMerge, ne E ha.2,live, Bool.false_eq_true, ↓reduceIte, holds_cons, gate_iff,
            List.map_cons,other_eval,va,tag,ha.1 (head 0),hb.1 (head 1),vb,ok,rev,agree_cons,true_and]
          exact ⟨fun _ => trivial,fun _ => trivial,eq⟩

end Waksman

end ProtogaLattice.Exec.Memory.Joint
