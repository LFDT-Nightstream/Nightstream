import scripts.Create.JointReady

namespace CreateHistory.JointCircuit.Lowering

open private Wired Routable from scripts.Create.JointReady
open ProtogaLattice.Exec Memory Joint Waksman
open ProtogaLattice.Protocols.Memory.Unified

local notation "K" => ZMod fieldModulus

private abbrev Links := List (ℕ × ℕ)

private structure Branches where
  links : Links
  upper : List ℕ
  lower : List ℕ

private structure Net where
  links : Links
  outputs : List ℕ

private def afterLinks (i : ℕ) (ls : Links) := i + 2 * ls.length

private def fan (i : ℕ) : List ℕ → Branches
  | [] => ⟨[], [], []⟩
  | [a] => ⟨[], [a], []⟩
  | a :: b :: tail =>
    let next := fan (i+2) tail
    ⟨(a,b) :: next.links, i :: next.upper, (i+1) :: next.lower⟩

private def gather (m : Mask) (i : ℕ) : List ℕ → List ℕ → Net
  | a :: as, b :: bs =>
    if as.isEmpty then ⟨[], [a,b]⟩ else
    if needed m then
      let next := gather (nextPair m) (i+2) as bs
      ⟨(a,b) :: next.links, i :: (i+1) :: next.outputs⟩
    else
      let next := gather (nextPair m) i as bs
      ⟨next.links, a :: b :: next.outputs⟩
  | as, bs => ⟨[], as ++ bs⟩

private def cached (m : Mask) (live : Array Bool) : Mask :=
  fun i => if h : i < live.size then live[i] else m i

private theorem cached_eq (m : Mask) (n : ℕ) : cached m ((Array.range n).map m) = m := by
  funext i
  unfold cached
  split <;> simp

private def network : ℕ → Mask → ℕ → List ℕ → Net
  | 0, _, _, xs => ⟨[], xs⟩
  | fuel+1, m, i, xs =>
    let n := xs.length
    if n < 2 ∨ active m n = false then ⟨[], xs⟩ else
    let f := fan i xs
    let left := afterLinks i f.links
    let up := child m n 0
    let upper := network fuel (cached up ((Array.range ((n+1)/2)).map up)) left f.upper
    let right := afterLinks left upper.links
    let down := child m n 1
    let lower := network fuel (cached down ((Array.range (n/2)).map down)) right f.lower
    let last := gather m (afterLinks right lower.links) upper.outputs lower.outputs
    ⟨f.links ++ upper.links ++ lower.links ++ last.links, last.outputs⟩

private def Linked (w : ℕ → K) : ℕ → Links → Prop
  | _, [] => True
  | i, (a,b) :: rest => [w i,w (i+1)].Perm [w a,w b] ∧ Linked w (i+2) rest

private theorem linked_append {w : ℕ → K} {i : ℕ} {xs ys : Links}
    (h : Linked w i xs) (t : Linked w (afterLinks i xs) ys) : Linked w i (xs ++ ys) := by
  induction xs generalizing i with
  | nil => exact t
  | cons x xs ih =>
    rcases x with ⟨a,b⟩
    rw [List.cons_append, Linked]
    rw [Linked] at h
    have eq : afterLinks i ((a,b) :: xs) = afterLinks (i+2) xs := by
      simp only [afterLinks,List.length_cons]
      omega
    rw [eq] at t
    exact ⟨h.1,ih h.2 t⟩

private def Fill (i : ℕ) (ls : Links) (goal : (ℕ → K) → Prop) : Prop :=
  Assign i (2 * ls.length) fun E => goal (toZ ∘ E)

private theorem Fill.map {i : ℕ} {ls : Links} {P Q : (ℕ → K) → Prop}
    (a : Fill i ls P) (f : ∀ w, P w → Q w) : Fill i ls Q :=
  Assign.map a fun E => f (toZ ∘ E)

private theorem Fill.join {i : ℕ} {xs ys : Links} {P Q : (ℕ → K) → Prop}
    (a : Fill i xs P) (b : Fill (afterLinks i xs) ys Q) :
    Fill i (xs ++ ys) (fun w => P w ∧ Q w) := by
  unfold Fill
  rw [List.length_append, Nat.mul_add]
  exact Assign.join a b

private theorem Fill.pair {i a b : ℕ} {ls : Links} {P : (ℕ → K) → Prop}
    (x y : K) (rest : Fill (i+2) ls P) :
    Fill i ((a,b) :: ls) (fun w => (w i = x ∧ w (i+1) = y) ∧ P w) := by
  unfold Fill
  rw [List.length_cons, show 2 * (ls.length + 1) = 1 + 1 + 2*ls.length by omega]
  exact ((one_wire i x).join (one_wire (i+1) y)).join rest

private theorem fan_complete {bypass : Bool} {xs u v : List K} (h : Layer bypass xs u v)
    (hb : bypass = false) (i : ℕ) (source : List ℕ) :
    Fill i (fan i source).links fun w => source.map w = xs →
      Linked w i (fan i source).links ∧
      (fan i source).upper.map w = u ∧ (fan i source).lower.map w = v := by
  induction h generalizing i source with
  | empty =>
    refine ⟨fun _ => 0, fun E _ eq => ?_⟩
    simp only [List.map_eq_nil_iff] at eq
    simp [eq, fan, Linked]
  | odd a =>
    refine ⟨fun _ => 0, fun E _ eq => ?_⟩
    obtain ⟨x,rfl,hx⟩ := List.map_eq_singleton_iff.mp eq
    simp only [fan,Linked,List.map_cons,List.map_nil,hx,and_self]
  | bypass => contradiction
  | @pair _ a b x y tail top bottom _ root total _ ih =>
    obtain _ | ⟨a', _ | ⟨b', source⟩⟩ := source
    · exact ⟨fun _ => 0, fun E _ => by simp⟩
    · exact ⟨fun _ => 0, fun E _ => by simp⟩
    rw [fan]
    refine (Fill.pair (a := a') (b := b') x y (ih hb (i+2) source)).map ?_
    intro w tag eq
    simp only [List.map_cons, List.cons.injEq] at eq
    obtain ⟨⟨hx,hy⟩,rest⟩ := tag
    obtain ⟨ha,hb,ht⟩ := eq
    obtain ⟨ok,up,down⟩ := rest ht
    have p := (route_iff.mp (Routed.gate a b x y [] root total)).symm
    simp only [Linked, List.map_cons,hx,hy,ha,hb,p,ok,up,down,and_self]

private theorem gather_complete {bypass : Bool} {xs u v : List K}
    (h : Layer bypass xs u v) (hb : bypass = true) (m : Mask) (i : ℕ) (as bs : List ℕ) :
    Fill i (gather m i as bs).links fun w =>
      Agree (child m xs.length 0) (as.map w) u →
      Agree (child m xs.length 1) (bs.map w) v →
      Linked w i (gather m i as bs).links ∧
      Agree m ((gather m i as bs).outputs.map w) xs := by
  induction h generalizing m i as bs with
  | empty =>
    refine ⟨fun _ => 0, fun E _ ha hb => ?_⟩
    have a := ha.1
    have b := hb.1
    simp only [List.length_map,List.length_nil,List.length_eq_zero_iff] at a b
    simp [a,b,gather,Linked,agree_nil]
  | odd a =>
    refine ⟨fun _ => 0, fun E _ ha hb => ?_⟩
    have b := hb.1
    simp only [List.length_map,List.length_nil,List.length_eq_zero_iff] at b
    subst bs
    obtain _ | ⟨x, _ | ⟨_,_⟩⟩ := as
    · simpa using ha.1
    · rw [List.map_cons,agree_cons] at ha
      exact ⟨by simp [gather,Linked], agree_cons.mpr ⟨ha.1,agree_nil _⟩⟩
    · simpa using ha.1
  | bypass a b =>
    refine ⟨fun _ => 0, fun E _ ha hb => ?_⟩
    obtain _ | ⟨x, _ | ⟨_,_⟩⟩ := as
    · simpa using ha.1
    · obtain _ | ⟨y, _ | ⟨_,_⟩⟩ := bs
      · simpa using hb.1
      · rw [List.map_cons,agree_cons] at ha hb
        exact ⟨by simp [gather,Linked],
          agree_cons.mpr ⟨ha.1,agree_cons.mpr ⟨hb.1,agree_nil _⟩⟩⟩
      · simpa using hb.1
    · simpa using ha.1
  | @pair _ a b x y tail top bottom guard root total rest ih =>
    have pos := List.length_pos_iff.mpr (guard hb)
    have sizes' := sizes rest
    obtain _ | ⟨x', as⟩ := as
    · exact ⟨fun _ => 0, fun E _ ha => by simpa using ha.1⟩
    obtain _ | ⟨y', bs⟩ := bs
    · exact ⟨fun _ => 0, fun E _ _ hb => by simpa using hb.1⟩
    by_cases ne : as.isEmpty = true
    · refine ⟨fun _ => 0, fun E _ ha => ?_⟩
      have len := ha.1
      simp only [List.isEmpty_iff.mp ne,List.length_map,List.length_cons,List.length_nil] at len
      omega
    simp only [gather,ne,List.map_cons,agree_cons,List.length_cons,next_child]
    cases live : needed m with
    | false =>
      simp only [Bool.false_eq_true,↓reduceIte,List.map_cons,agree_cons]
      refine (ih hb (nextPair m) i as bs).map ?_
      intro w recd ha hb
      obtain ⟨ok,eq⟩ := recd ha.2 hb.2
      have both := Bool.or_eq_false_iff.mp live
      exact ⟨ok,by simp [both.1],by simp [both.2],eq⟩
    | true =>
      simp only [Bool.false_eq_true,↓reduceIte,List.map_cons,agree_cons]
      refine (Fill.pair (a := x') (b := y') a b (ih hb (nextPair m) (i+2) as bs)).map ?_
      intro w pair ha hb
      obtain ⟨⟨va,vb⟩,next⟩ := pair
      obtain ⟨ok,eq⟩ := next ha.2 hb.2
      have head (side : ℕ) : child m (tail.length+2) side 0 = true := by
        simpa [child,pos,needed] using live
      have p := route_iff.mp (Routed.gate a b x y [] root total)
      simp only [Linked,va,vb,ha.1 (head 0),hb.1 (head 1),p,ok,true_and,and_self]
      exact ⟨fun _ => trivial,fun _ => trivial,eq⟩

private theorem fan_sizes (i : ℕ) (xs : List ℕ) :
    (fan i xs).upper.length = (xs.length + 1) / 2 ∧
    (fan i xs).lower.length = xs.length / 2 := by
  induction xs using List.twoStepInduction generalizing i with
  | nil | singleton => simp [fan]
  | cons_cons a b xs ih =>
    have h := ih (i+2)
    simp only [fan,List.length_cons]
    omega

private theorem network_complete_indexed {xs ys : List K} (h : Network xs ys)
    (fuel : ℕ) (m : Mask) (i : ℕ) (source : List ℕ) (len : source.length = xs.length)
    (room : xs.length ≤ fuel) :
    Fill i (network fuel m i source).links fun w =>
      source.map w = xs → Linked w i (network fuel m i source).links ∧
      Agree m ((network fuel m i source).outputs.map w) ys := by
  induction h generalizing fuel m i source with
  | direct xs sm =>
    refine ⟨fun _ => 0, fun E _ eq => ?_⟩
    cases fuel <;> simp [network,show source.length < 2 by omega,Linked,eq,Agree]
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
      obtain ⟨sa,sb⟩ := fan_sizes i source
      by_cases skip : xs.length < 2 ∨ active m xs.length = false
      · refine ⟨fun _ => 0, fun E _ eq => ?_⟩
        simp only [network,len,skip,↓reduceIte,eq]
        exact ⟨trivial,agree_inactive (skip.resolve_left (by omega)) sy.symm⟩
      let f := fan i source
      let left := afterLinks i f.links
      let up := child m xs.length 0
      let down := child m xs.length 1
      let upper := network fuel up left f.upper
      let right := afterLinks left upper.links
      let lower := network fuel down right f.lower
      let last := afterLinks right lower.links
      have r1 := fan_complete fork rfl i source
      have r2 := ih₁ fuel up left f.upper (by unfold f; omega) (by omega)
      have r3 := ih₂ fuel down right f.lower (by unfold f; omega) (by omega)
      have r4 := gather_complete endLayer rfl m last upper.outputs lower.outputs
      rw [sy] at r4
      simp only [network,len,ite_eq_right skip,cached_eq]
      simp only [List.append_assoc]
      refine (r1.join (r2.join (r3.join r4))).map ?_
      intro w result input
      obtain ⟨first,l,r,out⟩ := result
      obtain ⟨hf,upper',lower'⟩ := first input
      obtain ⟨hl,el⟩ := l upper'
      obtain ⟨hr,er⟩ := r lower'
      obtain ⟨ho,eo⟩ := out el er
      exact ⟨linked_append hf (linked_append hl (linked_append hr ho)),eo⟩

private theorem linked_nth {w : ℕ → K} {i : ℕ} {ls : Links}
    (p : Linked w i ls) {j a b : ℕ} (h : ls[j]? = some (a,b)) :
    [w (i+2*j),w (i+2*j+1)].Perm [w a,w b] := by
  induction ls generalizing i j with
  | nil => contradiction
  | cons l ls ih =>
    rcases l with ⟨x,y⟩
    rw [Linked] at p
    cases j with
    | zero =>
      simp only [List.getElem?_cons_zero,Option.some.injEq,Prod.mk.injEq] at h
      rw [← h.1,← h.2]
      exact p.1
    | succ j =>
      rw [List.getElem?_cons_succ] at h
      rw [show i + 2 * (j + 1) = i + 2 + 2 * j by omega]
      exact ih p.2 h

private theorem pad {src dst : List F} {slots rom ram : ℕ}
    (ns : src.length = rom+ram+slots) (nd : dst.length = slots+ram)
    (le : (dst : Multiset F) ≤ src) :
    ∃ ys, src.Perm ys ∧ keep slots rom ys = dst := by
  obtain ⟨m,e⟩ := Multiset.le_iff_exists_add.mp le
  let extra := m.toList
  have p : src.Perm (dst ++ extra) :=
    Multiset.coe_eq_coe.mp (by rw [← Multiset.coe_add, Multiset.coe_toList, e])
  have size := p.length_eq
  rw [List.length_append] at size
  let front := dst.take slots
  let back := dst.drop slots
  have n : front.length = slots := by simp [front,nd]
  have r : extra.length = rom := by omega
  have split : dst = front ++ back := (List.take_append_drop slots dst).symm
  refine ⟨front ++ (extra ++ back),p.trans ?_,?_⟩
  · rw [split,List.append_assoc]
    exact List.perm_append_comm.append_left _
  · rw [keep,← n,← r,List.take_left,← List.drop_drop,List.drop_left,List.drop_left]
    exact split.symm

private def topology (l : Layout) :=
  let n := l.rom+l.ram+l.slots
  network n (outside l.slots l.rom) n (List.range n)

private def sameLinks (l : Layout) (r : Routing) : Bool :=
  let plan := topology l
  (r.switches.toList.map fun s => (s.first,s.second)) == plan.links &&
    r.outputs.toList == keep l.slots l.rom plan.outputs

private def checkTopology (l : Layout) : Bool :=
  sameLinks l (routingPlan l.slots l.rom l.ram)

private theorem routable_of_checkTopology {l : Layout} (h : checkTopology l = true) :
    Routable l := by
  intro src dst ns nd le
  let r := routingPlan l.slots l.rom l.ram
  obtain ⟨ys,p,k⟩ := pad ns nd le
  let n := l.rom+l.ram+l.slots
  have hnet := network_complete (p.map toZ)
  have ass := network_complete_indexed hnet n (outside l.slots l.rom) n (List.range n)
    (by simp [n,ns]) (by simp [n,ns])
  obtain ⟨route,run⟩ := ass
  let w := fun i => if i < n then src.getD i 0 else route (i-n)
  have input : (List.range n).map w = src := by
    refine List.ext_getElem (by simp [n,ns]) ?_
    intro i _ hi
    have lt : i < n := by unfold n; rwa [← ns]
    rw [List.getElem_map,List.getElem_range]
    simp only [w,lt,↓reduceIte,List.getD_eq_getElem _ _ hi]
  have tag (j : ℕ) (_ : j < 2 * (topology l).links.length) : w (n+j) = route j := by
    simp [w]
  obtain ⟨links,agree⟩ := run w tag (by rw [← List.map_map,input])
  change Linked (toZ ∘ w) n (topology l).links at links
  change Agree (outside l.slots l.rom) ((topology l).outputs.map (toZ ∘ w)) (ys.map toZ) at agree
  change sameLinks l r = true at h
  simp only [sameLinks,Bool.and_eq_true,beq_iff_eq] at h
  refine ⟨w,by rw [ns]; exact input,?_,?_⟩
  · intro j
    have hs : (topology l).links[j.val]? = some (r.switches[j].first,r.switches[j].second) := by
      rw [← h.1,List.getElem?_map,Array.getElem?_toList,Array.getElem?_eq_getElem j.isLt]
      rfl
    have perm := (linked_nth links hs).map ofZ
    rw [ns]
    simpa only [List.map_cons,List.map_nil,Function.comp_apply,ofZ_toZ] using perm
  · change r.outputs.toList.map w = dst
    apply List.map_injective_iff.mpr toZ_injective
    rw [h.2, List.map_map, keep_map, agree_keep agree, ← keep_map, k]

end CreateHistory.JointCircuit.Lowering
