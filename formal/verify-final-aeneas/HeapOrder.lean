import SortPort

open compiler_delivery
open Aeneas Aeneas.Std Result ControlFlow
open CompressionTrace
open nightstream_fprime.bounded_depth.expand

namespace Nightstream.PortSort

private abbrev Entry := Usize × U64
private abbrev Port := Slice Entry
private abbrev State := Port × Usize
private def key (s : Port) (i : Nat) : Nat := s.val[i]!.1.val
private def Child (j i : Nat) : Prop := j = 2*i+1 ∨ j = 2*i+2

private def Heap (s : Port) (lo n : Nat) : Prop :=
  ∀ r c, lo ≤ r → c < n → Child c r → key s c ≤ key s r

private structure Sifting (s : Port) (lo n hole : Nat) : Prop where
  floor : lo ≤ hole
  edges : ∀ r c, lo ≤ r → r ≠ hole → c < n → Child c r → key s c ≤ key s r
  upper : ∀ r c, lo ≤ r → Child hole r → c < n → Child c hole → key s c ≤ key s r

private structure Frame (s t : Port) (n : Nat) : Prop where
  len : t.val.length = s.val.length
  tail : ∀ i, n ≤ i → key t i = key s i
  upper : ∀ m, (∀ i, i < n → key s i ≤ m) → ∀ i, i < n → key t i ≤ m

private theorem Frame.refl (s : Port) (n : Nat) : Frame s s n := ⟨rfl, fun _ _ => rfl, fun _ h => h⟩

private theorem Frame.trans {a b c : Port} {n} (ab : Frame a b n) (bc : Frame b c n) : Frame a c n :=
  ⟨bc.len.trans ab.len, fun i h => (bc.tail i h).trans (ab.tail i h), fun m h => bc.upper m (ab.upper m h)⟩

private structure Swapped (a b : Port) (r c : Nat) : Prop where
  len : b.val.length = a.val.length
  moved : ∀ i, key b i = if i = r then key a c else if i = c then key a r else key a i

private theorem swapRows {a b : Port} {r c : Usize} (hr : r.val < a.val.length) (hc : c.val < a.val.length)
    (made : core.slice.Slice.swap a r c = .ok b) : Swapped a b r.val c.val := by
  have spec := core.slice.Slice.swap_spec a r c hr hc
  rw [made, WP.spec_ok] at spec
  obtain ⟨len,rc,cr,away⟩ := spec
  refine ⟨len, fun i => ?_⟩
  by_cases ir : i = r.val
  · subst i; simp [key,rc]
  · by_cases ic : i = c.val
    · subst i; simp [key,ir,cr]
    · simp [key,ir,ic,away i ir ic]

private theorem Swapped.frame {a b : Port} {r c n : Nat} (swap : Swapped a b r c)
    (hr : r < n) (hc : c < n) : Frame a b n := by
  refine ⟨swap.len,?_,?_⟩
  · intro i hi
    simp [swap.moved, show i ≠ r by omega, show i ≠ c by omega]
  · intro m h i hi
    rw [swap.moved]; split <;> first | exact h _ hc | (split <;> first | exact h _ hr | exact h _ hi)

private theorem restore {s : Port} {lo n r} (broken : Sifting s lo n r)
    (root : ∀ j, j < n → Child j r → key s j ≤ key s r) : Heap s lo n := by
  intro i j li jn edge
  by_cases e : i = r
  · exact e ▸ root j jn (e ▸ edge)
  · exact broken.edges i j li e jn edge

private theorem advance {a b : Port} {lo n r c} (broken : Sifting a lo n r) (edge : Child c r)
    (valid : c < n) (maximal : ∀ i, i < n → Child i r → key a i ≤ key a c)
    (larger : key a r ≤ key a c) (swap : Swapped a b r c) : Sifting b lo n c := by
  have lt : r < c := by rcases edge with h|h <;> omega
  refine ⟨by have := broken.floor; omega, ?_, ?_⟩
  · intro t j floor tc jn e
    by_cases tr : t = r
    · subst t
      rw [swap.moved j, swap.moved r]
      have jr : j ≠ r := by rcases e with h|h <;> omega
      simp only [jr, ↓reduceIte]
      split
      · exact larger
      · exact maximal j jn e
    · have jc : j ≠ c := by intro h; rcases edge with h'|h' <;> rcases e with e'|e' <;> omega
      rw [swap.moved j, swap.moved t]
      simp only [jc,tr,tc, ↓reduceIte]
      split
      · rename_i jr
        exact broken.upper t c floor (jr ▸ e) valid edge
      · exact broken.edges t j floor tr jn e
  · intro t j floor ct jn e
    have tr : t = r := by rcases edge with h|h <;> rcases ct with h'|h' <;> omega
    subst t
    have jc : j ≠ c := by rcases e with h|h <;> omega
    have jr : j ≠ r := by rcases e with h|h <;> omega
    simp only [swap.moved, jr, jc, ↓reduceIte]
    exact broken.edges c j (by have := broken.floor; omega) (by omega) jn e

private theorem readKey {p : Port} {i : Usize} {x : Entry} (room : i.val < p.val.length)
    (read : p.index_usize i = .ok x) : x.1.val = key p i.val := by
  have spec := Slice.index_usize_spec p i room
  rw [read, WP.spec_ok] at spec
  rw [spec]; unfold key; rw [getElem!_pos p.val i.val room]

private def chooseChild (s : Port) (l n : Usize) : Result Usize :=
  if l.wrapping_add 1#usize < n then do
    let (a,_) ← s.index_usize l
    let (b,_) ← s.index_usize (l.wrapping_add 1#usize)
    if a < b then .ok (l.wrapping_add 1#usize) else .ok l
  else .ok l

private theorem chosen {s : Port} {r l n c : Usize} (bound : n.val ≤ s.val.length)
    (ll : l.val = 2*r.val+1) (rr : (l.wrapping_add 1#usize).val = 2*r.val+2)
    (leftRoom : l.val < n.val) (run : chooseChild s l n = .ok c) :
    Child c.val r.val ∧ c.val < n.val ∧
      ∀ j, j < n.val → Child j r.val → key s j ≤ key s c.val := by
  unfold chooseChild at run
  split at run
  · rename_i room
    change (l.wrapping_add 1#usize).val < n.val at room
    obtain ⟨⟨a,av⟩, readA, run⟩ := returned run
    obtain ⟨⟨b,bv⟩, readB, run⟩ := returned run
    have ka := readKey (Nat.lt_of_lt_of_le leftRoom bound) readA
    have kb := readKey (Nat.lt_of_lt_of_le room bound) readB
    change (if a < b then .ok (l.wrapping_add 1#usize) else Result.ok l) = .ok c at run
    split at run
    · rename_i lt
      cases Result.ok.injEq.mp run
      refine ⟨Or.inr rr, room, ?_⟩
      intro j _ edge
      rcases edge with e|e
      · rw [← ll.trans e.symm, ← ka, ← kb]
        exact Nat.le_of_lt lt
      · rw [rr,e]
    · rename_i ge
      cases Result.ok.injEq.mp run
      refine ⟨Or.inl ll, leftRoom, ?_⟩
      intro j _ edge
      rcases edge with e|e
      · rw [ll,e]
      · rw [← rr.trans e.symm, ← ka, ← kb]
        exact Nat.le_of_not_lt ge
  · rename_i stop
    change ¬(l.wrapping_add 1#usize).val < n.val at stop
    cases Result.ok.injEq.mp run
    refine ⟨Or.inl ll, leftRoom, ?_⟩
    intro j h edge
    have eq : j = l.val := by rcases edge with h'|h' <;> omega
    rw [eq]

private theorem siftOrdered {p out : Port} (r n : Usize) (lo : Nat)
    (bound : n.val ≤ p.val.length) (broken : Sifting p lo n.val r.val)
    (run : sift_down p r n = .ok out) : Heap out lo n.val ∧ Frame p out n.val := by
  apply loopOfSuccess (α := State) (fun (s,i) => sift_down_loop.body n s i)
    (fun x : State => Sifting x.1 lo n.val x.2.val ∧ Frame p x.1 n.val)
    (fun s => Heap s lo n.val ∧ Frame p s n.val) _ (p,r) out ⟨broken,.refl _ _⟩ run
  rintro ⟨s,i⟩ action ⟨invariant,frame⟩ step
  change Sifting s lo n.val i.val at invariant
  change Frame p s n.val at frame
  change sift_down_loop.body n s i = .ok action at step
  have limit : n.val ≤ s.val.length := frame.len ▸ bound
  obtain ⟨half, div, dh⟩ := UScalar.div_spec n (y := 2#usize) (by decide)
  change half.val = n.val / 2 at dh
  simp only [sift_down_loop.body, div, lift, bind_ok] at step
  split at step
  · rename_i inside
    change i.val < half.val at inside
    let l := (Usize.wrapping_mul 2#usize i).wrapping_add 1#usize
    have ceiling := UScalar.hSize n
    have enough : 2*i.val+2 ≤ n.val := by omega
    have product : (Usize.wrapping_mul 2#usize i).val = 2*i.val := by
      rw [Usize.wrapping_mul_val_eq]
      exact Nat.mod_eq_of_lt (by change 2*i.val < _; omega)
    have left : l.val = 2*i.val+1 := by
      unfold l
      rw [Usize.wrapping_add_val_eq, product]
      exact Nat.mod_eq_of_lt (by change 2*i.val+1 < _; omega)
    have right : (l.wrapping_add 1#usize).val = 2*i.val+2 := by
      rw [Usize.wrapping_add_val_eq, left]
      exact Nat.mod_eq_of_lt (by change 2*i.val+2 < _; omega)
    obtain ⟨c,choice,step⟩ := returned step
    change chooseChild s l n = .ok c at choice
    obtain ⟨edge,valid,maximum⟩ := chosen limit left right (by omega) choice
    obtain ⟨⟨a,av⟩, readA, step⟩ := returned step
    obtain ⟨⟨b,bv⟩, readB, step⟩ := returned step
    have ki := readKey (by omega : i.val < s.val.length) readA
    have kc := readKey (Nat.lt_of_lt_of_le valid limit) readB
    change (if a ≥ b then Result.ok (ControlFlow.done s) else do
      let moved ← core.slice.Slice.swap s i c
      Result.ok (ControlFlow.cont (moved,c))) = .ok action at step
    split at step
    · rename_i done
      cases Result.ok.injEq.mp step
      refine ⟨restore invariant (fun j h e => (maximum j h e).trans ?_),frame⟩
      rw [← kc, ← ki]
      exact done
    · rename_i growing
      obtain ⟨next,moved,step⟩ := returned step
      cases Result.ok.injEq.mp step
      have swap := swapRows (by omega : i.val < s.val.length) (Nat.lt_of_lt_of_le valid limit) moved
      refine ⟨advance invariant edge valid maximum ?_ swap, frame.trans (swap.frame (by omega) valid)⟩
      rw [← ki, ← kc]
      exact Nat.le_of_lt (Nat.lt_of_not_ge growing)
  · rename_i outside
    cases Result.ok.injEq.mp step
    change ¬i.val < half.val at outside
    refine ⟨restore invariant ?_,frame⟩
    intro j h edge
    rcases edge with e|e <;> omega

private theorem predecessor (i : Usize) (positive : 0 < i.val) :
    (i.wrapping_sub 1#usize).val + 1 = i.val := by
  rw [Usize.wrapping_sub_val_eq]
  have sz := i.hSize
  rw [show (1#usize).val = 1 by rfl,
    show i.val + (UScalar.size .Usize - 1) = (i.val - 1) + UScalar.size .Usize by omega,
    Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  omega

private theorem heapBuilt {p out : Port} (n r : Usize) (hlen : n.val = p.val.length)
    (half : r.val = n.val/2)
    (run : sort_port_loop0 p n r = .ok out) : Heap out 0 n.val ∧ n.val = out.val.length := by
  apply loopOfSuccess (α := State) (fun (s,i) => sort_port_loop0.body n s i)
    (fun x : State => Heap x.1 x.2.val n.val ∧ n.val = x.1.val.length)
    (fun s => Heap s 0 n.val ∧ n.val = s.val.length) _ (p,r) out ?_ run
  · rintro ⟨s,i⟩ action ⟨heap,len⟩ step
    change Heap s i.val n.val at heap
    change n.val = s.val.length at len
    change sort_port_loop0.body n s i = .ok action at step
    unfold sort_port_loop0.body at step
    split at step
    · rename_i pos
      have h := predecessor i pos
      simp only [lift, bind_ok] at step
      obtain ⟨next,moved,step⟩ := returned step
      cases Result.ok.injEq.mp step
      have broken : Sifting s (i.wrapping_sub 1#usize).val n.val (i.wrapping_sub 1#usize).val := by
        refine ⟨le_rfl, fun u j bound diff jn edge => heap u j (by omega) jn edge, ?_⟩
        intro u j lower edge
        rcases edge with h'|h' <;> omega
      obtain ⟨repaired,frame⟩ := siftOrdered _ _ _ len.le broken moved
      exact ⟨repaired,len.trans frame.len.symm⟩
    · rename_i stop
      cases Result.ok.injEq.mp step
      have z : i.val = 0 := by change ¬ 0 < i.val at stop; omega
      exact ⟨z ▸ heap,len⟩
  · refine ⟨?_, hlen⟩
    intro u j ur jn edge
    change r.val ≤ u at ur
    rcases edge with h|h <;> omega

private theorem rootMax {s : Port} {n : Nat} (heap : Heap s 0 n)
    (i : Nat) (inside : i < n) : key s i ≤ key s 0 := by
  induction i using Nat.strong_induction_on with
  | ind i ih =>
    by_cases first : i = 0
    · rw [first]
    · let parent := (i-1)/2
      have lower : parent < i := by dsimp [parent]; omega
      have edge : Child i parent := by unfold Child parent; omega
      exact (heap parent i (Nat.zero_le _) inside edge).trans (ih parent lower (by omega))

private def OrderedBeyond (s : Port) (n : Nat) : Prop :=
  ∀ i j, i < j → j < s.val.length → n ≤ j → key s i ≤ key s j

private theorem Frame.ordered {s out : Port} {n : Nat} (frame : Frame s out n)
    (ordered : OrderedBeyond s n) : OrderedBeyond out n := by
  intro i j ij jn beyond
  have inside := frame.len ▸ jn
  rw [frame.tail j beyond]
  by_cases active : i < n
  · exact frame.upper (key s j) (fun a ha => ordered a j (by omega) inside beyond) i active
  · rw [frame.tail i (by omega)]
    exact ordered i j ij inside beyond

private theorem extractedMax {s swapped : Port} {m : Nat}
    (heap : Heap s 0 (m+1)) (nonzero : 0 < m)
    (ordered : OrderedBeyond s (m+1)) (moved : Swapped s swapped 0 m) :
    Sifting swapped 0 m 0 ∧ OrderedBeyond swapped m := by
  refine ⟨⟨le_rfl,?_,?_⟩,?_⟩
  · intro r j _ nonroot inside edge
    have below : r < j := by rcases edge with h|h <;> omega
    simp only [moved.moved, show j ≠ 0 by omega, show j ≠ m by omega, nonroot, show r ≠ m by omega, ↓reduceIte]
    exact heap r j (Nat.zero_le r) (by omega) edge
  · intro r j _ impossible
    rcases impossible with h|h <;> omega
  · intro i j ij jn last
    by_cases eq : j = m
    · subst j
      rw [moved.moved i, moved.moved m]
      simp only [show m ≠ 0 by omega, show i ≠ m by omega, ↓reduceIte]
      split <;> apply rootMax heap _ (by omega)
    · have beyond : m+1 ≤ j := by omega
      exact (moved.frame (by omega : 0 < m+1) (by omega)).ordered ordered i j ij jn beyond

private theorem drainedOrdered {s out : Port} (n : Usize) (initial : Heap s 0 n.val)
    (size : n.val = s.val.length)
    (run : sort_port_loop1 s n = .ok out) : OrderedBeyond out 0 := by
  apply loopOfSuccess (α := State) (fun (p,e) => sort_port_loop1.body p e)
    (fun x : State => Heap x.1 0 x.2.val ∧ OrderedBeyond x.1 x.2.val ∧ x.2.val ≤ x.1.val.length)
    (fun p => OrderedBeyond p 0) _ (s,n) out ?_ run
  · rintro ⟨p,e⟩ action ⟨heap,ordered,limit⟩ step
    change Heap p 0 e.val at heap
    change OrderedBeyond p e.val at ordered
    change e.val ≤ p.val.length at limit
    change sort_port_loop1.body p e = .ok action at step
    unfold sort_port_loop1.body at step
    split at step
    · rename_i active
      change 1 < e.val at active
      let m := e.wrapping_sub 1#usize
      have dec : m.val+1 = e.val := predecessor _ (by omega)
      simp only [lift,bind_ok] at step
      obtain ⟨tmp,exchange,step⟩ := returned step
      obtain ⟨next,restore,step⟩ := returned step
      cases Result.ok.injEq.mp step
      have swap := swapRows (by change 0 < p.val.length; omega) (by change m.val < p.val.length; omega) exchange
      change Swapped p tmp 0 m.val at swap
      obtain ⟨hole,remaining⟩ := extractedMax (dec ▸ heap) (by omega) (dec ▸ ordered) swap
      have lim : m.val ≤ tmp.val.length := by rw [swap.len]; omega
      obtain ⟨fixed,frame⟩ := siftOrdered 0#usize m 0 lim hole restore
      exact ⟨fixed,frame.ordered remaining,frame.len ▸ lim⟩
    · rename_i endHeap
      change ¬1 < e.val at endHeap
      cases Result.ok.injEq.mp step
      intro i j ij size _
      exact ordered i j ij size (by omega)
  · refine ⟨initial, ?_, size.le⟩
    intro i j _ inside past
    change j < s.val.length at inside
    change n.val ≤ j at past
    omega

theorem sorted {s out : Port} (run : sort_port s = .ok out) :
    out.val.Pairwise (fun a b => a.1.val ≤ b.1.val) := by
  obtain ⟨half, div, val⟩ := UScalar.div_spec s.len (y := 2#usize) (by decide)
  simp only [sort_port, div, bind_ok] at run
  obtain ⟨heap,made,drained⟩ := returned run
  obtain ⟨bounded,size⟩ := heapBuilt s.len half rfl val made
  have ordered := drainedOrdered s.len bounded size drained
  apply List.pairwise_iff_getElem.mpr
  intro i j hi hj ij
  have h := ordered i j ij hj (Nat.zero_le _)
  unfold key at h
  rw [getElem!_pos out.val i hi, getElem!_pos out.val j hj] at h
  exact h

end Nightstream.PortSort

open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``Nightstream.PortSort.sorted
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let extra := deps.toList.filter fun dep => !allowed.contains dep
  unless extra.isEmpty do throwError m!"Unexpected assumptions in sorted: {extra}"
