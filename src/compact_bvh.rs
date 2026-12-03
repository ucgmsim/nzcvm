//! A memory-compact, query-only BVH over a mesh's simplices.
//!
//! The tree is built with the `bvh` crate (parallel SAH build) and then
//! converted into this representation, which is what the mesh actually keeps:
//!
//! * only *internal* nodes are stored — leaves are encoded as [`ChildSlot`]s
//!   pointing directly into the simplex array;
//! * child indices are `u32` instead of `usize`, and the never-queried
//!   `parent_index` is dropped;
//! * subtrees of up to [`MAX_LEAF_SIZE`] simplices are collapsed into a single
//!   leaf, and the simplices are reordered so each leaf's simplices are
//!   contiguous in memory.
//!
//! With `Real = f32` a [`CompactNode`] is 56 bytes and there are at most
//! `⌈n / 2⌉` of them, compared to `2n - 1` nodes of 80 bytes each for the
//! `bvh` crate's tree.

use bitfield_struct::bitfield;
use bvh::aabb::Aabb;
use bvh::bvh::{Bvh, BvhNode};
use deepsize::{Context, DeepSizeOf};
use nalgebra::{Point3, Point4};
use smallvec::SmallVec;

use crate::real::Real;
use crate::simplex::Simplex;

/// Maximum number of simplices collapsed into a single leaf.
///
/// Simplices within a leaf are contiguous, so testing them is a linear scan
/// of adjacent 48-byte records — cheap compared to extra node traversal.
pub const MAX_LEAF_SIZE: u32 = 4;

/// Largest simplex index a [`ChildSlot`] payload can hold.
const MAX_START: u32 = (1 << 29) - 1;

const STACK_CAPACITY: usize = 16;

/// A contiguous run of simplices forming one leaf.
#[derive(Clone, Copy, Debug)]
struct LeafRange {
    start: u32,
    count: u32,
}

impl LeafRange {
    fn end(self) -> u32 {
        self.start + self.count
    }
}

/// What a [`ChildSlot`] points at.
#[derive(Clone, Copy)]
enum Child {
    /// Index into [`CompactBvh::nodes`].
    Node(u32),
    Leaf(LeafRange),
}

/// A [`Child`] packed into 4 bytes.
///
/// `Child` itself is 8 bytes — a `u32` payload leaves no niche for the
/// discriminant — so the tag, the leaf size and the payload share one word.
/// The layout is declared rather than hand-shifted; [`ChildSlot::unpack`]
/// recovers a [`Child`] on the stack and the optimiser folds it away.
#[bitfield(u32)]
struct ChildSlot {
    /// Node index, or the first simplex of a leaf.  29 bits limits a single
    /// mesh to 2^29 (~537 M) simplices.
    #[bits(29)]
    payload: u32,
    /// Simplices in the leaf, `1..=`[`MAX_LEAF_SIZE`]; unused for nodes.
    #[bits(2, default = 1, from = count_from_bits, into = count_into_bits)]
    count: u32,
    is_leaf: bool,
}

const fn count_from_bits(bits: u8) -> u32 {
    bits as u32 + 1
}

const fn count_into_bits(count: u32) -> u8 {
    (count - 1) as u8
}

impl ChildSlot {
    fn node(index: u32) -> Self {
        Self::new().with_payload(index)
    }

    fn leaf(range: LeafRange) -> Self {
        debug_assert!((1..=MAX_LEAF_SIZE).contains(&range.count));
        Self::new()
            .with_is_leaf(true)
            .with_payload(range.start)
            .with_count(range.count)
    }

    fn unpack(self) -> Child {
        if self.is_leaf() {
            Child::Leaf(LeafRange {
                start: self.payload(),
                count: self.count(),
            })
        } else {
            Child::Node(self.payload())
        }
    }
}

/// One child of an internal node: its bounding box and where it lives.
#[derive(Clone, Copy)]
struct ChildRef {
    aabb: Aabb<Real, 3>,
    slot: ChildSlot,
}

/// One internal node: both of its children.
#[derive(Clone, Copy)]
struct CompactNode {
    left: ChildRef,
    right: ChildRef,
}

#[cfg(not(feature = "high_precision"))]
const _: () = assert!(std::mem::size_of::<CompactNode>() == 56);

pub struct CompactBvh {
    nodes: Vec<CompactNode>,
    /// The root child slot (a leaf for meshes of ≤ `MAX_LEAF_SIZE`
    /// simplices), or `None` for an empty mesh.
    root: Option<ChildSlot>,
}

impl DeepSizeOf for CompactBvh {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        self.nodes.capacity() * std::mem::size_of::<CompactNode>()
    }
}

/// Number of shapes in each subtree of the source tree, indexed by node.
fn subtree_counts(nodes: &[BvhNode<Real, 3>]) -> Vec<u32> {
    fn count(nodes: &[BvhNode<Real, 3>], counts: &mut [u32], i: usize) -> u32 {
        let c = match nodes[i] {
            BvhNode::Leaf { .. } => 1,
            BvhNode::Node {
                child_l_index,
                child_r_index,
                ..
            } => count(nodes, counts, child_l_index) + count(nodes, counts, child_r_index),
        };
        counts[i] = c;
        c
    }
    let mut counts = vec![0u32; nodes.len()];
    if !nodes.is_empty() {
        count(nodes, &mut counts, 0);
    }
    counts
}

/// Append the shape indices of every leaf under `i` to `order`.
fn collect_shapes(nodes: &[BvhNode<Real, 3>], order: &mut Vec<u32>, i: usize) {
    match nodes[i] {
        BvhNode::Leaf { shape_index, .. } => order.push(shape_index as u32),
        BvhNode::Node {
            child_l_index,
            child_r_index,
            ..
        } => {
            collect_shapes(nodes, order, child_l_index);
            collect_shapes(nodes, order, child_r_index);
        }
    }
}

impl CompactBvh {
    /// Convert a freshly built `bvh` crate tree over `num_shapes` shapes.
    ///
    /// Returns the compact tree together with the leaf-order permutation:
    /// `order[new_index] = old_shape_index`.  The caller must gather its
    /// per-simplex arrays through `order` so that leaf slots index correctly.
    pub fn from_bvh(tree: &Bvh<Real, 3>, num_shapes: usize) -> (Self, Vec<u32>) {
        assert!(
            num_shapes <= MAX_START as usize,
            "mesh exceeds the compact BVH limit of 2^29 simplices"
        );
        if num_shapes == 0 {
            return (
                Self {
                    nodes: Vec::new(),
                    root: None,
                },
                Vec::new(),
            );
        }

        let counts = subtree_counts(&tree.nodes);
        let mut nodes = Vec::with_capacity(num_shapes / 2);
        let mut order = Vec::with_capacity(num_shapes);

        fn emit(
            src: &[BvhNode<Real, 3>],
            counts: &[u32],
            nodes: &mut Vec<CompactNode>,
            order: &mut Vec<u32>,
            i: usize,
        ) -> ChildSlot {
            if counts[i] <= MAX_LEAF_SIZE {
                let start = order.len() as u32;
                collect_shapes(src, order, i);
                return ChildSlot::leaf(LeafRange {
                    start,
                    count: counts[i],
                });
            }
            // A subtree holding more than one shape is always a `Node`.
            let BvhNode::Node {
                child_l_index,
                child_l_aabb,
                child_r_index,
                child_r_aabb,
                ..
            } = src[i]
            else {
                unreachable!("leaf node with subtree count > 1")
            };
            // The children's slots are only known once they have been
            // emitted, so reserve this node first and patch them in after.
            let index = nodes.len() as u32;
            let placeholder = ChildSlot::node(0);
            nodes.push(CompactNode {
                left: ChildRef {
                    aabb: child_l_aabb,
                    slot: placeholder,
                },
                right: ChildRef {
                    aabb: child_r_aabb,
                    slot: placeholder,
                },
            });
            let left = emit(src, counts, nodes, order, child_l_index);
            let right = emit(src, counts, nodes, order, child_r_index);
            nodes[index as usize].left.slot = left;
            nodes[index as usize].right.slot = right;
            ChildSlot::node(index)
        }

        let root = emit(&tree.nodes, &counts, &mut nodes, &mut order, 0);
        nodes.shrink_to_fit();
        (
            Self {
                nodes,
                root: Some(root),
            },
            order,
        )
    }

    /// The first simplex containing `point`, and the point's barycentric
    /// coordinates in it: see [`Self::descend`] for which is first.
    #[inline]
    pub fn locate(
        &self,
        simplices: &[Simplex],
        point: Point3<Real>,
    ) -> Option<(usize, Point4<Real>)> {
        self.descend(simplices, point, &mut NoRecord)
    }

    /// The first simplex containing `point` and the point's barycentric
    /// coordinates in it, as [`locate`] finds them, bit for bit, whatever
    /// `hint` holds; but found without descending the tree when `point` is
    /// close enough to a point that recorded `hint`. See [`Hint`]. The hint
    /// must have been recorded on this tree.
    ///
    /// [`locate`]: Self::locate
    pub fn locate_hinted(
        &self,
        simplices: &[Simplex],
        point: Point3<Real>,
        hint: &mut Hint,
    ) -> Option<(usize, Point4<Real>)> {
        if hint.region.contains(&point) {
            // Leaves past those the descent scanned are empty.
            if let Some(found) = hint
                .leaves
                .iter()
                .find_map(|&leaf| scan(simplices, leaf, &point))
            {
                #[cfg(test)]
                {
                    hint.hits += 1;
                }
                hint.misses = 0;
                hint.recorded = false;
                hint.level = hint.level.saturating_sub(1);
                return Some(found);
            }
        }
        // Recording costs about half a descent. Points in no order would
        // pay it at every miss and never use the hint, so in a run of
        // misses the hint is recorded at every `2^level`-th, `level` rising
        // with each recorded hint the next point can't use and falling
        // with each hit. It starts at `START_LEVEL`, so a batch of a few
        // points records nothing.
        let misses = hint.misses.wrapping_add(1);
        let record = misses & ((1 << hint.level) - 1) == 0;
        let found = if record {
            self.locate_recording(simplices, point, hint)
        } else {
            self.locate(simplices, point)
        };
        // A point outside the mesh says nothing of the order.
        if found.is_some() {
            if hint.recorded {
                hint.level = (hint.level + 1).min(MAX_LEVEL);
            }
            hint.misses = misses;
            hint.recorded = record;
        }
        found
    }

    /// [`locate`](Self::locate), the same descent, setting `hint` to how it
    /// went if it finds a simplex.
    #[inline(never)]
    fn locate_recording(
        &self,
        simplices: &[Simplex],
        point: Point3<Real>,
        hint: &mut Hint,
    ) -> Option<(usize, Point4<Real>)> {
        let mut recording = Recording {
            region: Aabb::infinite(),
            outside: SmallVec::new(),
            leaves: [LeafRange { start: 0, count: 0 }; MAX_LEAVES],
            scanned: 0,
        };
        let found = self.descend(simplices, point, &mut recording)?;
        let Recording {
            mut region,
            outside,
            leaves,
            scanned,
        } = recording;
        hint.region = Aabb::empty();
        if scanned > MAX_LEAVES {
            return Some(found);
        }
        // Out of each box that didn't hold the point. Most are clear of
        // the region already.
        for &other in &outside {
            if region.intersects_aabb(other) && !cut(&mut region, other, &point) {
                return Some(found);
            }
        }
        hint.region = region;
        hint.leaves = leaves;
        Some(found)
    }

    /// The descent every lookup makes, telling `recorder` how it goes. It
    /// pops the root, then repeatedly pops a slot: for a node it tests the
    /// boxes of both children against `point` and pushes, left then right,
    /// those that hold it; for a leaf it scans the simplices in index order
    /// and stops at the first that contains `point`.
    #[inline(always)]
    fn descend<'a, R: Recorder<'a>>(
        &'a self,
        simplices: &[Simplex],
        point: Point3<Real>,
        recorder: &mut R,
    ) -> Option<(usize, Point4<Real>)> {
        let mut stack: SmallVec<[ChildSlot; STACK_CAPACITY]> = SmallVec::new();
        stack.extend(self.root);
        while let Some(slot) = stack.pop() {
            match slot.unpack() {
                Child::Leaf(range) => {
                    recorder.leaf(range);
                    if let Some(found) = scan(simplices, range, &point) {
                        return Some(found);
                    }
                }
                Child::Node(index) => {
                    let node = &self.nodes[index as usize];
                    for child in [&node.left, &node.right] {
                        if child.aabb.contains(&point) {
                            recorder.held(&child.aabb);
                            stack.push(child.slot);
                        } else {
                            recorder.missed(&child.aabb);
                        }
                    }
                }
            }
        }
        None
    }

    /// Maximum depth of the tree (0 when the root is a single leaf).
    pub fn depth(&self) -> usize {
        fn go(nodes: &[CompactNode], slot: ChildSlot) -> usize {
            match slot.unpack() {
                Child::Leaf(_) => 0,
                Child::Node(index) => {
                    let node = &nodes[index as usize];
                    1 + go(nodes, node.left.slot).max(go(nodes, node.right.slot))
                }
            }
        }
        self.root.map_or(0, |root| go(&self.nodes, root))
    }
}

/// Most leaves a [`Hint`] holds.
const MAX_LEAVES: usize = 6;

/// In a run of misses, [`CompactBvh::locate_hinted`] records a hint at
/// least every `2^MAX_LEVEL`-th.
const MAX_LEVEL: u8 = 12;

/// A new [`Hint`] is first recorded at the `2^START_LEVEL`-th miss.
pub(crate) const START_LEVEL: u8 = 4;

/// How [`CompactBvh::locate_hinted`] last descended the tree, so that the
/// next point need not if the descent would go the same way.
///
/// The descent ([`CompactBvh::descend`]) is deterministic: its course is
/// decided by its box tests and its scans of leaves alone.
///
/// A hint holds the leaves one descent scanned, in order, and `region`, a
/// box around its point inside every box it tested that held the point and
/// strictly outside every box that did not (outside by at least a float
/// step, cut along whichever axis keeps most of the region). For any point
/// in `region` each of those box tests comes out the same, so its descent
/// pops the same slots and scans the same leaves in the same order, until
/// one of them has a simplex containing the point. If one does, the first
/// such simplex is the descent's answer, with the same barycentric
/// coordinates, computed the same way. If none does, the descent goes on
/// past the recorded ones and must be run.
///
/// The result therefore never depends on the hint, only the cost: a point
/// in the region pays a box test and a scan of a few simplices instead of
/// a descent through some twenty levels. Consecutive points of a grid
/// column or along a fault usually fall in the region the point before
/// recorded; a point exactly on a mesh face or vertex is held by the boxes
/// on both sides of it, so its region is flat there and the next point,
/// off the face, misses.
#[derive(Clone, Copy, Debug)]
pub struct Hint {
    region: Aabb<Real, 3>,
    /// Unused entries are empty.
    leaves: [LeafRange; MAX_LEAVES],
    /// Points located since the last found through the hint.
    misses: u32,
    /// Whether the last of them recorded the hint.
    recorded: bool,
    /// See [`CompactBvh::locate_hinted`].
    level: u8,
    #[cfg(test)]
    hits: u64,
}

impl Default for Hint {
    /// A hint no point is in.
    fn default() -> Self {
        Self {
            region: Aabb::empty(),
            leaves: [LeafRange { start: 0, count: 0 }; MAX_LEAVES],
            misses: 0,
            recorded: false,
            level: START_LEVEL,
            #[cfg(test)]
            hits: 0,
        }
    }
}

#[cfg(test)]
impl Hint {
    /// How many points were found through the hint.
    pub fn hits(&self) -> u64 {
        self.hits
    }
}

/// The box of the points in both `a` and `b`.
fn intersection(a: &Aabb<Real, 3>, b: &Aabb<Real, 3>) -> Aabb<Real, 3> {
    Aabb::with_bounds(a.min.sup(&b.min), a.max.inf(&b.max))
}

/// Shrink `safe`, which holds `point`, along one axis so it shares no point
/// with `other` and still holds `point`, keeping as much of it as one cut
/// can. Returns `false`, leaving `safe` as it was, if `other` holds `point`.
fn cut(safe: &mut Aabb<Real, 3>, other: &Aabb<Real, 3>, point: &Point3<Real>) -> bool {
    // The share of `safe` a cut keeps, and the box it leaves. The first of
    // equal shares wins.
    let mut best: Option<(Real, Aabb<Real, 3>)> = None;
    for a in 0..3 {
        let extent = safe.max[a] - safe.min[a];
        let mut consider = |kept: Real, cut: Aabb<Real, 3>| {
            let share = if extent > 0.0 { kept / extent } else { 1.0 };
            if best.is_none_or(|(s, _)| share > s) {
                best = Some((share, cut));
            }
        };
        if point[a] < other.min[a] {
            let bound = other.min[a].next_down();
            let mut below = *safe;
            below.max[a] = below.max[a].min(bound);
            consider(bound - safe.min[a], below);
        }
        if point[a] > other.max[a] {
            let bound = other.max[a].next_up();
            let mut above = *safe;
            above.min[a] = above.min[a].max(bound);
            consider(safe.max[a] - bound, above);
        }
    }
    let Some((_, cut)) = best else {
        return false;
    };
    *safe = cut;
    true
}

/// The first simplex of `leaf` that contains `point`, and the point's
/// barycentric coordinates in it.
#[inline(always)]
fn scan(
    simplices: &[Simplex],
    leaf: LeafRange,
    point: &Point3<Real>,
) -> Option<(usize, Point4<Real>)> {
    (leaf.start..leaf.end()).find_map(|i| {
        simplices[i as usize]
            .locate(point)
            .map(|bary| (i as usize, bary))
    })
}

/// What [`CompactBvh::descend`] tells of its course.
trait Recorder<'a> {
    /// A child's box held the point.
    fn held(&mut self, aabb: &'a Aabb<Real, 3>);
    /// A child's box did not hold the point.
    fn missed(&mut self, aabb: &'a Aabb<Real, 3>);
    /// The leaf is about to be scanned.
    fn leaf(&mut self, range: LeafRange);
}

/// Records nothing: the plain lookup.
struct NoRecord;

impl Recorder<'_> for NoRecord {
    #[inline(always)]
    fn held(&mut self, _: &Aabb<Real, 3>) {}
    #[inline(always)]
    fn missed(&mut self, _: &Aabb<Real, 3>) {}
    #[inline(always)]
    fn leaf(&mut self, _: LeafRange) {}
}

/// What [`CompactBvh::locate_recording`] makes a [`Hint`] of.
struct Recording<'a> {
    /// Inside every box found to hold the point.
    region: Aabb<Real, 3>,
    /// The boxes found not to.
    outside: SmallVec<[&'a Aabb<Real, 3>; 64]>,
    /// The first leaves scanned, in order.
    leaves: [LeafRange; MAX_LEAVES],
    /// How many leaves were scanned.
    scanned: usize,
}

impl Recording<'_> {
    /// Past `MAX_LEAVES` leaves the hint is dropped, so there is nothing
    /// more to collect.
    fn collecting(&self) -> bool {
        self.scanned <= MAX_LEAVES
    }
}

impl<'a> Recorder<'a> for Recording<'a> {
    fn held(&mut self, aabb: &'a Aabb<Real, 3>) {
        if self.collecting() {
            self.region = intersection(&self.region, aabb);
        }
    }

    fn missed(&mut self, aabb: &'a Aabb<Real, 3>) {
        if self.collecting() {
            self.outside.push(aabb);
        }
    }

    fn leaf(&mut self, range: LeafRange) {
        if let Some(leaf) = self.leaves.get_mut(self.scanned) {
            *leaf = range;
        }
        self.scanned = self.scanned.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::MeshModel;
    use crate::quality::Quality;
    use proptest::prelude::*;

    fn aabb() -> impl Strategy<Value = Aabb<Real, 3>> {
        let corner = [-10.0 as Real..10.0, -10.0..10.0, -10.0..10.0];
        (corner.clone(), corner).prop_map(|(a, b)| {
            let (a, b) = (Point3::from(a), Point3::from(b));
            Aabb::with_bounds(a.inf(&b), a.sup(&b))
        })
    }

    proptest! {
        /// A cut keeps the point and leaves nothing of the other box,
        /// boundary included; it fails only when the other box holds the
        /// point.
        #[test]
        fn prop_cut_separates(region in aabb(), other in aabb(), u in [0.0 as Real..=1.0, 0.0..=1.0, 0.0..=1.0]) {
            let point = Point3::from(std::array::from_fn(|d| {
                // Corners and faces of `region` as often as not.
                let t = if u[d] < 0.25 { 0.0 } else if u[d] > 0.75 { 1.0 } else { u[d] };
                (region.min[d] + t * (region.max[d] - region.min[d])).clamp(region.min[d], region.max[d])
            }));
            prop_assume!(region.contains(&point));
            let mut cut_region = region;
            if region.intersects_aabb(&other) {
                if cut(&mut cut_region, &other, &point) {
                    prop_assert!(!cut_region.intersects_aabb(&other));
                } else {
                    prop_assert!(other.contains(&point));
                    return Ok(());
                }
            }
            prop_assert!(cut_region.contains(&point));
            // Inside the region it was cut from.
            prop_assert!(region.min <= cut_region.min && cut_region.max <= region.max);
        }
    }

    /// Points in no order rarely pay for a hint: the hint is recorded at
    /// fewer and fewer misses in a row, down to one in `2^MAX_LEVEL`, and
    /// each answer is the plain one.
    #[test]
    fn test_scattered_points_back_off() {
        let n = 12;
        let vertices = (0..n * n * n)
            .map(|idx| {
                Point3::new(
                    (idx / (n * n)) as Real,
                    ((idx / n) % n) as Real,
                    (idx % n) as Real,
                )
            })
            .collect();
        let quality = Quality {
            rho: 1.0,
            vp: 1.0,
            vs: 1.0,
            qp: 1.0,
            qs: 1.0,
            alpha: 1.0,
        };
        let model = MeshModel::curvilinear_mesh(
            vertices,
            vec![quality; n * n * n],
            (n, n, n),
            |i, j, k| k + j * n + i * n * n,
        )
        .unwrap();
        let mesh = model.mesh();
        let mut hint = Hint::default();
        let mut state = 1u64;
        let mut coordinate = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as Real / (1u64 << 24) as Real * (n - 1) as Real
        };
        for _ in 0..40_000 {
            let p = Point3::new(coordinate(), coordinate(), coordinate());
            let plain = mesh
                .locate(p, None)
                .map(|(s, b)| (s, b.coords.map(Real::to_bits)));
            let hinted = mesh
                .locate(p, Some(&mut hint))
                .map(|(s, b)| (s, b.coords.map(Real::to_bits)));
            assert_eq!(hinted, plain);
        }
        // A rare chance hit lowers the level by one.
        assert!(hint.level >= MAX_LEVEL - 1, "level {}", hint.level);
        assert!(hint.hits() < 100, "{} hits", hint.hits());
    }
}
