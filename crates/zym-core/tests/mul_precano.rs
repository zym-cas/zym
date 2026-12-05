//! Regression for the pre-canonical `Mul` interning fast path.
//!
//! `Arena::mul_precano_in` skips flattening, sorting, numeric folding and base
//! merging on the assumption that its argument is a sorted subset of an
//! existing canonical `Mul`. The only safe way to keep that assumption honest
//! is to compare it against the full canonical constructor: for every stripped
//! product the two must return the exact same interned `ExprId`, which also
//! pins `hash64`, `NodeFlags` and `NodeMeta`.

use zym_core::{Arena, ConstId, ExprId, FunKind, NodeFlags, Op, RegionKind, ScratchScope};

fn sym(arena: &Arena, name: &str) -> ExprId {
    let symbol = arena.symbol(name);
    arena.intern_sym(RegionKind::Base, symbol)
}

fn int(arena: &Arena, value: i64) -> ExprId {
    arena.int(RegionKind::Base, value)
}

/// A deterministic pseudo-random generator (no external crates).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

fn factor_pool(arena: &Arena) -> Vec<ExprId> {
    let x = sym(arena, "x");
    let y = sym(arena, "y");
    let z = sym(arena, "z");
    let w = sym(arena, "w");
    vec![
        x,
        y,
        z,
        w,
        arena.pow(RegionKind::Base, x, int(arena, 2)),
        arena.pow(RegionKind::Base, y, int(arena, 3)),
        arena.fun(RegionKind::Base, FunKind::Sin, &[x]),
        arena.fun(RegionKind::Base, FunKind::Exp, &[y]),
        arena.fun(RegionKind::Base, FunKind::Sqrt, &[int(arena, 2)]),
        arena.const_in_region(RegionKind::Base, ConstId::Pi),
        int(arena, -3),
        int(arena, 7),
    ]
}

/// Compares `mul_precano_in` with `mul` on every removable factor of one
/// canonical product.
fn compare_product(arena: &Arena, product: ExprId, compared: &mut usize) {
    if arena.op(product) != Op::Mul {
        return;
    }
    let children = arena.children_of(product).to_vec();
    if children.len() < 2 {
        return;
    }
    for victim in 0..children.len() {
        // Only a `Sym` / `Pow(Sym, int)` factor is ever peeled by the Laurent
        // engine, and only a non-numeric one.
        let peelable = match arena.op(children[victim]) {
            Op::Sym => true,
            Op::Pow => {
                let pow_children = arena.children_of(children[victim]);
                pow_children.len() == 2
                    && arena.op(pow_children[0]) == Op::Sym
                    && arena.op(pow_children[1]) == Op::Int
            }
            _ => false,
        };
        if !peelable {
            continue;
        }
        let mut stripped = Vec::with_capacity(children.len() - 1);
        for (index, &child) in children.iter().enumerate() {
            if index != victim {
                stripped.push(child);
            }
        }
        if stripped.len() < 2 {
            // Less than two remaining factors is peeled by the caller without
            // the pre-canonical constructor.
            continue;
        }
        let canonical = arena.mul(RegionKind::Base, &stripped);
        if arena.op(canonical) != Op::Mul {
            continue;
        }
        let canonical_children = arena.children_of(canonical).to_vec();
        let fast = arena.mul_precano_in(RegionKind::Base, &canonical_children);
        assert_eq!(
            fast, canonical,
            "pre-canonical Mul diverged from the canonical constructor"
        );
        let fast_meta = arena.meta(fast);
        let canon_meta = arena.meta(canonical);
        assert_eq!(fast_meta.hash64, canon_meta.hash64, "hash mismatch");
        assert_eq!(
            fast_meta.feat_mask, canon_meta.feat_mask,
            "feat mask mismatch"
        );
        assert_eq!(fast_meta.n_ops, canon_meta.n_ops, "n_ops mismatch");
        let fast_node = arena.node(fast);
        let canon_node = arena.node(canonical);
        assert_eq!(fast_node.op(), Op::Mul);
        assert_eq!(
            fast_node.flags & NodeFlags::HAS_COEFF,
            canon_node.flags & NodeFlags::HAS_COEFF,
            "coefficient flag mismatch"
        );
        assert_eq!(
            fast_node.flags & NodeFlags::COMMUTATIVE,
            NodeFlags::COMMUTATIVE
        );
        *compared += 1;
    }
}

#[test]
fn mul_precano_matches_canonical_mul() {
    let arena = Arena::new(4);
    let pool = factor_pool(&arena);
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut compared = 0usize;
    for _ in 0..1200 {
        let take = 2 + rng.below(6);
        let mut factors = Vec::with_capacity(take);
        for _ in 0..take {
            factors.push(pool[rng.below(pool.len())]);
        }
        let product = arena.mul(RegionKind::Base, &factors);
        compare_product(&arena, product, &mut compared);
    }
    assert!(
        compared >= 1000,
        "only {compared} stripped products exercised the fast path"
    );
}

#[test]
fn mul_precano_is_stable_in_scratch() {
    let arena = Arena::new(4);
    let scope = ScratchScope::enter(&arena);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let z = sym(&arena, "z");
    let product = arena.mul(
        RegionKind::Scratch,
        &[
            int(&arena, 3),
            x,
            y,
            z,
            arena.pow(RegionKind::Base, y, int(&arena, 2)),
        ],
    );
    let children = arena.children_of(product).to_vec();
    let victim = children.iter().position(|&c| c == x).expect("x factor");
    let mut stripped = Vec::new();
    for (index, &child) in children.iter().enumerate() {
        if index != victim {
            stripped.push(child);
        }
    }
    let fast = arena.mul_precano_in(RegionKind::Scratch, &stripped);
    let canonical = arena.mul(RegionKind::Scratch, &stripped);
    assert_eq!(fast, canonical);
    drop(scope);
    assert_eq!(arena.scratch_node_count(), 0, "scratch node leak");
    assert_eq!(arena.scratch_ext_count(), 0, "scratch ext leak");
}

#[test]
fn mul_precano_handles_coefficients() {
    let arena = Arena::new(4);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let z = sym(&arena, "z");
    let cases: [Vec<ExprId>; 2] = [
        vec![int(&arena, -3), x, y, z],
        vec![int(&arena, 3), arena.rat(RegionKind::Base, 5, 7), x, y, z],
    ];
    for factors in cases {
        let product = arena.mul(RegionKind::Base, &factors);
        assert_eq!(arena.op(product), Op::Mul, "expected a canonical Mul");
        let children = arena.children_of(product).to_vec();
        let victim = children.iter().position(|&c| c == x).expect("x factor");
        let mut stripped = Vec::new();
        for (index, &child) in children.iter().enumerate() {
            if index != victim {
                stripped.push(child);
            }
        }
        assert!(stripped.len() >= 2);
        assert_eq!(
            arena.mul_precano_in(RegionKind::Base, &stripped),
            arena.mul(RegionKind::Base, &stripped)
        );
    }
}
