//! Morton (Z-order) codes of integer cells in three dimensions.
//!
//! The one implementation in the package: the tomography converter orders a
//! grid's vertices by it, through [`crate`]'s `morton_encode`, and
//! [`crate::batch`] orders scattered query points by it.

/// Bits of each coordinate a code holds; the code holds `3 * AXIS_BITS`.
pub const AXIS_BITS: u32 = 21;

/// The low [`AXIS_BITS`] bits of `v`, with two zero bits after each: bit `b`
/// of `v` moves to bit `3b`. Higher bits of `v` are dropped.
///
/// The "magic bits" method:
/// <https://www.forceflow.be/2013/10/07/morton-encodingdecoding-through-bit-interleaving-implementations/>
pub fn spread3(v: u64) -> u64 {
    let mut x = v & 0x1f_ffff;
    x = (x | x << 32) & 0x001f_0000_0000_ffff;
    x = (x | x << 16) & 0x001f_0000_ff00_00ff;
    x = (x | x << 8) & 0x100f_00f0_0f00_f00f;
    x = (x | x << 4) & 0x10c3_0c30_c30c_30c3;
    x = (x | x << 2) & 0x1249_2492_4924_9249;
    x
}

/// The Morton code of the cell `[a, b, c]`: bit `b` of `a` at bit `3b`, of
/// `b` at `3b + 1` and of `c` at `3b + 2`. Only the low [`AXIS_BITS`] bits of
/// each coordinate count, so the code is below `2^63`, and distinct cells
/// within that range have distinct codes.
///
/// # Examples
///
/// ```
/// use nzcvm::morton::encode;
/// assert_eq!(encode([1, 0, 0]), 0b001);
/// assert_eq!(encode([0, 1, 0]), 0b010);
/// assert_eq!(encode([0, 0, 1]), 0b100);
/// assert_eq!(encode([3, 0, 0]), 0b1001);
/// ```
pub fn encode([a, b, c]: [u64; 3]) -> u64 {
    spread3(a) | spread3(b) << 1 | spread3(c) << 2
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// Bit by bit, the definition `encode` implements.
    fn encode_bitwise(cell: [u64; 3]) -> u64 {
        (0..AXIS_BITS as u64)
            .flat_map(|bit| (0..3).map(move |axis| (bit, axis)))
            .map(|(bit, axis)| ((cell[axis as usize] >> bit) & 1) << (3 * bit + axis))
            .sum()
    }

    proptest! {
        #[test]
        fn prop_encode_interleaves_bits(a in any::<u64>(), b in any::<u64>(), c in any::<u64>()) {
            prop_assert_eq!(encode([a, b, c]), encode_bitwise([a, b, c]));
        }

        /// Cells in range keep their order along each axis, and the code is
        /// in 63 bits.
        #[test]
        fn prop_encode_is_monotone_per_axis(
            cell in proptest::array::uniform3(0u64..(1 << AXIS_BITS) - 1),
            axis in 0usize..3,
        ) {
            let mut next = cell;
            next[axis] += 1;
            prop_assert!(encode(cell) < encode(next));
            prop_assert!(encode(next) < 1 << 63);
        }
    }

    #[test]
    fn test_encode_extremes() {
        let max = (1 << AXIS_BITS) - 1;
        assert_eq!(encode([0, 0, 0]), 0);
        assert_eq!(encode([max, max, max]), (1 << 63) - 1);
        // Bits above AXIS_BITS are dropped.
        assert_eq!(encode([max + 1, 0, 0]), 0);
    }
}
