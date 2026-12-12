//! Byte-range validation for every zero-copy entry point.
//!
//! Every `*_into` method and every [`crate::compiled::SweepSession`] binding
//! funnels its `PyBuffer`s through this module before a single raw pointer is
//! turned into a Rust slice.
//!
//! The rules are deliberately checked on *byte ranges* rather than on
//! pointers: two buffers alias whenever their half-open ranges
//! `[start, end)` intersect, which catches the partial-overlap case
//! `buf[:-1]` vs `buf[1:]` that a `ptr != ptr` test silently misses. Read-only
//! inputs are allowed to alias each other (passing `[x, x]` is sound); every
//! writable output must be disjoint from every input *and* from every other
//! output.
//!
//! The validation core works on [`BufferMeta`], a plain-data view of one
//! buffer, so the exact boundary behaviour is unit-tested without a Python
//! interpreter.

use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::PyValueError;

/// Element type accepted by the numerical kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    /// `float64`, PEP 3118 format `"d"`, 8 bytes.
    F64,
    /// `complex128`, PEP 3118 format `"Zd"`, 16 bytes.
    Complex128,
}

impl Elem {
    /// Required PEP 3118 format string.
    pub const fn format(self) -> &'static str {
        match self {
            Elem::F64 => "d",
            Elem::Complex128 => "Zd",
        }
    }

    /// Required element size in bytes.
    pub const fn size(self) -> usize {
        match self {
            Elem::F64 => 8,
            Elem::Complex128 => 16,
        }
    }

    /// Python-visible name used in error messages.
    pub const fn name(self) -> &'static str {
        match self {
            Elem::F64 => "float64",
            Elem::Complex128 => "complex128",
        }
    }
}

/// Alignment required of every non-empty buffer (`f64` and `[f64; 2]` both need
/// 8-byte alignment).
pub const REQUIRED_ALIGN: usize = std::mem::align_of::<f64>();

/// Half-open byte range `[start, end)` of one buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteRange {
    pub start: usize,
    pub end: usize,
}

impl ByteRange {
    #[inline]
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }
}

/// Two *non-empty* ranges overlap iff `a_start < b_end && b_start < a_end`.
///
/// Empty ranges are treated as non-overlapping: they cover no memory, and a
/// zero-length call never dereferences a pointer.
#[inline]
pub fn ranges_overlap(a: ByteRange, b: ByteRange) -> bool {
    !a.is_empty() && !b.is_empty() && a.start < b.end && b.start < a.end
}

/// Which side of the call a buffer is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Read-only or writable input, always 1-D `(N,)`.
    Input,
    /// Writable output, 1-D `(N,)` (single output) or 2-D `(K, N)`.
    Output { n_outputs: usize },
}

/// The validated description of one buffer.
#[derive(Clone, Copy, Debug)]
pub struct Checked {
    /// Byte range covering the whole buffer.
    pub range: ByteRange,
    /// Points per row (`N`).
    pub n: usize,
    /// Rows written by this buffer: `1` for 1-D, `K` for a 2-D output.
    pub rows: usize,
}

impl Checked {
    /// Byte range of row `row` (identical to [`Checked::range`] for 1-D).
    ///
    /// `check_buffer` proved `rows * n * itemsize == range.len()` without
    /// overflow, so this arithmetic cannot overflow for a validated value.
    #[inline]
    pub fn row_range(&self, row: usize, elem: Elem) -> ByteRange {
        let stride = self
            .n
            .checked_mul(elem.size())
            .expect("validated buffer stride overflowed");
        debug_assert!(row < self.rows);
        let start = self
            .range
            .start
            .checked_add(
                row.checked_mul(stride)
                    .expect("validated buffer row offset overflowed"),
            )
            .expect("validated buffer row range overflowed");
        ByteRange {
            start,
            end: start + stride,
        }
    }
}

/// Plain-data view of a `Py_buffer`, so the rules stay interpreter-free.
#[derive(Clone, Copy, Debug)]
pub struct BufferMeta<'a> {
    pub readonly: bool,
    pub c_contiguous: bool,
    pub format: &'a str,
    pub itemsize: usize,
    pub shape: &'a [usize],
    /// `Py_buffer.buf` as an address.
    pub start: usize,
    /// `Py_buffer.len` in bytes.
    pub len_bytes: usize,
}

impl BufferMeta<'_> {
    /// `[start, start + len)` with overflow detection.
    pub fn range(&self) -> Result<ByteRange, String> {
        let end = self
            .start
            .checked_add(self.len_bytes)
            .ok_or_else(|| "buffer byte range overflows usize".to_string())?;
        Ok(ByteRange {
            start: self.start,
            end,
        })
    }
}

fn describe_role(role: Role) -> &'static str {
    match role {
        Role::Input => "input",
        Role::Output { .. } => "output",
    }
}

/// Validates one buffer and returns its byte range, row length and row count.
///
/// Checks, in order: format, element size, C-contiguity, byte-range overflow,
/// alignment (non-empty buffers only), writability and shape.
pub fn check_buffer(meta: &BufferMeta<'_>, elem: Elem, role: Role) -> Result<Checked, String> {
    let what = describe_role(role);
    if meta.format != elem.format() {
        return Err(format!(
            "{what} buffer has format {:?}, expected {:?} ({})",
            meta.format,
            elem.format(),
            elem.name()
        ));
    }
    if meta.itemsize != elem.size() {
        return Err(format!(
            "{what} buffer has itemsize {} bytes, expected {} ({})",
            meta.itemsize,
            elem.size(),
            elem.name()
        ));
    }
    if !meta.c_contiguous {
        return Err(format!("{what} buffer must be C-contiguous"));
    }
    if matches!(role, Role::Output { .. }) && meta.readonly {
        return Err("output buffer is read-only".to_string());
    }
    let range = meta.range()?;
    // Empty buffers never reach `slice::from_raw_parts`, so an unaligned or
    // even null address is harmless there.
    if !range.is_empty() && range.start % REQUIRED_ALIGN != 0 {
        return Err(format!(
            "{what} buffer at byte offset {} is not {REQUIRED_ALIGN}-byte aligned",
            range.start % REQUIRED_ALIGN
        ));
    }
    if range.len() % elem.size() != 0 {
        return Err(format!(
            "{what} buffer length {} is not a multiple of the {}-byte element size",
            range.len(),
            elem.size()
        ));
    }

    match role {
        Role::Input => {
            if meta.shape.len() != 1 {
                return Err(format!(
                    "input buffer must be 1-D (N,), got {} dimension(s) {:?}",
                    meta.shape.len(),
                    meta.shape
                ));
            }
            let n = meta.shape[0];
            // `n * itemsize` must not wrap: a malformed exporter can report a
            // huge shape with `len == 0`, which would otherwise pass as an
            // empty buffer and later build an enormous slice.
            if n.checked_mul(elem.size()) != Some(range.len()) {
                return Err(format!(
                    "input buffer shape {:?} does not match its {} bytes",
                    meta.shape,
                    range.len()
                ));
            }
            Ok(Checked { range, n, rows: 1 })
        }
        Role::Output { n_outputs } => {
            let (rows, n) = match meta.shape {
                [n] => {
                    if n_outputs != 1 {
                        return Err(format!(
                            "a 1-D output buffer is only valid for a single-output program, \
                             but this program has {n_outputs} outputs"
                        ));
                    }
                    (1usize, *n)
                }
                [k, n] => {
                    if *k != n_outputs {
                        return Err(format!(
                            "output buffer has {k} row(s) but the program has {n_outputs} outputs"
                        ));
                    }
                    (*k, *n)
                }
                other => {
                    return Err(format!(
                        "output buffer must be 1-D (N,) or 2-D (K, N), got {} dimension(s) {:?}",
                        other.len(),
                        other
                    ))
                }
            };
            if rows
                .checked_mul(n)
                .and_then(|total| total.checked_mul(elem.size()))
                != Some(range.len())
            {
                return Err(format!(
                    "output buffer shape {:?} does not match its {} bytes",
                    meta.shape,
                    range.len()
                ));
            }
            Ok(Checked { range, n, rows })
        }
    }
}

/// Rejects any aliasing between writable outputs and inputs, and between the
/// outputs themselves.
///
/// Input/input overlap is *not* examined: read-only inputs may be identical.
pub fn check_disjoint(outs: &[ByteRange], ins: &[ByteRange]) -> Result<(), String> {
    for (o, &out) in outs.iter().enumerate() {
        if out.is_empty() {
            continue;
        }
        for (i, &input) in ins.iter().enumerate() {
            if ranges_overlap(out, input) {
                return Err(format!(
                    "output {o} byte range [{}, {}) overlaps input {i} [{}, {})",
                    out.start, out.end, input.start, input.end
                ));
            }
        }
        for (o2, &other) in outs.iter().enumerate().skip(o + 1) {
            if ranges_overlap(out, other) {
                return Err(format!(
                    "output {o} byte range [{}, {}) overlaps output {o2} [{}, {})",
                    out.start, out.end, other.start, other.end
                ));
            }
        }
    }
    Ok(())
}

/// Reads the interpreter-facing metadata of `buf`.
fn meta_of(buf: &PyUntypedBuffer) -> Result<BufferMeta<'_>, String> {
    let format = buf
        .format()
        .to_str()
        .map_err(|_| "buffer format string is not valid UTF-8".to_string())?;
    Ok(BufferMeta {
        readonly: buf.readonly(),
        c_contiguous: buf.is_c_contiguous(),
        format,
        itemsize: buf.item_size(),
        shape: buf.shape(),
        start: buf.buf_ptr() as usize,
        len_bytes: buf.len_bytes(),
    })
}

/// [`check_buffer`] on a live `Py_buffer`, mapping failures to `ValueError`.
pub fn check_py_buffer(buf: &PyUntypedBuffer, elem: Elem, role: Role) -> pyo3::PyResult<Checked> {
    let meta = meta_of(buf).map_err(PyValueError::new_err)?;
    check_buffer(&meta, elem, role).map_err(PyValueError::new_err)
}

/// Validates a C-contiguous buffer of any rank as a flat element span.
///
/// Used by the adjoint entry points, where NumPy callers naturally pass
/// `(n_corners, n_params)` or `(n_corners, n_probes, n_steps)` arrays. The
/// total element count, contiguity, alignment, format and writability are still
/// checked exactly; only the rank restriction is lifted.
pub fn check_py_buffer_flat(
    buf: &PyUntypedBuffer,
    elem: Elem,
    writable: bool,
) -> pyo3::PyResult<Checked> {
    let meta = meta_of(buf).map_err(PyValueError::new_err)?;
    if meta.len_bytes % elem.size() != 0 {
        return Err(PyValueError::new_err(format!(
            "buffer length {} is not a multiple of the {}-byte element size",
            meta.len_bytes,
            elem.size()
        )));
    }
    let n = meta.len_bytes / elem.size();
    let flat = BufferMeta {
        shape: &[n],
        ..meta
    };
    let role = if writable {
        Role::Output { n_outputs: 1 }
    } else {
        Role::Input
    };
    check_buffer(&flat, elem, role).map_err(PyValueError::new_err)
}

/// Validates a C-contiguous N-D buffer against an exact `expected_shape`.
pub fn check_py_nd_buffer(
    buf: &PyUntypedBuffer,
    elem: Elem,
    writable: bool,
    expected_shape: &[usize],
    what: &str,
) -> pyo3::PyResult<Checked> {
    let meta = meta_of(buf).map_err(PyValueError::new_err)?;
    if meta.shape != expected_shape {
        return Err(PyValueError::new_err(format!(
            "{what} buffer must have shape {expected_shape:?}, got {:?}",
            meta.shape
        )));
    }
    check_py_buffer_flat(buf, elem, writable)
}

/// Acquires a `Py_buffer` view of `obj`.
pub fn get_buffer(obj: &pyo3::Bound<'_, pyo3::PyAny>) -> pyo3::PyResult<PyUntypedBuffer> {
    PyUntypedBuffer::get(obj)
        .map_err(|e| PyValueError::new_err(format!("object does not expose a buffer: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(
        start: usize,
        len_bytes: usize,
        shape: &'static [usize],
        readonly: bool,
    ) -> BufferMeta<'static> {
        BufferMeta {
            readonly,
            c_contiguous: true,
            format: "d",
            itemsize: 8,
            shape,
            start,
            len_bytes,
        }
    }

    #[test]
    fn overlap_boundaries_are_exact() {
        let a = ByteRange { start: 0, end: 16 };
        let b = ByteRange { start: 8, end: 24 };
        assert!(ranges_overlap(a, b), "[0,16) and [8,24) partially overlap");
        assert!(ranges_overlap(b, a));
        // Adjacent ranges never overlap.
        let c = ByteRange { start: 16, end: 32 };
        assert!(!ranges_overlap(a, c), "[0,16) and [16,32) are adjacent");
        assert!(!ranges_overlap(c, a));
        // Identical ranges overlap (an output aliasing itself).
        assert!(ranges_overlap(a, a));
        // Empty ranges cover nothing.
        let empty = ByteRange { start: 8, end: 8 };
        assert!(!ranges_overlap(empty, a));
        assert!(!ranges_overlap(a, empty));
        // Contained range.
        let inner = ByteRange { start: 4, end: 8 };
        assert!(ranges_overlap(inner, a));
    }

    #[test]
    fn disjointness_rejects_partial_overlap_and_accepts_adjacent() {
        let out = [ByteRange { start: 0, end: 16 }];
        let ins = [ByteRange { start: 8, end: 24 }];
        assert!(check_disjoint(&out, &ins).is_err());
        // buf[1:] vs buf[:-1] in the opposite direction.
        let out = [ByteRange { start: 8, end: 24 }];
        let ins = [ByteRange { start: 0, end: 16 }];
        assert!(check_disjoint(&out, &ins).is_err());
        // Exact adjacency is sound.
        let out = [ByteRange { start: 0, end: 16 }];
        let ins = [ByteRange { start: 16, end: 32 }];
        assert!(check_disjoint(&out, &ins).is_ok());
        // Outputs may not alias each other (SoA re/im planes).
        let outs = [
            ByteRange { start: 0, end: 16 },
            ByteRange { start: 8, end: 24 },
        ];
        assert!(check_disjoint(&outs, &[]).is_err());
        // Zero-length outputs are ignored.
        let outs = [
            ByteRange { start: 0, end: 0 },
            ByteRange { start: 0, end: 16 },
        ];
        assert!(check_disjoint(&outs, &[]).is_ok());
        // Read-only inputs may be identical.
        let ins = [
            ByteRange { start: 0, end: 16 },
            ByteRange { start: 0, end: 16 },
        ];
        assert!(check_disjoint(&[], &ins).is_ok());
    }

    #[test]
    fn alignment_is_enforced_for_non_empty_buffers() {
        let m = meta(1, 16, &[2], false);
        let err = check_buffer(&m, Elem::F64, Role::Input).unwrap_err();
        assert!(err.contains("aligned"), "{err}");
        // 8-byte aligned is fine.
        let m = meta(8, 16, &[2], false);
        assert!(check_buffer(&m, Elem::F64, Role::Input).is_ok());
        // Zero-length buffers skip the alignment check entirely.
        let m = meta(3, 0, &[0], false);
        assert!(check_buffer(&m, Elem::F64, Role::Input).is_ok());
        let m = meta(3, 0, &[0], false);
        assert!(check_buffer(&m, Elem::F64, Role::Output { n_outputs: 1 }).is_ok());
    }

    #[test]
    fn overflow_and_size_mismatch_are_rejected() {
        let m = meta(usize::MAX - 7, 16, &[2], false);
        assert!(check_buffer(&m, Elem::F64, Role::Input).is_err());
        let m = meta(0, 12, &[2], false);
        assert!(check_buffer(&m, Elem::F64, Role::Input).is_err());
    }

    #[test]
    fn guard_field_arithmetic_cannot_wrap() {
        // A broken PEP-688 exporter with `len == 0` and a huge 1-D shape used
        // to pass `n * itemsize == len` by wrapping to zero.
        let m = meta(0, 0, &[usize::MAX], false);
        assert!(
            check_buffer(&m, Elem::F64, Role::Input).is_err(),
            "huge input shape with zero bytes must be rejected"
        );
        // Same for a 2-D output: `rows * n * itemsize` wraps.
        let m = meta(0, 0, &[usize::MAX, 2], false);
        assert!(
            check_buffer(
                &m,
                Elem::F64,
                Role::Output {
                    n_outputs: usize::MAX
                }
            )
            .is_err(),
            "huge output shape with zero bytes must be rejected"
        );
        let m = meta(0, 16, &[2, usize::MAX], false);
        assert!(
            check_buffer(&m, Elem::F64, Role::Output { n_outputs: 2 }).is_err(),
            "overflowing 2-D output shape must be rejected"
        );
        // A valid empty buffer still validates.
        let m = meta(0, 0, &[0], false);
        assert!(check_buffer(&m, Elem::F64, Role::Input).is_ok());
    }

    #[test]
    fn format_writability_contiguity_and_shape() {
        // float32 is rejected by format and itemsize.
        let mut m = meta(0, 8, &[2], false);
        m.format = "f";
        m.itemsize = 4;
        assert!(check_buffer(&m, Elem::F64, Role::Input).is_err());
        // Wrong itemsize with a matching format.
        let mut m = meta(0, 8, &[2], false);
        m.itemsize = 4;
        assert!(check_buffer(&m, Elem::F64, Role::Input).is_err());
        // Read-only outputs are rejected, read-only inputs are fine.
        let m = meta(0, 16, &[2], true);
        assert!(check_buffer(&m, Elem::F64, Role::Input).is_ok());
        assert!(check_buffer(&m, Elem::F64, Role::Output { n_outputs: 1 }).is_err());
        // Strided views are rejected.
        let mut m = meta(0, 16, &[2], false);
        m.c_contiguous = false;
        assert!(check_buffer(&m, Elem::F64, Role::Input).is_err());
        // 2-D inputs are rejected, 2-D outputs must match K.
        let m = meta(0, 16, &[2, 1], false);
        assert!(check_buffer(&m, Elem::F64, Role::Input).is_err());
        let m = meta(0, 32, &[2, 2], false);
        assert!(check_buffer(&m, Elem::F64, Role::Output { n_outputs: 2 }).is_ok());
        assert!(check_buffer(&m, Elem::F64, Role::Output { n_outputs: 3 }).is_err());
        // A 1-D output is only valid for a single-output program.
        let m = meta(0, 16, &[2], false);
        assert!(check_buffer(&m, Elem::F64, Role::Output { n_outputs: 1 }).is_ok());
        assert!(check_buffer(&m, Elem::F64, Role::Output { n_outputs: 2 }).is_err());
    }

    #[test]
    fn complex128_uses_the_zd_format_and_16_byte_elements() {
        let mut m = meta(0, 32, &[2], false);
        m.format = "Zd";
        m.itemsize = 16;
        let checked = check_buffer(&m, Elem::Complex128, Role::Input).unwrap();
        assert_eq!(checked.n, 2);
        assert_eq!(checked.rows, 1);
        // The row range of a 2-row AoS output walks elements, not bytes.
        let mut m = meta(64, 64, &[2, 2], false);
        m.format = "Zd";
        m.itemsize = 16;
        let checked = check_buffer(&m, Elem::Complex128, Role::Output { n_outputs: 2 }).unwrap();
        assert_eq!(checked.rows, 2);
        assert_eq!(checked.n, 2);
        assert_eq!(
            checked.row_range(1, Elem::Complex128),
            ByteRange {
                start: 64 + 32,
                end: 64 + 64
            }
        );
    }

    #[test]
    fn empty_buffers_validate_without_pointers() {
        let m = meta(0, 0, &[0], false);
        let checked = check_buffer(&m, Elem::F64, Role::Input).unwrap();
        assert_eq!(checked.n, 0);
        assert!(checked.range.is_empty());
        let m = meta(0, 0, &[3, 0], false);
        let checked = check_buffer(&m, Elem::F64, Role::Output { n_outputs: 3 }).unwrap();
        assert_eq!(checked.rows, 3);
        assert_eq!(checked.n, 0);
    }
}
