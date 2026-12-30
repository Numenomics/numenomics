//! Fast, zero-heavy-dependency binary fit-bundle export (`draws.arrow` + `.zip` + optional CSV).
//!
//! Writes spec-compliant **Apache Arrow IPC File Format (V5 / Feather v2)** (`ARROW1` header/footer,
//! `FlatBuffers` schema/record-batch framing, 64-byte-aligned buffers) and standard **PKZIP 2.0**
//! archives with IEEE 802.3 CRC-32 checksums, with zero external Arrow or ZIP crate bloat.
//!
//! Emitted `draws.arrow` files open directly in Python (`pyarrow.ipc.open_file`),
//! R (`arrow::read_ipc_file`), and Julia (`Arrow.Table`).

#![forbid(unsafe_code)]

use core::fmt::Write as _;
use std::collections::BTreeSet;
use wasm_bindgen::prelude::*;

/// Apache Arrow IPC magic bytes (`ARROW1`).
const ARROW_MAGIC: &[u8; 6] = b"ARROW1";
/// Arrow IPC encapsulated message continuation marker (`-1i32`).
const ARROW_CONTINUATION: [u8; 4] = [0xFF, 0xFF, 0xFF, 0xFF];
/// Arrow `MetadataVersion::V5`.
const ARROW_METADATA_VERSION_V5: i16 = 4;
/// Arrow `Endianness::Little`.
const ARROW_ENDIANNESS_LITTLE: i16 = 0;
/// Arrow `Type::Int` union discriminant.
const ARROW_TYPE_INT: u8 = 2;
/// Arrow `Type::FloatingPoint` union discriminant.
const ARROW_TYPE_FLOATING_POINT: u8 = 3;
/// Arrow `Precision::DOUBLE`.
const ARROW_PRECISION_DOUBLE: i16 = 2;
/// Arrow `MessageHeader::Schema` union discriminant.
const ARROW_HEADER_SCHEMA: u8 = 1;
/// Arrow `MessageHeader::RecordBatch` union discriminant.
const ARROW_HEADER_RECORD_BATCH: u8 = 3;
/// Recommended Arrow IPC buffer alignment in bytes.
const ARROW_BUFFER_ALIGNMENT: usize = 64;
/// Safe upper bound on exported Arrow/CSV/ZIP buffer allocations in `wasm32` linear memory (1 GiB).
const SAFE_MAX_EXPORT_BYTES: usize = 1024 * 1024 * 1024;

/// Maximum ZIP archive size supported by 32-bit PKZIP headers (4 GiB - 1).
const MAX_ZIP_BYTES: usize = u32::MAX as usize;

// ============================================================================
// Minimal Pure-Rust FlatBuffers Builder (Back-to-Front)
// ============================================================================

struct FbBuilder {
    buf: Vec<u8>,
    head: usize,
    min_align: usize,
}

impl FbBuilder {
    fn with_capacity(cap: usize) -> Self {
        let size = cap.max(256);
        Self {
            buf: vec![0u8; size],
            head: size,
            min_align: 1,
        }
    }

    #[inline]
    fn pos(&self) -> u32 {
        u32::try_from(self.buf.len() - self.head).expect("FlatBuffer exceeds 4 GiB")
    }

    fn ensure_space(&mut self, needed: usize) {
        if self.head >= needed {
            return;
        }
        let used = self.buf.len() - self.head;
        let mut new_len = (self.buf.len() * 2).max(used + needed + 256);
        new_len = (new_len + 7) & !7;
        let mut next = vec![0u8; new_len];
        let new_head = new_len - used;
        next[new_head..].copy_from_slice(&self.buf[self.head..]);
        self.buf = next;
        self.head = new_head;
    }

    fn pad(&mut self, n: usize) {
        if n == 0 {
            return;
        }
        self.ensure_space(n);
        self.head -= n;
        self.buf[self.head..self.head + n].fill(0);
    }

    fn prep(&mut self, align: usize, additional_bytes: usize) {
        debug_assert!(align.is_power_of_two());
        if align > self.min_align {
            self.min_align = align;
        }
        let used = self.buf.len() - self.head;
        let align_pad = (!(used.wrapping_add(additional_bytes)).wrapping_add(1)) & (align - 1);
        self.ensure_space(align_pad + additional_bytes);
        self.pad(align_pad);
    }

    fn push_bytes(&mut self, bytes: &[u8]) {
        self.ensure_space(bytes.len());
        self.head -= bytes.len();
        self.buf[self.head..self.head + bytes.len()].copy_from_slice(bytes);
    }

    fn push_u8(&mut self, v: u8) {
        self.prep(1, 1);
        self.push_bytes(&[v]);
    }

    fn push_i16(&mut self, v: i16) {
        self.prep(2, 2);
        self.push_bytes(&v.to_le_bytes());
    }

    fn push_u16(&mut self, v: u16) {
        self.prep(2, 2);
        self.push_bytes(&v.to_le_bytes());
    }

    fn push_i32(&mut self, v: i32) {
        self.prep(4, 4);
        self.push_bytes(&v.to_le_bytes());
    }

    fn push_u32(&mut self, v: u32) {
        self.prep(4, 4);
        self.push_bytes(&v.to_le_bytes());
    }

    fn push_i64(&mut self, v: i64) {
        self.prep(8, 8);
        self.push_bytes(&v.to_le_bytes());
    }

    fn push_uoffset(&mut self, target: u32) {
        self.prep(4, 4);
        let slot_pos = self.pos() + 4;
        debug_assert!(slot_pos >= target);
        let rel = slot_pos - target;
        self.push_bytes(&rel.to_le_bytes());
    }

    fn create_string(&mut self, s: &str) -> u32 {
        let len = u32::try_from(s.len()).expect("string exceeds 4 GiB");
        self.prep(4, s.len() + 1);
        self.push_bytes(&[0u8]);
        self.push_bytes(s.as_bytes());
        self.push_bytes(&len.to_le_bytes());
        self.pos()
    }

    fn create_uoffset_vector(&mut self, targets: &[u32]) -> u32 {
        let len = u32::try_from(targets.len()).expect("vector exceeds 4 GiB");
        self.prep(4, targets.len() * 4);
        for &target in targets.iter().rev() {
            self.push_uoffset(target);
        }
        self.push_u32(len);
        self.pos()
    }

    fn create_struct_vector<const N: usize>(
        &mut self,
        elem_align: usize,
        items: &[[u8; N]],
    ) -> u32 {
        let len = u32::try_from(items.len()).expect("struct vector exceeds 4 GiB");
        let body_bytes = items.len() * N;
        self.prep(4, body_bytes);
        self.prep(elem_align, body_bytes);
        for item in items.iter().rev() {
            self.push_bytes(item);
        }
        self.push_u32(len);
        self.pos()
    }

    fn start_table(&self, num_fields: usize) -> TableDraft {
        TableDraft {
            end_pos: self.pos(),
            slots: vec![0u32; num_fields],
        }
    }

    fn end_table(&mut self, draft: &TableDraft) -> u32 {
        self.prep(4, 0);
        self.push_u32(0); // placeholder for signed vtable offset
        let table_pos = self.pos();
        let table_size = u16::try_from(table_pos - draft.end_pos).expect("table exceeds u16");

        let mut trimmed = draft.slots.len();
        while trimmed > 0 && draft.slots[trimmed - 1] == 0 {
            trimmed -= 1;
        }
        let vtable_len = u16::try_from(4 + trimmed * 2).expect("vtable exceeds u16");

        self.prep(2, usize::from(vtable_len));
        for &slot_pos in draft.slots[..trimmed].iter().rev() {
            let off = if slot_pos == 0 {
                0u16
            } else {
                u16::try_from(table_pos - slot_pos).expect("field offset exceeds u16")
            };
            self.push_u16(off);
        }
        self.push_u16(table_size);
        self.push_u16(vtable_len);
        let vtable_pos = self.pos();

        let soffset = i32::try_from(vtable_pos).expect("vtable_pos i32")
            - i32::try_from(table_pos).expect("table_pos i32");
        let patch_at = self.buf.len() - usize::try_from(table_pos).expect("table_pos usize");
        self.buf[patch_at..patch_at + 4].copy_from_slice(&soffset.to_le_bytes());

        table_pos
    }

    fn finish(mut self, root_table: u32) -> Vec<u8> {
        let align = self.min_align.max(8);
        self.prep(align, 4);
        self.push_uoffset(root_table);
        self.buf[self.head..].to_vec()
    }
}

struct TableDraft {
    end_pos: u32,
    slots: Vec<u32>,
}

// ============================================================================
// Arrow IPC File Builder (`draws.arrow`)
// ============================================================================

#[derive(Clone, Copy)]
enum ArrowColType {
    Int32,
    Float64,
}

fn fb_build_schema(fb: &mut FbBuilder, cols: &[(&str, ArrowColType)]) -> u32 {
    let mut field_offsets = Vec::with_capacity(cols.len());
    for &(name, col_ty) in cols {
        let name_off = fb.create_string(name);
        let children_off = fb.create_uoffset_vector(&[]);
        let (type_tag, type_off) = match col_ty {
            ArrowColType::Int32 => {
                let mut t = fb.start_table(2);
                fb.push_i32(32);
                t.slots[0] = fb.pos();
                fb.push_u8(1); // is_signed = true
                t.slots[1] = fb.pos();
                (ARROW_TYPE_INT, fb.end_table(&t))
            }
            ArrowColType::Float64 => {
                let mut t = fb.start_table(1);
                fb.push_i16(ARROW_PRECISION_DOUBLE);
                t.slots[0] = fb.pos();
                (ARROW_TYPE_FLOATING_POINT, fb.end_table(&t))
            }
        };

        let mut field = fb.start_table(7);
        fb.push_uoffset(name_off);
        field.slots[0] = fb.pos();
        // field 1 (`nullable: bool`): default false, write explicit 0 for clarity
        fb.push_u8(0);
        field.slots[1] = fb.pos();
        fb.push_u8(type_tag);
        field.slots[2] = fb.pos();
        fb.push_uoffset(type_off);
        field.slots[3] = fb.pos();
        // field 4 (`dictionary`): omitted
        fb.push_uoffset(children_off);
        field.slots[5] = fb.pos();
        field_offsets.push(fb.end_table(&field));
    }

    let fields_vec = fb.create_uoffset_vector(&field_offsets);
    let mut schema = fb.start_table(4);
    fb.push_i16(ARROW_ENDIANNESS_LITTLE);
    schema.slots[0] = fb.pos();
    fb.push_uoffset(fields_vec);
    schema.slots[1] = fb.pos();
    fb.end_table(&schema)
}

fn fb_build_schema_message(cols: &[(&str, ArrowColType)]) -> Vec<u8> {
    let mut fb = FbBuilder::with_capacity(512 + cols.len() * 64);
    let schema_off = fb_build_schema(&mut fb, cols);
    let mut msg = fb.start_table(4);
    fb.push_i16(ARROW_METADATA_VERSION_V5);
    msg.slots[0] = fb.pos();
    fb.push_u8(ARROW_HEADER_SCHEMA);
    msg.slots[1] = fb.pos();
    fb.push_uoffset(schema_off);
    msg.slots[2] = fb.pos();
    fb.push_i64(0);
    msg.slots[3] = fb.pos();
    let root = fb.end_table(&msg);
    fb.finish(root)
}

fn encode_field_node(length: i64, null_count: i64) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[0..8].copy_from_slice(&length.to_le_bytes());
    b[8..16].copy_from_slice(&null_count.to_le_bytes());
    b
}

fn encode_buffer_desc(offset: i64, length: i64) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[0..8].copy_from_slice(&offset.to_le_bytes());
    b[8..16].copy_from_slice(&length.to_le_bytes());
    b
}

fn encode_block(offset: i64, meta_data_length: i32, body_length: i64) -> [u8; 24] {
    let mut b = [0u8; 24];
    b[0..8].copy_from_slice(&offset.to_le_bytes());
    b[8..12].copy_from_slice(&meta_data_length.to_le_bytes());
    // bytes 12..16 are struct alignment padding (zero)
    b[16..24].copy_from_slice(&body_length.to_le_bytes());
    b
}

fn fb_build_record_batch_message(
    n_rows: i64,
    nodes: &[[u8; 16]],
    buffers: &[[u8; 16]],
    body_length: i64,
) -> Vec<u8> {
    let mut fb = FbBuilder::with_capacity(256 + (nodes.len() + buffers.len()) * 24);
    let nodes_vec = fb.create_struct_vector(8, nodes);
    let buffers_vec = fb.create_struct_vector(8, buffers);

    let mut rb = fb.start_table(3);
    fb.push_i64(n_rows);
    rb.slots[0] = fb.pos();
    fb.push_uoffset(nodes_vec);
    rb.slots[1] = fb.pos();
    fb.push_uoffset(buffers_vec);
    rb.slots[2] = fb.pos();
    let rb_off = fb.end_table(&rb);

    let mut msg = fb.start_table(4);
    fb.push_i16(ARROW_METADATA_VERSION_V5);
    msg.slots[0] = fb.pos();
    fb.push_u8(ARROW_HEADER_RECORD_BATCH);
    msg.slots[1] = fb.pos();
    fb.push_uoffset(rb_off);
    msg.slots[2] = fb.pos();
    fb.push_i64(body_length);
    msg.slots[3] = fb.pos();
    let root = fb.end_table(&msg);
    fb.finish(root)
}

fn fb_build_footer(cols: &[(&str, ArrowColType)], batch_block: [u8; 24]) -> Vec<u8> {
    let mut fb = FbBuilder::with_capacity(512 + cols.len() * 64);
    let schema_off = fb_build_schema(&mut fb, cols);
    let dicts_vec = fb.create_struct_vector::<24>(8, &[]);
    let batches_vec = fb.create_struct_vector(8, &[batch_block]);

    let mut footer = fb.start_table(4);
    fb.push_i16(ARROW_METADATA_VERSION_V5);
    footer.slots[0] = fb.pos();
    fb.push_uoffset(schema_off);
    footer.slots[1] = fb.pos();
    fb.push_uoffset(dicts_vec);
    footer.slots[2] = fb.pos();
    fb.push_uoffset(batches_vec);
    footer.slots[3] = fb.pos();
    let root = fb.end_table(&footer);
    fb.finish(root)
}

#[inline]
fn checked_align_up(n: usize, align: usize) -> Option<usize> {
    n.checked_add(align - 1).map(|v| v & !(align - 1))
}

fn write_encapsulated_message(out: &mut Vec<u8>, fb_bytes: &[u8]) -> Result<i32, String> {
    let padded_len = checked_align_up(fb_bytes.len(), 8)
        .ok_or_else(|| "Arrow metadata padding overflow".to_owned())?;
    let pad = padded_len - fb_bytes.len();
    let meta_size_u32 =
        u32::try_from(padded_len).map_err(|_| "Arrow metadata message exceeds u32".to_owned())?;
    let total_meta_len = padded_len
        .checked_add(8)
        .ok_or_else(|| "Arrow metadata block length overflow".to_owned())?;
    let meta_block_i32 = i32::try_from(total_meta_len)
        .map_err(|_| "Arrow metadata block length exceeds i32".to_owned())?;
    out.extend_from_slice(&ARROW_CONTINUATION);
    out.extend_from_slice(&meta_size_u32.to_le_bytes());
    out.extend_from_slice(fb_bytes);
    out.resize(out.len() + pad, 0);
    Ok(meta_block_i32)
}

fn validate_draw_inputs(
    param_names: &[String],
    flat_draws: &[f64],
    n_chains: usize,
    n_draws: usize,
) -> Result<usize, String> {
    if n_chains == 0 {
        return Err("n_chains must be >= 1".to_owned());
    }
    if n_draws == 0 {
        return Err("n_draws must be >= 1".to_owned());
    }
    if i32::try_from(n_chains).is_err() || i32::try_from(n_draws).is_err() {
        return Err("n_chains and n_draws must fit in i32 for Arrow IPC Int32 columns".to_owned());
    }
    let total_rows = n_chains
        .checked_mul(n_draws)
        .ok_or_else(|| "total draw rows overflow".to_owned())?;
    let expected = total_rows
        .checked_mul(param_names.len())
        .ok_or_else(|| "draw buffer length overflow".to_owned())?;
    if flat_draws.len() != expected {
        return Err(format!(
            "flat_draws length mismatch: expected {expected} ({n_chains} chains x {n_draws} draws x {} params), got {}",
            param_names.len(),
            flat_draws.len()
        ));
    }
    Ok(total_rows)
}

/// Encodes flat `[n_chains, n_draws, n_params]` posterior draws into an **Apache Arrow IPC File**
/// (`draws.arrow`) with `chain: Int32`, `draw: Int32`, and one `Float64` column per parameter.
///
/// Readable zero-copy by Python `pyarrow.ipc.open_file`, R `arrow::read_ipc_file`, and Julia `Arrow.Table`.
///
/// # Errors
/// Returns an error string on invalid dimensions, overflow, mismatched buffer length, or if the
/// encoded Arrow file exceeds `SAFE_MAX_EXPORT_BYTES`.
pub fn write_draws_arrow_ipc(
    param_names: &[String],
    flat_draws: &[f64],
    n_chains: usize,
    n_draws: usize,
) -> Result<Vec<u8>, String> {
    export_draws_arrow_with_limit(
        param_names,
        flat_draws,
        n_chains,
        n_draws,
        SAFE_MAX_EXPORT_BYTES,
    )
}

/// Encodes flat `[n_chains, n_draws, n_params]` posterior draws into an **Apache Arrow IPC File**
/// enforcing an exact encoded byte cap (`max_bytes`) against the real schema, record batch, body,
/// and footer byte sizes prior to allocating the output buffer.
///
/// # Errors
/// Returns an error string on invalid dimensions, overflow, mismatched buffer length, or if the
/// exact encoded Arrow IPC file exceeds `max_bytes`.
#[allow(clippy::too_many_lines)]
pub fn export_draws_arrow_with_limit(
    param_names: &[String],
    flat_draws: &[f64],
    n_chains: usize,
    n_draws: usize,
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    let total_rows = validate_draw_inputs(param_names, flat_draws, n_chains, n_draws)?;
    let n_params = param_names.len();
    let n_rows_i64 = i64::try_from(total_rows).map_err(|_| "row count exceeds i64".to_owned())?;

    let mut cols: Vec<(&str, ArrowColType)> = Vec::with_capacity(2 + n_params);
    cols.push(("chain", ArrowColType::Int32));
    cols.push(("draw", ArrowColType::Int32));
    let mut total_name_bytes = "chain".len() + "draw".len();
    for name in param_names {
        total_name_bytes = total_name_bytes
            .checked_add(name.len())
            .ok_or_else(|| "Arrow schema field name length overflow".to_owned())?;
        cols.push((name.as_str(), ArrowColType::Float64));
    }

    // Precompute RecordBatch body buffer descriptors (64-byte aligned, 0-length validity buffers).
    let mut nodes = Vec::with_capacity(cols.len());
    let mut buffers = Vec::with_capacity(cols.len() * 2);
    let mut body_cursor = 0usize;
    for &(_, col_ty) in &cols {
        nodes.push(encode_field_node(n_rows_i64, 0));
        let cur_i64 =
            i64::try_from(body_cursor).map_err(|_| "Arrow body offset overflow".to_owned())?;
        // Validity bitmap buffer: empty (length 0) because null_count == 0.
        buffers.push(encode_buffer_desc(cur_i64, 0));
        let elem_bytes = match col_ty {
            ArrowColType::Int32 => 4usize,
            ArrowColType::Float64 => 8usize,
        };
        let data_bytes = total_rows
            .checked_mul(elem_bytes)
            .ok_or_else(|| "Arrow column byte size overflow".to_owned())?;
        let data_len_i64 = i64::try_from(data_bytes)
            .map_err(|_| "Arrow column byte size exceeds i64".to_owned())?;
        buffers.push(encode_buffer_desc(cur_i64, data_len_i64));
        let next_cursor = body_cursor
            .checked_add(data_bytes)
            .and_then(|v| checked_align_up(v, ARROW_BUFFER_ALIGNMENT))
            .ok_or_else(|| "Arrow body size overflow".to_owned())?;
        if next_cursor > max_bytes {
            return Err(format!(
                "Arrow IPC body ({next_cursor} bytes) exceeds export limit ({max_bytes} bytes)"
            ));
        }
        body_cursor = next_cursor;
    }

    // Fast pre-check before building Schema + Footer FlatBuffers (field names appear in both).
    let min_meta_and_body = total_name_bytes
        .checked_mul(2)
        .and_then(|v| v.checked_add(body_cursor))
        .ok_or_else(|| "Arrow IPC metadata size overflow".to_owned())?;
    if min_meta_and_body > max_bytes {
        return Err(format!(
            "Arrow IPC output (at least {min_meta_and_body} bytes) exceeds export limit ({max_bytes} bytes)"
        ));
    }

    let body_length =
        i64::try_from(body_cursor).map_err(|_| "Arrow body size exceeds i64".to_owned())?;

    // Build all FlatBuffer metadata sections up front to compute the EXACT encoded file size
    // before allocating the final output buffer.
    let schema_fb = fb_build_schema_message(&cols);
    let schema_msg_len = checked_align_up(schema_fb.len(), 8)
        .and_then(|v| v.checked_add(8))
        .ok_or_else(|| "Arrow schema message length overflow".to_owned())?;
    let batch_offset_usize = 8usize
        .checked_add(schema_msg_len)
        .ok_or_else(|| "Arrow batch offset overflow".to_owned())?;
    let batch_offset = i64::try_from(batch_offset_usize)
        .map_err(|_| "Arrow batch offset exceeds i64".to_owned())?;

    let rb_fb = fb_build_record_batch_message(n_rows_i64, &nodes, &buffers, body_length);
    let rb_msg_len = checked_align_up(rb_fb.len(), 8)
        .and_then(|v| v.checked_add(8))
        .ok_or_else(|| "Arrow record-batch message length overflow".to_owned())?;
    let meta_data_length = i32::try_from(rb_msg_len)
        .map_err(|_| "Arrow metadata block length exceeds i32".to_owned())?;

    let block = encode_block(batch_offset, meta_data_length, body_length);
    let footer_fb = fb_build_footer(&cols, block);
    let footer_len =
        i32::try_from(footer_fb.len()).map_err(|_| "Arrow footer exceeds i32".to_owned())?;

    // Exact total: header(8) + schema_msg + rb_msg + body + eos(8) + footer + footer_len(4) + magic(6)
    let exact_total_len = batch_offset_usize
        .checked_add(rb_msg_len)
        .and_then(|v| v.checked_add(body_cursor))
        .and_then(|v| v.checked_add(8))
        .and_then(|v| v.checked_add(footer_fb.len()))
        .and_then(|v| v.checked_add(10))
        .ok_or_else(|| "Arrow IPC total output size overflow".to_owned())?;
    if exact_total_len > max_bytes {
        return Err(format!(
            "Arrow IPC output ({exact_total_len} bytes) exceeds export limit ({max_bytes} bytes)"
        ));
    }
    let mut out = Vec::with_capacity(exact_total_len);

    // 1. Magic header + 2 padding bytes (total 8 bytes).
    out.extend_from_slice(ARROW_MAGIC);
    out.extend_from_slice(&[0u8, 0u8]);

    // 2. Schema message.
    let _ = write_encapsulated_message(&mut out, &schema_fb)?;
    debug_assert_eq!(out.len(), batch_offset_usize);

    // 3. RecordBatch message + columnar body.
    let written_meta_len = write_encapsulated_message(&mut out, &rb_fb)?;
    debug_assert_eq!(written_meta_len, meta_data_length);
    let body_start = out.len();

    // Column 0: `chain` (Int32, 0..n_chains)
    for c in 0..n_chains {
        let c_bytes = i32::try_from(c)
            .map_err(|_| "chain index exceeds i32".to_owned())?
            .to_le_bytes();
        for _ in 0..n_draws {
            out.extend_from_slice(&c_bytes);
        }
    }
    let target = checked_align_up(out.len() - body_start, ARROW_BUFFER_ALIGNMENT)
        .and_then(|aligned| body_start.checked_add(aligned))
        .ok_or_else(|| "Arrow column alignment overflow".to_owned())?;
    out.resize(target, 0);

    // Column 1: `draw` (Int32, 0..n_draws repeated per chain)
    for _ in 0..n_chains {
        for d in 0..n_draws {
            let d_bytes = i32::try_from(d)
                .map_err(|_| "draw index exceeds i32".to_owned())?
                .to_le_bytes();
            out.extend_from_slice(&d_bytes);
        }
    }
    let target = checked_align_up(out.len() - body_start, ARROW_BUFFER_ALIGNMENT)
        .and_then(|aligned| body_start.checked_add(aligned))
        .ok_or_else(|| "Arrow column alignment overflow".to_owned())?;
    out.resize(target, 0);

    // Columns 2..2+P: parameter Float64 columns transposed from row-major [chain][draw][param].
    for p in 0..n_params {
        for row in 0..total_rows {
            let v = flat_draws[row * n_params + p];
            out.extend_from_slice(&v.to_le_bytes());
        }
        let target = checked_align_up(out.len() - body_start, ARROW_BUFFER_ALIGNMENT)
            .and_then(|aligned| body_start.checked_add(aligned))
            .ok_or_else(|| "Arrow column alignment overflow".to_owned())?;
        out.resize(target, 0);
    }
    debug_assert_eq!(out.len() - body_start, body_cursor);

    // 4. End-of-stream marker (continuation + 0 length).
    out.extend_from_slice(&ARROW_CONTINUATION);
    out.extend_from_slice(&0u32.to_le_bytes());

    // 5. Footer FlatBuffer + footer length (i32) + trailing magic.
    out.extend_from_slice(&footer_fb);
    out.extend_from_slice(&footer_len.to_le_bytes());
    out.extend_from_slice(ARROW_MAGIC);
    debug_assert_eq!(out.len(), exact_total_len);

    Ok(out)
}

// ============================================================================
// Pure-Rust CSV Fallback Formatter (`draws.csv`)
// ============================================================================

fn escape_csv_cell(s: &str, out: &mut String) {
    if s.contains([',', '"', '\n', '\r']) {
        out.push('"');
        for ch in s.chars() {
            if ch == '"' {
                out.push_str("\"\"");
            } else {
                out.push(ch);
            }
        }
        out.push('"');
    } else {
        out.push_str(s);
    }
}

fn escaped_csv_cell_len(s: &str) -> Option<usize> {
    if s.contains([',', '"', '\n', '\r']) {
        let quotes = s.bytes().filter(|&b| b == b'"').count();
        s.len().checked_add(quotes)?.checked_add(2)
    } else {
        Some(s.len())
    }
}

/// Exact sum of ASCII decimal digit widths of integers `0..n` in `O(log10 n)` time.
fn exact_decimal_digits_sum(n: usize) -> Option<usize> {
    if n == 0 {
        return Some(0);
    }
    let mut total = 1usize; // "0" has 1 digit
    let mut start = 1usize;
    let mut digits = 1usize;
    while start < n {
        let next_pow10 = start.saturating_mul(10);
        let end = next_pow10.min(n);
        let count = end - start;
        total = count
            .checked_mul(digits)
            .and_then(|v| total.checked_add(v))?;
        if next_pow10 <= start {
            break;
        }
        start = next_pow10;
        digits += 1;
    }
    Some(total)
}

/// Formats flat `[n_chains, n_draws, n_params]` posterior draws as RFC-4180 CSV (`draws.csv`).
///
/// # Errors
/// Returns an error string on invalid dimensions, mismatched buffer length, or if the output
/// exceeds `SAFE_MAX_EXPORT_BYTES`.
pub fn format_draws_csv(
    param_names: &[String],
    flat_draws: &[f64],
    n_chains: usize,
    n_draws: usize,
) -> Result<String, String> {
    export_draws_csv_with_limit(
        param_names,
        flat_draws,
        n_chains,
        n_draws,
        SAFE_MAX_EXPORT_BYTES,
    )
}

/// Formats flat `[n_chains, n_draws, n_params]` posterior draws as RFC-4180 CSV enforcing a
/// strict `max_bytes` cap both pre-flight (with exact `chain`/`draw` decimal widths) and before
/// every row append so the buffer can never grow beyond `max_bytes`.
///
/// # Errors
/// Returns an error string on invalid dimensions, overflow, mismatched buffer length, or if the
/// CSV output exceeds `max_bytes`.
pub fn export_draws_csv_with_limit(
    param_names: &[String],
    flat_draws: &[f64],
    n_chains: usize,
    n_draws: usize,
    max_bytes: usize,
) -> Result<String, String> {
    let total_rows = validate_draw_inputs(param_names, flat_draws, n_chains, n_draws)?;
    let n_params = param_names.len();

    // Exact header byte length: "chain,draw" + ("," + escaped_name) * n_params + "\n".
    let mut header_len = "chain,draw\n".len();
    for name in param_names {
        let cell_len =
            escaped_csv_cell_len(name).ok_or_else(|| "CSV header length overflow".to_owned())?;
        header_len = header_len
            .checked_add(1)
            .and_then(|v| v.checked_add(cell_len))
            .ok_or_else(|| "CSV header length overflow".to_owned())?;
    }

    // Exact ASCII digit bytes for `chain` and `draw` columns across all rows, plus `,` + `\n`
    // and a guaranteed lower bound of 2 bytes (",0") per float parameter.
    let chain_digits_total = exact_decimal_digits_sum(n_chains)
        .and_then(|d| d.checked_mul(n_draws))
        .ok_or_else(|| "CSV chain index byte size overflow".to_owned())?;
    let draw_digits_total = exact_decimal_digits_sum(n_draws)
        .and_then(|d| d.checked_mul(n_chains))
        .ok_or_else(|| "CSV draw index byte size overflow".to_owned())?;
    let fixed_row_bytes = n_params
        .checked_mul(2)
        .and_then(|v| v.checked_add(2)) // ',' between chain & draw + '\n'
        .ok_or_else(|| "CSV row byte size overflow".to_owned())?;
    let min_csv_bytes = total_rows
        .checked_mul(fixed_row_bytes)
        .and_then(|v| v.checked_add(chain_digits_total))
        .and_then(|v| v.checked_add(draw_digits_total))
        .and_then(|v| v.checked_add(header_len))
        .ok_or_else(|| "CSV output size overflow".to_owned())?;
    if min_csv_bytes > max_bytes {
        return Err(format!(
            "CSV output (at least {min_csv_bytes} bytes for {total_rows} rows x {n_params} params) \
             exceeds export limit ({max_bytes} bytes)"
        ));
    }

    let est_cap = n_params
        .checked_mul(16)
        .and_then(|p| p.checked_add(16))
        .and_then(|row_est| total_rows.checked_mul(row_est))
        .and_then(|b| b.checked_add(header_len))
        .map_or(max_bytes, |b| b.min(max_bytes));
    let mut out = String::with_capacity(est_cap);
    out.push_str("chain,draw");
    for name in param_names {
        out.push(',');
        escape_csv_cell(name, &mut out);
    }
    out.push('\n');
    debug_assert_eq!(out.len(), header_len);

    let mut row_buf = String::with_capacity(n_params.saturating_mul(24).saturating_add(32));
    for c in 0..n_chains {
        for d in 0..n_draws {
            row_buf.clear();
            let _ = write!(row_buf, "{c},{d}");
            let row_base = (c * n_draws + d) * n_params;
            for p in 0..n_params {
                let val = flat_draws[row_base + p];
                row_buf.push(',');
                if val.is_finite() {
                    let _ = write!(row_buf, "{val}");
                } else {
                    row_buf.push_str("NaN");
                }
            }
            row_buf.push('\n');

            let next_len = out
                .len()
                .checked_add(row_buf.len())
                .ok_or_else(|| "CSV output byte length overflow".to_owned())?;
            if next_len > max_bytes {
                return Err(format!(
                    "CSV output ({next_len} bytes at chain {c}, draw {d}) exceeds export limit ({max_bytes} bytes)"
                ));
            }
            out.push_str(&row_buf);
        }
    }
    Ok(out)
}

// ============================================================================
// Pure-Rust PKZIP 2.0 Store Writer + IEEE 802.3 CRC-32
// ============================================================================

/// Standard IEEE 802.3 CRC-32 (polynomial `0xEDB8_8320`), matching PKZIP / zlib.
#[must_use]
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320_u32 & mask);
        }
    }
    !crc
}

struct ZipEntryMeta<'a> {
    name: &'a str,
    crc32: u32,
    size: u32,
    local_header_offset: u32,
}

fn validate_zip_entry_name<'a>(name: &'a str, seen: &mut BTreeSet<&'a str>) -> Result<(), String> {
    if name.is_empty() {
        return Err("ZIP entry name must not be empty".to_owned());
    }
    if name.bytes().any(|b| b == 0) {
        return Err(format!(
            "ZIP entry name `{name}` must not contain NUL bytes"
        ));
    }
    if name.starts_with('/') || name.starts_with('\\') {
        return Err(format!(
            "ZIP entry name `{name}` must be a relative path (no leading `/` or `\\`)"
        ));
    }
    let bytes = name.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(format!(
            "ZIP entry name `{name}` must not contain a Windows drive prefix"
        ));
    }
    if name.split(['/', '\\']).any(|seg| seg == "..") {
        return Err(format!(
            "ZIP entry name `{name}` must not contain `..` path traversal segments"
        ));
    }
    if !seen.insert(name) {
        return Err(format!("duplicate ZIP entry name `{name}`"));
    }
    Ok(())
}

/// Builds a standard PKZIP 2.0 (Stored, UTF-8 names, CRC-32) archive from `(filename, bytes)` pairs.
///
/// # Errors
/// Returns an error string if any filename is invalid/unsafe/duplicate, exceeds `u16::MAX`, or
/// the archive exceeds safe WASM / 4 GiB PKZIP bounds.
pub fn build_zip_archive(entries: &[(&str, &[u8])]) -> Result<Vec<u8>, String> {
    if entries.len() > usize::from(u16::MAX) {
        return Err("ZIP archive entry count exceeds u16::MAX".to_owned());
    }
    let mut seen_names = BTreeSet::new();
    for &(name, _) in entries {
        validate_zip_entry_name(name, &mut seen_names)?;
    }

    let total_payload: usize = entries
        .iter()
        .try_fold(0usize, |acc, (name, data)| {
            let name_overhead = name.len().checked_mul(2).and_then(|v| v.checked_add(128))?;
            acc.checked_add(data.len())
                .and_then(|s| s.checked_add(name_overhead))
        })
        .ok_or_else(|| "ZIP archive size overflow".to_owned())?;
    let total_capacity = total_payload
        .checked_add(64)
        .ok_or_else(|| "ZIP archive capacity overflow".to_owned())?;
    let zip_limit = SAFE_MAX_EXPORT_BYTES.min(MAX_ZIP_BYTES);
    if total_capacity > zip_limit {
        return Err(format!(
            "ZIP archive ({total_capacity} bytes) exceeds safe export limit ({zip_limit} bytes)"
        ));
    }

    let mut out = Vec::with_capacity(total_capacity);
    let mut metas = Vec::with_capacity(entries.len());

    // Local File Headers + payloads.
    for &(name, data) in entries {
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| format!("ZIP entry name too long: `{name}`"))?;
        let data_len =
            u32::try_from(data.len()).map_err(|_| format!("ZIP entry `{name}` exceeds 4 GiB"))?;
        let local_offset = u32::try_from(out.len())
            .map_err(|_| "ZIP local header offset exceeds 4 GiB".to_owned())?;
        let crc = crc32_ieee(data);

        out.extend_from_slice(&0x0403_4B50_u32.to_le_bytes()); // local file header signature
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed to extract (2.0)
        out.extend_from_slice(&0x0800_u16.to_le_bytes()); // UTF-8 filename flag
        out.extend_from_slice(&0u16.to_le_bytes()); // compression method: Store (0)
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0x0021_u16.to_le_bytes()); // mod date (1980-01-01)
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&data_len.to_le_bytes()); // compressed size
        out.extend_from_slice(&data_len.to_le_bytes()); // uncompressed size
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra field length
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        metas.push(ZipEntryMeta {
            name,
            crc32: crc,
            size: data_len,
            local_header_offset: local_offset,
        });
    }

    // Central Directory File Headers.
    let cd_offset = u32::try_from(out.len())
        .map_err(|_| "ZIP central directory offset exceeds 4 GiB".to_owned())?;
    for meta in &metas {
        let name_bytes = meta.name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| format!("ZIP entry name too long: `{}`", meta.name))?;

        out.extend_from_slice(&0x0201_4B50_u32.to_le_bytes()); // central file header signature
        out.extend_from_slice(&((0x03_u16 << 8) | 0x0014_u16).to_le_bytes()); // version made by (UNIX, 2.0)
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed (2.0)
        out.extend_from_slice(&0x0800_u16.to_le_bytes()); // UTF-8 filename flag
        out.extend_from_slice(&0u16.to_le_bytes()); // compression method: Store (0)
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0x0021_u16.to_le_bytes()); // mod date (1980-01-01)
        out.extend_from_slice(&meta.crc32.to_le_bytes());
        out.extend_from_slice(&meta.size.to_le_bytes());
        out.extend_from_slice(&meta.size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(&0u16.to_le_bytes()); // comment len
        out.extend_from_slice(&0u16.to_le_bytes()); // disk number start
        out.extend_from_slice(&0u16.to_le_bytes()); // internal file attributes
        out.extend_from_slice(&(0o100_644_u32 << 16).to_le_bytes()); // external file attributes (-rw-r--r--)
        out.extend_from_slice(&meta.local_header_offset.to_le_bytes());
        out.extend_from_slice(name_bytes);
    }
    let cd_offset_usize = usize::try_from(cd_offset)
        .map_err(|_| "ZIP central directory offset exceeds usize".to_owned())?;
    let cd_size = u32::try_from(out.len() - cd_offset_usize)
        .map_err(|_| "ZIP central directory size exceeds 4 GiB".to_owned())?;

    // End of Central Directory Record (EOCD).
    let entry_count = u16::try_from(metas.len())
        .map_err(|_| "ZIP archive entry count exceeds u16::MAX".to_owned())?;
    out.extend_from_slice(&0x0605_4B50_u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk number
    out.extend_from_slice(&0u16.to_le_bytes()); // start disk
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment length

    Ok(out)
}

// ============================================================================
// Pure-Rust Core + Exported `wasm-bindgen` Entry Points
// ============================================================================

/// Pure-Rust core for [`export_draws_arrow`].
///
/// # Errors
/// Returns an error string on invalid `param_names_json`, invalid dimensions, or buffer mismatch.
pub fn export_draws_arrow_bytes(
    param_names_json: &str,
    flat_draws: &[f64],
    n_chains: usize,
    n_draws: usize,
) -> Result<Vec<u8>, String> {
    let param_names: Vec<String> = serde_json::from_str(param_names_json)
        .map_err(|e| format!("invalid param_names_json: {e}"))?;
    write_draws_arrow_ipc(&param_names, flat_draws, n_chains, n_draws)
}

/// Pure-Rust core for [`export_fit_bundle_zip`]: bundles `model.num`, `data.json`,
/// `draws.arrow` (Apache Arrow IPC File), `diagnostics.json`, and optionally `draws.csv`
/// into a standard ZIP archive.
///
/// # Errors
/// Returns an error string on invalid JSON, invalid dimensions, or archive encoding failure.
#[allow(clippy::too_many_arguments)]
pub fn export_fit_bundle_zip_bytes(
    model_src: &str,
    data_json: &str,
    diagnostics_json: &str,
    param_names_json: &str,
    flat_draws: &[f64],
    n_chains: usize,
    n_draws: usize,
    include_csv: bool,
) -> Result<Vec<u8>, String> {
    let param_names: Vec<String> = serde_json::from_str(param_names_json)
        .map_err(|e| format!("invalid param_names_json: {e}"))?;
    let arrow_bytes = write_draws_arrow_ipc(&param_names, flat_draws, n_chains, n_draws)?;
    let csv_string = if include_csv {
        Some(format_draws_csv(
            &param_names,
            flat_draws,
            n_chains,
            n_draws,
        )?)
    } else {
        None
    };

    let mut entries: Vec<(&str, &[u8])> = Vec::with_capacity(5);
    entries.push(("model.num", model_src.as_bytes()));
    entries.push(("data.json", data_json.as_bytes()));
    entries.push(("draws.arrow", &arrow_bytes));
    entries.push(("diagnostics.json", diagnostics_json.as_bytes()));
    if let Some(ref csv) = csv_string {
        entries.push(("draws.csv", csv.as_bytes()));
    }
    build_zip_archive(&entries)
}

/// Encodes flat `[n_chains, n_draws, n_params]` constrained posterior draws into a standalone
/// Apache Arrow IPC File (`draws.arrow`, returned as a JS `Uint8Array`).
///
/// # Errors
/// Returns a `JsValue` error string on invalid parameter names JSON or shape mismatch.
#[wasm_bindgen]
pub fn export_draws_arrow(
    param_names_json: &str,
    flat_draws: &[f64],
    n_chains: usize,
    n_draws: usize,
) -> Result<Vec<u8>, JsValue> {
    export_draws_arrow_bytes(param_names_json, flat_draws, n_chains, n_draws)
        .map_err(|e| JsValue::from_str(&e))
}

/// Exports a complete browser workspace fit bundle as a standard `.zip` archive (`Uint8Array`)
/// containing `model.num`, `data.json`, `draws.arrow` (Apache Arrow IPC File),
/// `diagnostics.json`, and optionally `draws.csv` when `include_csv` is `true`.
///
/// # Errors
/// Returns a `JsValue` error string on invalid inputs or archive construction failure.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn export_fit_bundle_zip(
    model_src: &str,
    data_json: &str,
    diagnostics_json: &str,
    param_names_json: &str,
    flat_draws: &[f64],
    n_chains: usize,
    n_draws: usize,
    include_csv: bool,
) -> Result<Vec<u8>, JsValue> {
    export_fit_bundle_zip_bytes(
        model_src,
        data_json,
        diagnostics_json,
        param_names_json,
        flat_draws,
        n_chains,
        n_draws,
        include_csv,
    )
    .map_err(|e| JsValue::from_str(&e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// Minimal independent PKZIP parser for verifying CRC-32, local headers, central directory, and EOCD.
    fn parse_and_verify_zip(bytes: &[u8]) -> BTreeMap<String, Vec<u8>> {
        assert!(bytes.len() >= 22, "zip shorter than EOCD");
        let eocd_off = bytes.len() - 22;
        assert_eq!(
            &bytes[eocd_off..eocd_off + 4],
            &0x0605_4B50_u32.to_le_bytes()
        );
        let entry_count = usize::from(u16::from_le_bytes([
            bytes[eocd_off + 10],
            bytes[eocd_off + 11],
        ]));
        let cd_size =
            u32::from_le_bytes(bytes[eocd_off + 12..eocd_off + 16].try_into().unwrap()) as usize;
        let cd_off =
            u32::from_le_bytes(bytes[eocd_off + 16..eocd_off + 20].try_into().unwrap()) as usize;
        assert_eq!(cd_off + cd_size, eocd_off);

        let mut cursor = cd_off;
        let mut files = BTreeMap::new();
        for _ in 0..entry_count {
            assert_eq!(&bytes[cursor..cursor + 4], &0x0201_4B50_u32.to_le_bytes());
            let method = u16::from_le_bytes([bytes[cursor + 10], bytes[cursor + 11]]);
            assert_eq!(method, 0, "expected Store method");
            let crc = u32::from_le_bytes(bytes[cursor + 16..cursor + 20].try_into().unwrap());
            let comp_size =
                u32::from_le_bytes(bytes[cursor + 20..cursor + 24].try_into().unwrap()) as usize;
            let uncomp_size =
                u32::from_le_bytes(bytes[cursor + 24..cursor + 28].try_into().unwrap()) as usize;
            assert_eq!(comp_size, uncomp_size);
            let name_len =
                usize::from(u16::from_le_bytes([bytes[cursor + 28], bytes[cursor + 29]]));
            let extra_len =
                usize::from(u16::from_le_bytes([bytes[cursor + 30], bytes[cursor + 31]]));
            let comment_len =
                usize::from(u16::from_le_bytes([bytes[cursor + 32], bytes[cursor + 33]]));
            let local_off =
                u32::from_le_bytes(bytes[cursor + 42..cursor + 46].try_into().unwrap()) as usize;
            let name = String::from_utf8(bytes[cursor + 46..cursor + 46 + name_len].to_vec())
                .expect("utf8 name");
            cursor += 46 + name_len + extra_len + comment_len;

            // Verify matching local file header.
            assert_eq!(
                &bytes[local_off..local_off + 4],
                &0x0403_4B50_u32.to_le_bytes()
            );
            let local_crc =
                u32::from_le_bytes(bytes[local_off + 14..local_off + 18].try_into().unwrap());
            assert_eq!(local_crc, crc);
            let local_name_len = usize::from(u16::from_le_bytes([
                bytes[local_off + 26],
                bytes[local_off + 27],
            ]));
            let local_extra_len = usize::from(u16::from_le_bytes([
                bytes[local_off + 28],
                bytes[local_off + 29],
            ]));
            assert_eq!(local_name_len, name_len);
            let payload_start = local_off + 30 + local_name_len + local_extra_len;
            let payload = bytes[payload_start..payload_start + comp_size].to_vec();
            assert_eq!(crc32_ieee(&payload), crc, "CRC-32 mismatch for `{name}`");
            files.insert(name, payload);
        }
        assert_eq!(cursor, eocd_off);
        files
    }

    fn read_u16_le(buf: &[u8], off: usize) -> u16 {
        u16::from_le_bytes([buf[off], buf[off + 1]])
    }

    fn read_i16_le(buf: &[u8], off: usize) -> i16 {
        i16::from_le_bytes([buf[off], buf[off + 1]])
    }

    fn read_u32_le(buf: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
    }

    fn read_i32_le(buf: &[u8], off: usize) -> i32 {
        i32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
    }

    fn read_i64_le(buf: &[u8], off: usize) -> i64 {
        i64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
    }

    fn fb_field_offset(buf: &[u8], table: usize, field_idx: usize) -> Option<usize> {
        let soff = read_i32_le(buf, table);
        let vtable = usize::try_from(isize::try_from(table).unwrap() - soff as isize).unwrap();
        let vtable_len = usize::from(read_u16_le(buf, vtable));
        let slot_off = 4 + field_idx * 2;
        if slot_off >= vtable_len {
            return None;
        }
        let field_off = usize::from(read_u16_le(buf, vtable + slot_off));
        if field_off == 0 {
            None
        } else {
            Some(table + field_off)
        }
    }

    #[test]
    fn crc32_matches_standard_check_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_ieee(b""), 0x0000_0000);
    }

    #[test]
    fn arrow_ipc_file_framing_flatbuffers_and_column_values_roundtrip() {
        let params = vec!["mu".to_owned(), "tau".to_owned(), "alpha[0]".to_owned()];
        // 2 chains x 3 draws x 3 params = 18 f64s
        let flat_draws: Vec<f64> = vec![
            // chain 0
            1.25, 0.5, -3.5, 1.50, 0.6, -2.5, 1.75, 0.7, -1.5, // chain 1
            2.25, 1.5, 4.5, 2.50, 1.6, 5.5, 2.75, 1.7, 6.5,
        ];
        let bytes = write_draws_arrow_ipc(&params, &flat_draws, 2, 3).expect("arrow ipc");

        // Verify leading and trailing ARROW1 magic.
        assert_eq!(&bytes[0..6], b"ARROW1");
        assert_eq!(&bytes[6..8], &[0, 0]);
        assert_eq!(&bytes[bytes.len() - 6..], b"ARROW1");

        // Verify Footer FlatBuffer.
        let footer_len = usize::try_from(read_i32_le(&bytes, bytes.len() - 10)).unwrap();
        let footer_start = bytes.len() - 10 - footer_len;
        let footer_buf = &bytes[footer_start..footer_start + footer_len];
        let footer_root = read_u32_le(footer_buf, 0) as usize;
        let version_off = fb_field_offset(footer_buf, footer_root, 0).expect("footer version");
        assert_eq!(
            read_i16_le(footer_buf, version_off),
            ARROW_METADATA_VERSION_V5
        );

        // Read Schema from Footer and verify all 5 column names: chain, draw, mu, tau, alpha[0].
        let schema_slot = fb_field_offset(footer_buf, footer_root, 1).expect("footer schema");
        let schema_table = schema_slot + read_u32_le(footer_buf, schema_slot) as usize;
        let fields_slot = fb_field_offset(footer_buf, schema_table, 1).expect("schema fields");
        let fields_vec = fields_slot + read_u32_le(footer_buf, fields_slot) as usize;
        let n_fields = read_u32_le(footer_buf, fields_vec) as usize;
        assert_eq!(n_fields, 5);
        let mut parsed_names = Vec::new();
        for i in 0..n_fields {
            let elem_ptr = fields_vec + 4 + i * 4;
            let field_table = elem_ptr + read_u32_le(footer_buf, elem_ptr) as usize;
            let name_slot = fb_field_offset(footer_buf, field_table, 0).expect("field name");
            let str_pos = name_slot + read_u32_le(footer_buf, name_slot) as usize;
            let str_len = read_u32_le(footer_buf, str_pos) as usize;
            let name = std::str::from_utf8(&footer_buf[str_pos + 4..str_pos + 4 + str_len])
                .expect("utf8 field name");
            parsed_names.push(name.to_owned());
        }
        assert_eq!(parsed_names, ["chain", "draw", "mu", "tau", "alpha[0]"]);

        // Read RecordBatch Block from Footer and decode column buffers directly!
        let batches_slot = fb_field_offset(footer_buf, footer_root, 3).expect("recordBatches");
        let batches_vec = batches_slot + read_u32_le(footer_buf, batches_slot) as usize;
        assert_eq!(read_u32_le(footer_buf, batches_vec), 1);
        let block_pos = batches_vec + 4;
        let batch_offset = usize::try_from(read_i64_le(footer_buf, block_pos)).unwrap();
        let meta_len = usize::try_from(read_i32_le(footer_buf, block_pos + 8)).unwrap();
        let body_len = usize::try_from(read_i64_le(footer_buf, block_pos + 16)).unwrap();

        assert_eq!(&bytes[batch_offset..batch_offset + 4], &ARROW_CONTINUATION);
        let rb_msg_len = read_u32_le(&bytes, batch_offset + 4) as usize;
        assert_eq!(rb_msg_len + 8, meta_len);

        let rb_msg_buf = &bytes[batch_offset + 8..batch_offset + 8 + rb_msg_len];
        let rb_msg_root = read_u32_le(rb_msg_buf, 0) as usize;
        let hdr_type_off = fb_field_offset(rb_msg_buf, rb_msg_root, 1).expect("header_type");
        assert_eq!(rb_msg_buf[hdr_type_off], ARROW_HEADER_RECORD_BATCH);
        let rb_slot = fb_field_offset(rb_msg_buf, rb_msg_root, 2).expect("header");
        let rb_table = rb_slot + read_u32_le(rb_msg_buf, rb_slot) as usize;
        let rows_off = fb_field_offset(rb_msg_buf, rb_table, 0).expect("rb length");
        assert_eq!(read_i64_le(rb_msg_buf, rows_off), 6);

        let bufs_slot = fb_field_offset(rb_msg_buf, rb_table, 2).expect("rb buffers");
        let bufs_vec = bufs_slot + read_u32_le(rb_msg_buf, bufs_slot) as usize;
        assert_eq!(read_u32_le(rb_msg_buf, bufs_vec), 10); // 2 buffers per 5 columns

        let body = &bytes[batch_offset + meta_len..batch_offset + meta_len + body_len];
        // Buffer index 1 = `chain` Int32 values
        let chain_buf_off = usize::try_from(read_i64_le(rb_msg_buf, bufs_vec + 4 + 16)).unwrap();
        let chain_vals: Vec<i32> = (0..6)
            .map(|i| read_i32_le(body, chain_buf_off + i * 4))
            .collect();
        assert_eq!(chain_vals, [0, 0, 0, 1, 1, 1]);

        // Buffer index 3 = `draw` Int32 values
        let draw_buf_off = usize::try_from(read_i64_le(rb_msg_buf, bufs_vec + 4 + 3 * 16)).unwrap();
        let draw_vals: Vec<i32> = (0..6)
            .map(|i| read_i32_le(body, draw_buf_off + i * 4))
            .collect();
        assert_eq!(draw_vals, [0, 1, 2, 0, 1, 2]);

        // Buffer index 5, 7, 9 = `mu`, `tau`, `alpha[0]` Float64 values
        let expected_cols: [&[f64]; 3] = [
            &[1.25, 1.50, 1.75, 2.25, 2.50, 2.75],
            &[0.5, 0.6, 0.7, 1.5, 1.6, 1.7],
            &[-3.5, -2.5, -1.5, 4.5, 5.5, 6.5],
        ];
        for (col_idx, expected) in expected_cols.iter().enumerate() {
            let buf_idx = (2 + col_idx) * 2 + 1;
            let col_off =
                usize::try_from(read_i64_le(rb_msg_buf, bufs_vec + 4 + buf_idx * 16)).unwrap();
            let vals: Vec<f64> = (0..6)
                .map(|r| {
                    f64::from_le_bytes(
                        body[col_off + r * 8..col_off + (r + 1) * 8]
                            .try_into()
                            .unwrap(),
                    )
                })
                .collect();
            assert_eq!(vals, *expected);
        }
    }

    #[test]
    fn fit_bundle_zip_contains_expected_files_with_valid_crc_and_optional_csv() {
        let model_src = "model test() { mu ~ normal(0, 1) }\n";
        let data_json = "{}";
        let diag_json = r#"{"divergences":0,"max_rhat":1.001}"#;
        let param_names = r#"["mu","sigma"]"#;
        let draws = vec![0.1, 1.1, 0.2, 1.2, -0.1, 0.9, -0.2, 0.8];

        // Default: include_csv = false -> 4 files
        let zip_no_csv = export_fit_bundle_zip_bytes(
            model_src,
            data_json,
            diag_json,
            param_names,
            &draws,
            2,
            2,
            false,
        )
        .expect("zip without csv");
        let files = parse_and_verify_zip(&zip_no_csv);
        let keys: Vec<&str> = files.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            ["data.json", "diagnostics.json", "draws.arrow", "model.num"]
        );
        assert_eq!(files["model.num"], model_src.as_bytes());
        assert_eq!(files["data.json"], data_json.as_bytes());
        assert_eq!(files["diagnostics.json"], diag_json.as_bytes());
        assert_eq!(&files["draws.arrow"][0..6], b"ARROW1");
        assert_eq!(
            &files["draws.arrow"][files["draws.arrow"].len() - 6..],
            b"ARROW1"
        );

        // With include_csv = true -> 5 files including valid draws.csv
        let zip_with_csv = export_fit_bundle_zip_bytes(
            model_src,
            data_json,
            diag_json,
            param_names,
            &draws,
            2,
            2,
            true,
        )
        .expect("zip with csv");
        let files_csv = parse_and_verify_zip(&zip_with_csv);
        let keys_csv: Vec<&str> = files_csv.keys().map(String::as_str).collect();
        assert_eq!(
            keys_csv,
            [
                "data.json",
                "diagnostics.json",
                "draws.arrow",
                "draws.csv",
                "model.num"
            ]
        );
        let csv_str = std::str::from_utf8(&files_csv["draws.csv"]).expect("utf8 csv");
        assert_eq!(
            csv_str,
            "chain,draw,mu,sigma\n0,0,0.1,1.1\n0,1,0.2,1.2\n1,0,-0.1,0.9\n1,1,-0.2,0.8\n"
        );

        // Error checks
        assert!(export_draws_arrow_bytes(param_names, &draws[..3], 2, 2).is_err());
        assert!(export_draws_arrow_bytes(param_names, &[], 0, 2).is_err());
    }

    #[test]
    fn end_to_end_worker_fit_to_arrow_and_zip_bundle() {
        use crate::ppl::{ChainFitMetadata, combine_chain_fits_json, sample_num_chain_typed};

        let model_src = r"
model schools[School, Obs](
    school: index[School][Obs],
    y: real[Obs]
) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    sigma: positive ~ exponential(1)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
}
";
        let data_json = r#"{
            "dims": { "School": 4, "Obs": 4 },
            "school": [0, 1, 2, 3],
            "y": [10.0, 2.0, -1.0, 6.0]
        }"#;
        let mut flat = Vec::new();
        let mut metas: Vec<ChainFitMetadata> = Vec::new();
        for c in 0..2u32 {
            let mut ch =
                sample_num_chain_typed(model_src, data_json, Some("schools"), c, 30, 25, 123, None)
                    .expect("chain");
            metas.push(serde_json::from_str(ch.metadata_json_str()).expect("meta"));
            flat.extend_from_slice(&ch.take_draws());
        }
        let diag_json =
            combine_chain_fits_json(&flat, &serde_json::to_string(&metas).expect("metas json"))
                .expect("combine");
        let param_names_json =
            serde_json::to_string(&metas[0].param_names).expect("param_names json");
        let zip_bytes = export_fit_bundle_zip_bytes(
            model_src,
            data_json,
            &diag_json,
            &param_names_json,
            &flat,
            2,
            25,
            true,
        )
        .expect("export bundle");

        if let Ok(dump_path) = std::env::var("NUMENOMICS_VERIFY_BUNDLE_ZIP") {
            std::fs::write(&dump_path, &zip_bytes).expect("write verification zip");
        }

        let files = parse_and_verify_zip(&zip_bytes);
        assert_eq!(files.len(), 5);
        assert_eq!(&files["draws.arrow"][0..6], b"ARROW1");
        assert_eq!(
            &files["draws.arrow"][files["draws.arrow"].len() - 6..],
            b"ARROW1"
        );
        let csv = std::str::from_utf8(&files["draws.csv"]).expect("csv utf8");
        assert_eq!(csv.lines().count(), 1 + 50); // header + 2*25 draws
    }

    #[test]
    fn export_enforces_wasm_safe_caps_before_allocating_even_with_empty_params() {
        // 2 * 100_000_000 rows * (4 + 4 bytes for chain/draw) = 1.6 GiB > 1 GiB safe Arrow limit.
        let arrow_err = write_draws_arrow_ipc(&[], &[], 2, 100_000_000).unwrap_err();
        assert!(
            arrow_err.contains("export limit") || arrow_err.contains("overflow"),
            "unexpected Arrow cap error: {arrow_err}"
        );

        // 1 chain x 100_000_000 draws with 0 params = 1,088,888,901 exact CSV bytes > 1 GiB:
        // must be rejected immediately pre-flight without allocating!
        let csv_err = format_draws_csv(&[], &[], 1, 100_000_000).unwrap_err();
        assert!(
            csv_err.contains("export limit") || csv_err.contains("overflow"),
            "unexpected CSV cap error for 1x100M empty params: {csv_err}"
        );

        // Per-row CSV byte cap: floats with long decimal expansions pass pre-flight lower bound
        // but must be rejected before growing past `max_bytes`.
        let params = vec!["theta".to_owned()];
        let draws = vec![
            core::f64::consts::PI,
            core::f64::consts::E,
            -1.234_567_890_123_456,
        ];
        let full_csv =
            export_draws_csv_with_limit(&params, &draws, 1, 3, 10_000).expect("full csv");
        // Exact boundary succeeds; 1 byte tighter fails cleanly before growing past limit.
        assert_eq!(
            export_draws_csv_with_limit(&params, &draws, 1, 3, full_csv.len()).expect("exact fit"),
            full_csv
        );
        let tight_csv_err =
            export_draws_csv_with_limit(&params, &draws, 1, 3, full_csv.len() - 1).unwrap_err();
        assert!(
            tight_csv_err.contains("exceeds export limit"),
            "unexpected tight CSV limit error: {tight_csv_err}"
        );

        // Arrow exact schema + footer byte accounting with long parameter names.
        let long_params = vec!["a".repeat(2_048), "b".repeat(2_048)];
        let small_draws = vec![1.0, 2.0];
        let full_arrow = export_draws_arrow_with_limit(&long_params, &small_draws, 1, 1, 1_000_000)
            .expect("full arrow");
        assert!(
            full_arrow.len() > 8_192,
            "expected > 8 KiB with two 2 KiB names in schema+footer, got {}",
            full_arrow.len()
        );
        // Exact encoded byte count succeeds; 1 byte smaller is rejected BEFORE allocating output.
        let exact_arrow =
            export_draws_arrow_with_limit(&long_params, &small_draws, 1, 1, full_arrow.len())
                .expect("exact arrow fit");
        assert_eq!(exact_arrow.len(), full_arrow.len());
        let tight_arrow_err =
            export_draws_arrow_with_limit(&long_params, &small_draws, 1, 1, full_arrow.len() - 1)
                .unwrap_err();
        assert!(
            tight_arrow_err.contains("exceeds export limit"),
            "unexpected tight Arrow limit error: {tight_arrow_err}"
        );

        // Checked align_up catches near-usize::MAX overflow cleanly.
        assert_eq!(checked_align_up(usize::MAX, 64), None);
    }

    #[test]
    fn zip_archive_rejects_unsafe_or_duplicate_entry_names() {
        let bad_names = [
            "",
            "bad\0name.txt",
            "/abs/path.txt",
            "\\abs\\win.txt",
            "../escape.txt",
            "dir/../escape.txt",
            "dir\\..\\escape.txt",
            "..",
            "C:foo.txt",
            "C:\\foo.txt",
            "d:/bar.txt",
        ];
        for name in bad_names {
            let err = build_zip_archive(&[(name, b"payload")]).unwrap_err();
            assert!(
                !err.is_empty(),
                "expected error for invalid ZIP entry name `{name:?}`"
            );
        }

        // Duplicate entry names must be rejected.
        let dup_err = build_zip_archive(&[("model.num", b"a"), ("model.num", b"b")]).unwrap_err();
        assert!(
            dup_err.contains("duplicate ZIP entry name"),
            "unexpected duplicate entry error: {dup_err}"
        );

        // Safe relative nested paths are accepted.
        let ok = build_zip_archive(&[("nested/model.num", b"ok")]).expect("valid nested path");
        let files = parse_and_verify_zip(&ok);
        assert_eq!(files["nested/model.num"], b"ok");
    }
}
