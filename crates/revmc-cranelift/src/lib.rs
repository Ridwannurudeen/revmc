#![doc = include_str!("../README.md")]
#![cfg_attr(not(test), warn(unused_extern_crates))]
#![cfg_attr(docsrs, feature(doc_cfg))]

use codegen::ir::Function;
use cranelift::{
    codegen::ir::{FuncRef, StackSlot},
    prelude::*,
};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{DataDescription, FuncId, FuncOrDataId, Linkage, Module, ModuleError};
use cranelift_object::{ObjectBuilder, ObjectModule};
use pretty_clif::CommentWriter;
use revmc_backend::{
    eyre::eyre, Backend, BackendTypes, Builder, OptimizationLevel, Result, TailCallKind,
    TypeMethods, U256,
};
use std::{
    collections::{HashMap, HashSet},
    io::Write,
    path::Path,
    sync::{Arc, RwLock},
};

mod pretty_clif;

pub use cranelift;
pub use cranelift_jit;
pub use cranelift_module;
pub use cranelift_native;

// ---------------------------------------------------------------------------
// CraneliftType — extends Cranelift's native type system with a synthetic I256
// ---------------------------------------------------------------------------

/// A Cranelift type, extended with a synthetic 256-bit integer type represented
/// internally as two 128-bit halves.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum CraneliftType {
    /// A native Cranelift type (i8, i16, i32, i64, i128, pointer, …).
    Native(Type),
    /// Synthetic 256-bit integer — stored/operated on as `(lo: i128, hi: i128)`.
    I256,
    /// I256 at a function-signature ABI boundary.
    /// Cranelift's x64 backend does not support i128 in function signatures, so
    /// we represent each I256 as **4 × i64** (lo_lo, lo_hi, hi_lo, hi_hi).
    /// Used exclusively in `fn_param_types` for inner IR-builtin functions.
    I256Sig,
    /// Synthetic 160-bit integer for Ethereum addresses — stored as
    /// `(lo: i128, hi: i128)` where hi uses only the lower 32 bits.
    I160,
}

impl CraneliftType {
    #[inline]
    fn native(self) -> Type {
        match self {
            Self::Native(t) => t,
            Self::I256 => panic!("CraneliftType::I256 used where a native type was expected"),
            Self::I256Sig => panic!("CraneliftType::I256Sig used where a native type was expected"),
            Self::I160 => panic!("CraneliftType::I160 used where a native type was expected"),
        }
    }

    #[inline]
    #[allow(dead_code)]
    fn is_i256(self) -> bool {
        matches!(self, Self::I256 | Self::I256Sig)
    }

    /// Byte size of the type.
    fn byte_size(self) -> u32 {
        match self {
            Self::Native(t) => t.bytes(),
            Self::I256 | Self::I256Sig => 32,
            Self::I160 => 20,
        }
    }
}

// ---------------------------------------------------------------------------
// CraneliftValue — extends Cranelift's SSA Value with an I256 pair
// ---------------------------------------------------------------------------

/// An SSA value in the Cranelift backend, extended to represent 256-bit integers
/// as a `(lo: Value<i128>, hi: Value<i128>)` pair.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum CraneliftValue {
    /// A single native Cranelift SSA value.
    Native(Value),
    /// A 256-bit integer represented as two 128-bit halves.
    /// `lo` holds bits 0–127, `hi` holds bits 128–255.
    I256(Value, Value),
    /// A 160-bit integer (Ethereum address) represented as two i128 halves.
    /// `lo` holds bits 0–127, `hi` holds bits 128–159 (upper 96 bits are always 0).
    I160(Value, Value),
}

impl CraneliftValue {
    #[inline]
    fn native(self) -> Value {
        match self {
            Self::Native(v) => v,
            Self::I256(..) => panic!("CraneliftValue::I256 used where a native value was expected"),
            Self::I160(..) => panic!("CraneliftValue::I160 used where a native value was expected"),
        }
    }

    #[inline]
    fn i256(self) -> (Value, Value) {
        match self {
            Self::I256(lo, hi) => (lo, hi),
            Self::Native(..) => {
                panic!("CraneliftValue::Native used where an I256 value was expected")
            }
            Self::I160(..) => {
                panic!("CraneliftValue::I160 used where an I256 value was expected")
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 256-bit software helpers (div / rem) — registered in the JIT symbol table
// and emitted as call instructions in AOT mode.
// ---------------------------------------------------------------------------

fn u128s_to_u256(lo: u128, hi: u128) -> U256 {
    U256::from_limbs([lo as u64, (lo >> 64) as u64, hi as u64, (hi >> 64) as u64])
}

fn u256_to_u128s(v: U256) -> (u128, u128) {
    let l = v.into_limbs();
    let lo = l[0] as u128 | ((l[1] as u128) << 64);
    let hi = l[2] as u128 | ((l[3] as u128) << 64);
    (lo, hi)
}

unsafe extern "C" fn revmc_i256_udiv(
    a_lo_lo: u64, a_lo_hi: u64,
    a_hi_lo: u64, a_hi_hi: u64,
    b_lo_lo: u64, b_lo_hi: u64,
    b_hi_lo: u64, b_hi_hi: u64,
    out_lo: *mut u128,
    out_hi: *mut u128,
) {
    let a_lo = a_lo_lo as u128 | ((a_lo_hi as u128) << 64);
    let a_hi = a_hi_lo as u128 | ((a_hi_hi as u128) << 64);
    let b_lo = b_lo_lo as u128 | ((b_lo_hi as u128) << 64);
    let b_hi = b_hi_lo as u128 | ((b_hi_hi as u128) << 64);
    let a = u128s_to_u256(a_lo, a_hi);
    let b = u128s_to_u256(b_lo, b_hi);
    let (lo, hi) = if b == U256::ZERO { (0u128, 0u128) } else { u256_to_u128s(a.wrapping_div(b)) };
    unsafe {
        *out_lo = lo;
        *out_hi = hi;
    }
}

unsafe extern "C" fn revmc_i256_urem(
    a_lo_lo: u64, a_lo_hi: u64,
    a_hi_lo: u64, a_hi_hi: u64,
    b_lo_lo: u64, b_lo_hi: u64,
    b_hi_lo: u64, b_hi_hi: u64,
    out_lo: *mut u128,
    out_hi: *mut u128,
) {
    let a_lo = a_lo_lo as u128 | ((a_lo_hi as u128) << 64);
    let a_hi = a_hi_lo as u128 | ((a_hi_hi as u128) << 64);
    let b_lo = b_lo_lo as u128 | ((b_lo_hi as u128) << 64);
    let b_hi = b_hi_lo as u128 | ((b_hi_hi as u128) << 64);
    let a = u128s_to_u256(a_lo, a_hi);
    let b = u128s_to_u256(b_lo, b_hi);
    let (lo, hi) = if b == U256::ZERO { (0u128, 0u128) } else { u256_to_u128s(a.wrapping_rem(b)) };
    unsafe {
        *out_lo = lo;
        *out_hi = hi;
    }
}

/// Signed division for EVM (SDIV).  Returns 0 on divide-by-zero.
/// Handles the overflow case MIN / -1 = MIN per EVM spec.
unsafe extern "C" fn revmc_i256_sdiv(
    a_lo_lo: u64, a_lo_hi: u64,
    a_hi_lo: u64, a_hi_hi: u64,
    b_lo_lo: u64, b_lo_hi: u64,
    b_hi_lo: u64, b_hi_hi: u64,
    out_lo: *mut u128,
    out_hi: *mut u128,
) {
    let a_lo = a_lo_lo as u128 | ((a_lo_hi as u128) << 64);
    let a_hi = a_hi_lo as u128 | ((a_hi_hi as u128) << 64);
    let b_lo = b_lo_lo as u128 | ((b_lo_hi as u128) << 64);
    let b_hi = b_hi_lo as u128 | ((b_hi_hi as u128) << 64);
    let a = u128s_to_u256(a_lo, a_hi);
    let b = u128s_to_u256(b_lo, b_hi);

    if b == U256::ZERO {
        unsafe {
            *out_lo = 0;
            *out_hi = 0;
        }
        return;
    }

    let sign_a = a_hi >> 127 != 0;
    let sign_b = b_hi >> 127 != 0;

    // abs(a) and abs(b)
    let abs_a = if sign_a { twos_complement_u256(a) } else { a };
    let abs_b = if sign_b { twos_complement_u256(b) } else { b };

    let q = abs_a.wrapping_div(abs_b);

    // EVM overflow: MIN / -1 = MIN (the only case where wrapping_div would give wrong result)
    // wrapping_div already handles this correctly for U256 since MIN is represented as 2^255.

    let result = if sign_a ^ sign_b { twos_complement_u256(q) } else { q };

    let (lo, hi) = u256_to_u128s(result);
    unsafe {
        *out_lo = lo;
        *out_hi = hi;
    }
}

/// Signed remainder for EVM (SMOD).  Returns 0 on divide-by-zero.
unsafe extern "C" fn revmc_i256_srem(
    a_lo_lo: u64, a_lo_hi: u64,
    a_hi_lo: u64, a_hi_hi: u64,
    b_lo_lo: u64, b_lo_hi: u64,
    b_hi_lo: u64, b_hi_hi: u64,
    out_lo: *mut u128,
    out_hi: *mut u128,
) {
    let a_lo = a_lo_lo as u128 | ((a_lo_hi as u128) << 64);
    let a_hi = a_hi_lo as u128 | ((a_hi_hi as u128) << 64);
    let b_lo = b_lo_lo as u128 | ((b_lo_hi as u128) << 64);
    let b_hi = b_hi_lo as u128 | ((b_hi_hi as u128) << 64);
    let a = u128s_to_u256(a_lo, a_hi);
    let b = u128s_to_u256(b_lo, b_hi);

    if b == U256::ZERO {
        unsafe {
            *out_lo = 0;
            *out_hi = 0;
        }
        return;
    }

    let sign_a = a_hi >> 127 != 0;
    let sign_b = b_hi >> 127 != 0;

    let abs_a = if sign_a { twos_complement_u256(a) } else { a };
    let abs_b = if sign_b { twos_complement_u256(b) } else { b };

    let r = abs_a.wrapping_rem(abs_b);

    // The sign of the remainder follows the dividend.
    let result = if sign_a { twos_complement_u256(r) } else { r };

    let (lo, hi) = u256_to_u128s(result);
    unsafe {
        *out_lo = lo;
        *out_hi = hi;
    }
}

fn twos_complement_u256(v: U256) -> U256 {
    v.wrapping_neg()
}

// ---------------------------------------------------------------------------
// EvmCraneliftBackend
// ---------------------------------------------------------------------------

/// The Cranelift-based EVM bytecode compiler backend.
#[allow(missing_debug_implementations)]
#[must_use]
pub struct EvmCraneliftBackend {
    builder_context: FunctionBuilderContext,
    ctx: codegen::Context,
    module: ModuleWrapper,
    symbols: Symbols,
    opt_level: OptimizationLevel,
    comments: CommentWriter,
    functions: Vec<FuncId>,
    /// The last function built but not yet defined in the module.
    /// Defined lazily (before ctx.func.clear()) to handle multi-function modules.
    pending_define: Option<FuncId>,
}

#[allow(clippy::new_without_default)]
impl EvmCraneliftBackend {
    /// Returns `Ok(())` if the current architecture is supported.
    pub fn is_supported() -> Result<(), &'static str> {
        cranelift_native::builder().map(drop)
    }

    /// Creates a new instance of the JIT compiler.
    #[track_caller]
    pub fn new(aot: bool, opt_level: OptimizationLevel) -> Self {
        let symbols = Symbols::new();
        let module = ModuleWrapper::new(aot, opt_level, &symbols).unwrap();
        Self {
            builder_context: FunctionBuilderContext::new(),
            ctx: module.get().make_context(),
            module,
            symbols,
            opt_level,
            comments: CommentWriter::new(),
            functions: Vec::new(),
            pending_define: None,
        }
    }

    fn finish_module(&mut self) -> Result<Option<ObjectModule>> {
        let aot = match self.module {
            ModuleWrapper::Jit(_) => {
                let new = ModuleWrapper::new_jit(self.opt_level, self.symbols.clone())?;
                let ModuleWrapper::Jit(old) = std::mem::replace(&mut self.module, new) else {
                    unreachable!()
                };
                unsafe { old.free_memory() };
                None
            }
            ModuleWrapper::Aot(_) => {
                let new = ModuleWrapper::new_aot(self.opt_level)?;
                let ModuleWrapper::Aot(old) = std::mem::replace(&mut self.module, new) else {
                    unreachable!()
                };
                Some(old)
            }
        };
        self.module.get().clear_context(&mut self.ctx);
        Ok(aot)
    }
}

impl BackendTypes for EvmCraneliftBackend {
    type Type = CraneliftType;
    type Value = CraneliftValue;
    type StackSlot = StackSlot;
    type BasicBlock = Block;
    type Function = FuncRef;
}

impl TypeMethods for EvmCraneliftBackend {
    fn type_ptr(&self) -> CraneliftType {
        CraneliftType::Native(self.module.get().target_config().pointer_type())
    }

    fn type_ptr_sized_int(&self) -> CraneliftType {
        self.type_ptr()
    }

    fn type_int(&self, bits: u32) -> CraneliftType {
        if bits == 256 {
            return CraneliftType::I256;
        }
        if bits == 160 {
            return CraneliftType::I160;
        }
        // Cranelift has no i1; map boolean values to i8.
        if bits == 1 {
            return CraneliftType::Native(types::I8);
        }
        bits.try_into()
            .ok()
            .and_then(Type::int)
            .map(CraneliftType::Native)
            .unwrap_or_else(|| unimplemented!("type: i{bits}"))
    }

    fn type_array(&self, ty: CraneliftType, size: u32) -> CraneliftType {
        unimplemented!("type: [{size} x {ty:?}]")
    }

    fn type_bit_width(&self, ty: CraneliftType) -> u32 {
        match ty {
            CraneliftType::Native(t) => t.bits(),
            CraneliftType::I256 | CraneliftType::I256Sig => 256,
            CraneliftType::I160 => 160,
        }
    }
}

impl Backend for EvmCraneliftBackend {
    type Builder<'a> = EvmCraneliftBuilder<'a>;
    type FuncId = FuncId;

    fn ir_extension(&self) -> &'static str {
        "clif"
    }

    fn set_module_name(&mut self, name: &str) {
        let _ = name;
    }

    fn set_is_dumping(&mut self, yes: bool) {
        self.ctx.set_disasm(yes);
    }

    fn set_debug_assertions(&mut self, yes: bool) {
        let _ = yes;
    }

    fn opt_level(&self) -> OptimizationLevel {
        self.opt_level
    }

    fn set_opt_level(&mut self, level: OptimizationLevel) {
        self.opt_level = level;
    }

    fn is_aot(&self) -> bool {
        self.module.is_aot()
    }

    fn function_name_is_unique(&self, name: &str) -> bool {
        self.module.get().get_name(name).is_none()
    }

    fn dump_ir(&mut self, path: &Path) -> Result<()> {
        crate::pretty_clif::write_clif_file(
            path,
            self.module.get().isa(),
            &self.ctx.func,
            &self.comments,
        );
        Ok(())
    }

    fn dump_disasm(&mut self, path: &Path) -> Result<()> {
        if let Some(disasm) = &self.ctx.compiled_code().unwrap().vcode {
            crate::pretty_clif::write_ir_file(path, |file| file.write_all(disasm.as_bytes()))
        }
        Ok(())
    }

    fn build_function(
        &mut self,
        name: &str,
        ret: Option<CraneliftType>,
        params: &[CraneliftType],
        param_names: &[&str],
        linkage: revmc_backend::Linkage,
    ) -> Result<(Self::Builder<'_>, FuncId)> {
        // If a previous function was built but not yet defined, define it now before
        // ctx.func.clear() erases its IR.  This handles multi-function modules correctly.
        if let Some(pending_id) = self.pending_define.take() {
            self.module.get_mut().define_function(pending_id, &mut self.ctx)?;
            self.module.get().clear_context(&mut self.ctx);
        }
        self.ctx.func.clear();
        if let Some(ret) = ret {
            // Function return values are always native types (i8 / pointer).
            self.ctx.func.signature.returns.push(AbiParam::new(ret.native()));
        }
        for param in params {
            self.ctx.func.signature.params.push(AbiParam::new(param.native()));
        }
        let _ = param_names;
        let ptr_type = self.type_ptr().native();
        let id = self.module.get_mut().declare_function(
            name,
            convert_linkage(linkage),
            &self.ctx.func.signature,
        )?;
        self.functions.push(id);
        self.pending_define = Some(id);
        // Build fn_param_types from the signature BEFORE creating FunctionBuilder
        // (which mutably borrows self.ctx.func, preventing the immutable borrow below).
        let fn_param_types: Vec<CraneliftType> = self
            .ctx
            .func
            .signature
            .params
            .iter()
            .map(|p| CraneliftType::Native(p.value_type))
            .collect();
        let bcx = FunctionBuilder::new(&mut self.ctx.func, &mut self.builder_context);
        let mut builder = EvmCraneliftBuilder {
            module: &mut self.module,
            comments: &mut self.comments,
            bcx: std::mem::ManuallyDrop::new(bcx),
            ptr_type,
            symbols: self.symbols.clone(),
            entry_block: Block::from_u32(0),
            fn_param_types,
            sret_ptr: None,
            sret_funcs: HashSet::new(),
        };
        let entry = builder.bcx.create_block();
        builder.entry_block = entry;
        builder.bcx.append_block_params_for_function_params(entry);
        builder.bcx.switch_to_block(entry);
        Ok((builder, id))
    }

    fn verify_module(&mut self) -> Result<()> {
        Ok(())
    }

    fn optimize_module(&mut self) -> Result<()> {
        // Define the last pending function (all previous ones were defined in build_function).
        if let Some(pending_id) = self.pending_define.take() {
            self.module.get_mut().define_function(pending_id, &mut self.ctx)?;
            self.module.get().clear_context(&mut self.ctx);
        }
        self.functions.clear();
        self.module.finalize_definitions()?;
        self.comments.clear();
        Ok(())
    }

    fn write_object<W: std::io::Write>(&mut self, w: W) -> Result<()> {
        let module =
            self.finish_module()?.ok_or_else(|| eyre!("cannot write object in JIT mode"))?;
        let product = module.finish();
        product.object.write_stream(w).map_err(|e| eyre!("{e}"))?;
        Ok(())
    }

    fn jit_function(&mut self, id: Self::FuncId) -> Result<usize> {
        self.module.get_finalized_function(id).map(|ptr| ptr as usize)
    }

    unsafe fn free_function(&mut self, id: Self::FuncId) -> Result<()> {
        let _ = id;
        Ok(())
    }

    unsafe fn free_all_functions(&mut self) -> Result<()> {
        self.finish_module().map(drop)
    }
}

// ---------------------------------------------------------------------------
// EvmCraneliftBuilder
// ---------------------------------------------------------------------------

/// The Cranelift-based EVM bytecode compiler function builder.
#[allow(missing_debug_implementations)]
pub struct EvmCraneliftBuilder<'a> {
    module: &'a mut ModuleWrapper,
    comments: &'a mut CommentWriter,
    /// Wrapped in ManuallyDrop so we can take ownership and call finalize() (which takes self).
    bcx: std::mem::ManuallyDrop<FunctionBuilder<'a>>,
    ptr_type: Type,
    symbols: Symbols,
    /// The function entry block; its params are the function arguments.
    entry_block: Block,
    /// Logical parameter types (before I256→4×i64 splitting).
    /// Used by fn_param() to reconstruct the right CraneliftValue.
    fn_param_types: Vec<CraneliftType>,
    /// When inside an sret inner function (I256 return via pointer), holds the
    /// pointer to the 32-byte output slot that `ret` should write the result into.
    sret_ptr: Option<Value>,
    /// FuncRefs that were declared with an implicit sret pointer for I256 return.
    /// tail_call allocates a stack slot and passes the pointer for these.
    sret_funcs: HashSet<FuncRef>,
}

impl Drop for EvmCraneliftBuilder<'_> {
    fn drop(&mut self) {
        // FunctionBuilderContext must be finalized between function compilations;
        // without finalize() the next FunctionBuilder::new panics ("func_ctx.is_empty()").
        // finalize() takes self by value, so use ManuallyDrop::take to get ownership.
        // Skip if already panicking to avoid double-panic → SIGABRT.
        if !std::thread::panicking() {
            let mut bcx = unsafe { std::mem::ManuallyDrop::take(&mut self.bcx) };
            bcx.seal_all_blocks();
            bcx.finalize();
        }
    }
}

impl BackendTypes for EvmCraneliftBuilder<'_> {
    type Type = CraneliftType;
    type Value = CraneliftValue;
    type StackSlot = StackSlot;
    type BasicBlock = Block;
    type Function = FuncRef;
}

impl TypeMethods for EvmCraneliftBuilder<'_> {
    fn type_ptr(&self) -> CraneliftType {
        CraneliftType::Native(self.ptr_type)
    }

    fn type_ptr_sized_int(&self) -> CraneliftType {
        CraneliftType::Native(self.ptr_type)
    }

    fn type_int(&self, bits: u32) -> CraneliftType {
        if bits == 256 {
            return CraneliftType::I256;
        }
        if bits == 160 {
            return CraneliftType::I160;
        }
        // Cranelift has no i1; map boolean values to i8.
        if bits == 1 {
            return CraneliftType::Native(types::I8);
        }
        bits.try_into()
            .ok()
            .and_then(Type::int)
            .map(CraneliftType::Native)
            .unwrap_or_else(|| unimplemented!("type: i{bits}"))
    }

    fn type_array(&self, ty: CraneliftType, size: u32) -> CraneliftType {
        unimplemented!("type: [{size} x {ty:?}]")
    }

    fn type_bit_width(&self, ty: CraneliftType) -> u32 {
        match ty {
            CraneliftType::Native(t) => t.bits(),
            CraneliftType::I256 | CraneliftType::I256Sig => 256,
            CraneliftType::I160 => 160,
        }
    }
}

impl<'a> EvmCraneliftBuilder<'a> {
    // ------------------------------------------------------------------
    // Private helpers for I256 arithmetic
    // ------------------------------------------------------------------

    /// Emit an i128 zero constant.
    #[inline]
    fn zero128(&mut self) -> Value {
        let lo = self.bcx.ins().iconst(types::I64, 0);
        let hi = self.bcx.ins().iconst(types::I64, 0);
        self.bcx.ins().iconcat(lo, hi)
    }

    /// Build an i128 Cranelift value from a Rust u128.
    #[inline]
    fn u128_const(&mut self, v: u128) -> Value {
        let lo = self.bcx.ins().iconst(types::I64, v as i64);
        let hi = self.bcx.ins().iconst(types::I64, (v >> 64) as i64);
        self.bcx.ins().iconcat(lo, hi)
    }

    /// Build a CraneliftValue::I256 from a U256 constant.
    fn build_iconst_256(&mut self, value: U256) -> CraneliftValue {
        let limbs = value.into_limbs();
        let lo = limbs[0] as u128 | ((limbs[1] as u128) << 64);
        let hi = limbs[2] as u128 | ((limbs[3] as u128) << 64);
        CraneliftValue::I256(self.u128_const(lo), self.u128_const(hi))
    }

    /// 256-bit addition.
    fn add_i256(&mut self, a: CraneliftValue, b: CraneliftValue) -> CraneliftValue {
        let (a_lo, a_hi) = a.i256();
        let (b_lo, b_hi) = b.i256();
        // lo = a_lo + b_lo, with carry
        let (sum_lo, carry) = self.bcx.ins().uadd_overflow(a_lo, b_lo);
        let carry128 = self.bcx.ins().uextend(types::I128, carry);
        // hi = a_hi + b_hi + carry
        let sum_hi = self.bcx.ins().iadd(a_hi, b_hi);
        let sum_hi = self.bcx.ins().iadd(sum_hi, carry128);
        CraneliftValue::I256(sum_lo, sum_hi)
    }

    /// 256-bit subtraction.
    fn sub_i256(&mut self, a: CraneliftValue, b: CraneliftValue) -> CraneliftValue {
        let (a_lo, a_hi) = a.i256();
        let (b_lo, b_hi) = b.i256();
        let (diff_lo, borrow) = self.bcx.ins().usub_overflow(a_lo, b_lo);
        let borrow128 = self.bcx.ins().uextend(types::I128, borrow);
        let diff_hi = self.bcx.ins().isub(a_hi, b_hi);
        let diff_hi = self.bcx.ins().isub(diff_hi, borrow128);
        CraneliftValue::I256(diff_lo, diff_hi)
    }

    /// Unsigned multiply-high for i128 × i128 → upper 128 bits.
    /// Cranelift x64 does not implement `umulhi.i128`, so we decompose into
    /// four 64-bit `umulhi.i64` operations (each maps to a single MULQ).
    ///
    /// Algorithm: split A = AL | (AH<<64), B = BL | (BH<<64), then
    ///   A*B (256-bit) = AL*BL + (AL*BH + AH*BL)<<64 + AH*BH<<128
    ///
    /// upper128 = ((AL*BL>>64) + (AL*BH & mask64) + (AH*BL & mask64))>>64
    ///           + (AL*BH>>64) + (AH*BL>>64) + AH*BH
    fn umulhi128(&mut self, a: Value, b: Value) -> Value {
        let (al, ah) = self.bcx.ins().isplit(a);
        let (bl, bh) = self.bcx.ins().isplit(b);

        // Four 64-bit multiply-high and low products:
        let ll_lo = self.bcx.ins().imul(al, bl);
        let ll_hi = self.bcx.ins().umulhi(al, bl); // = umulhi64(AL, BL)
        let ll = self.bcx.ins().iconcat(ll_lo, ll_hi); // full 128-bit AL*BL

        let lh_lo = self.bcx.ins().imul(al, bh);
        let lh_hi = self.bcx.ins().umulhi(al, bh);
        let lh = self.bcx.ins().iconcat(lh_lo, lh_hi); // full 128-bit AL*BH

        let hl_lo = self.bcx.ins().imul(ah, bl);
        let hl_hi = self.bcx.ins().umulhi(ah, bl);
        let hl = self.bcx.ins().iconcat(hl_lo, hl_hi); // full 128-bit AH*BL

        let hh_lo = self.bcx.ins().imul(ah, bh);
        let hh_hi = self.bcx.ins().umulhi(ah, bh);
        let hh = self.bcx.ins().iconcat(hh_lo, hh_hi); // full 128-bit AH*BH

        // mask for lower 64 bits (as i128)
        let mask64 = {
            let m64 = self.bcx.ins().iconst(types::I64, -1_i64); // 0xFFFF_FFFF_FFFF_FFFF
            self.bcx.ins().uextend(types::I128, m64)
        };

        // mid = (ll >> 64) + (lh & mask64) + (hl & mask64)
        let ll_hi128 = self.bcx.ins().ushr_imm(ll, 64);
        let lh_low = self.bcx.ins().band(lh, mask64);
        let hl_low = self.bcx.ins().band(hl, mask64);
        let mid = self.bcx.ins().iadd(ll_hi128, lh_low);
        let mid = self.bcx.ins().iadd(mid, hl_low);

        // carry into upper 128 bits
        let mid_carry = self.bcx.ins().ushr_imm(mid, 64);
        let lh_upper = self.bcx.ins().ushr_imm(lh, 64);
        let hl_upper = self.bcx.ins().ushr_imm(hl, 64);

        let upper = self.bcx.ins().iadd(mid_carry, lh_upper);
        let upper = self.bcx.ins().iadd(upper, hl_upper);
        self.bcx.ins().iadd(upper, hh)
    }

    /// 256-bit multiplication (modulo 2^256).
    fn mul_i256(&mut self, a: CraneliftValue, b: CraneliftValue) -> CraneliftValue {
        let (a_lo, a_hi) = a.i256();
        let (b_lo, b_hi) = b.i256();
        // result_lo = lower128(a_lo * b_lo)
        let lo = self.bcx.ins().imul(a_lo, b_lo);
        // result_hi = umulhi128(a_lo, b_lo) + a_lo*b_hi + a_hi*b_lo  (all mod 2^128)
        let carry = self.umulhi128(a_lo, b_lo);
        let cross1 = self.bcx.ins().imul(a_lo, b_hi);
        let cross2 = self.bcx.ins().imul(a_hi, b_lo);
        let hi = self.bcx.ins().iadd(carry, cross1);
        let hi = self.bcx.ins().iadd(hi, cross2);
        CraneliftValue::I256(lo, hi)
    }

    /// 256-bit division/remainder via a C helper.
    /// `helper_name` must be one of: `revmc_i256_udiv`, `revmc_i256_urem`,
    /// `revmc_i256_sdiv`, `revmc_i256_srem`.
    fn divrem_i256(
        &mut self,
        a: CraneliftValue,
        b: CraneliftValue,
        helper_name: &str,
        helper_addr: usize,
    ) -> CraneliftValue {
        let (a_lo, a_hi) = a.i256();
        let (b_lo, b_hi) = b.i256();
        let ptr_ty = self.ptr_type;

        // Split each i128 into two i64s for the ABI (Cranelift x64 doesn't support i128 params).
        let (a_lo_lo, a_lo_hi) = self.bcx.ins().isplit(a_lo);
        let (a_hi_lo, a_hi_hi) = self.bcx.ins().isplit(a_hi);
        let (b_lo_lo, b_lo_hi) = self.bcx.ins().isplit(b_lo);
        let (b_hi_lo, b_hi_hi) = self.bcx.ins().isplit(b_hi);

        // Allocate two i128 output slots on the stack.
        let out_slot = self.bcx.create_sized_stack_slot(StackSlotData {
            kind: StackSlotKind::ExplicitSlot,
            size: 32,
            align_shift: 4,
        });
        let out_lo_ptr = self.bcx.ins().stack_addr(ptr_ty, out_slot, 0);
        let out_hi_ptr = self.bcx.ins().stack_addr(ptr_ty, out_slot, 16);

        // Declare / look up the helper function (8×i64 params + 2 ptr params).
        let callee = self.get_or_declare_helper(
            helper_name,
            helper_addr,
            &[
                types::I64, types::I64, types::I64, types::I64,
                types::I64, types::I64, types::I64, types::I64,
                ptr_ty, ptr_ty,
            ],
            None,
        );

        self.bcx.ins().call(
            callee,
            &[a_lo_lo, a_lo_hi, a_hi_lo, a_hi_hi, b_lo_lo, b_lo_hi, b_hi_lo, b_hi_hi, out_lo_ptr, out_hi_ptr],
        );

        let lo = self.bcx.ins().load(types::I128, MemFlags::trusted(), out_lo_ptr, 0);
        let hi = self.bcx.ins().load(types::I128, MemFlags::trusted(), out_hi_ptr, 0);
        CraneliftValue::I256(lo, hi)
    }

    /// Declare (or look up) an external C helper function.
    fn get_or_declare_helper(
        &mut self,
        name: &str,
        addr: usize,
        params: &[Type],
        ret: Option<Type>,
    ) -> FuncRef {
        if let Some(f) = self.get_function(name) {
            return f;
        }
        let mut sig = self.module.get().make_signature();
        if let Some(r) = ret {
            sig.returns.push(AbiParam::new(r));
        }
        for &p in params {
            sig.params.push(AbiParam::new(p));
        }
        self.symbols.insert(name.to_string(), addr as *const u8);
        let id =
            self.module.get_mut().declare_function(name, Linkage::Import, &sig).unwrap();
        self.module.get_mut().declare_func_in_func(id, self.bcx.func)
    }

    /// 256-bit unsigned left shift. Handles shift >= 256 correctly (returns 0).
    fn shl_i256(&mut self, a: CraneliftValue, n: CraneliftValue) -> CraneliftValue {
        let (a_lo, a_hi) = a.i256();
        let (n_lo, n_hi) = n.i256();
        let zero128 = self.zero128();

        // We only need the lower 9 bits of the shift amount.
        // n_hi != 0  →  shift >= 2^128 >= 256  →  result = 0
        let n_hi_nz = self.bcx.ins().icmp_imm(IntCC::NotEqual, n_hi, 0);

        // Reduce n_lo to i64 (we've verified n < 2^128 when n_hi == 0).
        let n64 = self.bcx.ins().ireduce(types::I64, n_lo);

        // n_lo >= 256  →  shift >= 256  →  result = 0  (check just top bits of n64)
        let n64_ge256 = self.bcx.ins().icmp_imm(IntCC::UnsignedGreaterThanOrEqual, n64, 256);
        // Also guard against the upper 64 bits of n_lo being non-zero.
        let n_lo_hi = {
            let (_lo_lo, lo_hi) = self.bcx.ins().isplit(n_lo);
            self.bcx.ins().icmp_imm(IntCC::NotEqual, lo_hi, 0)
        };
        let inner_overflow = self.bcx.ins().bor(n64_ge256, n_lo_hi);
        let overflow = self.bcx.ins().bor(n_hi_nz, inner_overflow);

        // n >= 128?
        let n_ge_128 = self.bcx.ins().icmp_imm(IntCC::UnsignedGreaterThanOrEqual, n64, 128);

        // Shift amount mod 128 in [0, 127].
        let n_mod128_i64 = self.bcx.ins().band_imm(n64, 127);
        let n_mod128 = self.bcx.ins().uextend(types::I128, n_mod128_i64);

        // For n in [0, 128):
        //   lo_small = a_lo << n
        //   hi_small = (a_hi << n) | carry
        //   where carry = (n == 0) ? 0 : (a_lo >> (128 - n))
        let lo_small = self.bcx.ins().ishl(a_lo, n_mod128);
        let n_eq_0 = self.bcx.ins().icmp_imm(IntCC::Equal, n_mod128_i64, 0);
        let complement_i64 = self.bcx.ins().irsub_imm(n_mod128_i64, 128);
        // complement is in [1, 128] but we guard with n_eq_0 select below
        let complement = self.bcx.ins().uextend(types::I128, complement_i64);
        let carry = self.bcx.ins().ushr(a_lo, complement);
        let carry = self.bcx.ins().select(n_eq_0, zero128, carry);
        let hi_a_shifted = self.bcx.ins().ishl(a_hi, n_mod128);
        let hi_small = self.bcx.ins().bor(hi_a_shifted, carry);

        // For n in [128, 256):
        //   lo_mid = 0
        //   hi_mid = a_lo << (n - 128)   [n_mod128 = n - 128 in this range]
        let hi_mid = self.bcx.ins().ishl(a_lo, n_mod128);

        // Select between small and mid cases.
        let result_lo = self.bcx.ins().select(n_ge_128, zero128, lo_small);
        let result_hi = self.bcx.ins().select(n_ge_128, hi_mid, hi_small);

        // Zero out if overflow.
        let result_lo = self.bcx.ins().select(overflow, zero128, result_lo);
        let result_hi = self.bcx.ins().select(overflow, zero128, result_hi);
        CraneliftValue::I256(result_lo, result_hi)
    }

    /// 256-bit unsigned (logical) right shift.
    fn ushr_i256(&mut self, a: CraneliftValue, n: CraneliftValue) -> CraneliftValue {
        let (a_lo, a_hi) = a.i256();
        let (n_lo, n_hi) = n.i256();
        let zero128 = self.zero128();

        let n_hi_nz = self.bcx.ins().icmp_imm(IntCC::NotEqual, n_hi, 0);
        let n64 = self.bcx.ins().ireduce(types::I64, n_lo);
        let n64_ge256 = self.bcx.ins().icmp_imm(IntCC::UnsignedGreaterThanOrEqual, n64, 256);
        let n_lo_hi = {
            let (_lo_lo, lo_hi) = self.bcx.ins().isplit(n_lo);
            self.bcx.ins().icmp_imm(IntCC::NotEqual, lo_hi, 0)
        };
        let inner_overflow = self.bcx.ins().bor(n64_ge256, n_lo_hi);
        let overflow = self.bcx.ins().bor(n_hi_nz, inner_overflow);

        let n_ge_128 = self.bcx.ins().icmp_imm(IntCC::UnsignedGreaterThanOrEqual, n64, 128);
        let n_mod128_i64 = self.bcx.ins().band_imm(n64, 127);
        let n_mod128 = self.bcx.ins().uextend(types::I128, n_mod128_i64);

        // For n in [0, 128):
        //   hi_small = a_hi >> n
        //   lo_small = (a_lo >> n) | carry  where carry = (n==0) ? 0 : (a_hi << (128-n))
        let hi_small = self.bcx.ins().ushr(a_hi, n_mod128);
        let n_eq_0 = self.bcx.ins().icmp_imm(IntCC::Equal, n_mod128_i64, 0);
        let complement_i64 = self.bcx.ins().irsub_imm(n_mod128_i64, 128);
        let complement = self.bcx.ins().uextend(types::I128, complement_i64);
        let carry = self.bcx.ins().ishl(a_hi, complement);
        let carry = self.bcx.ins().select(n_eq_0, zero128, carry);
        let lo_a_shifted = self.bcx.ins().ushr(a_lo, n_mod128);
        let lo_small = self.bcx.ins().bor(lo_a_shifted, carry);

        // For n in [128, 256):
        //   hi_mid = 0
        //   lo_mid = a_hi >> (n - 128)
        let lo_mid = self.bcx.ins().ushr(a_hi, n_mod128);

        let result_hi = self.bcx.ins().select(n_ge_128, zero128, hi_small);
        let result_lo = self.bcx.ins().select(n_ge_128, lo_mid, lo_small);

        let result_lo = self.bcx.ins().select(overflow, zero128, result_lo);
        let result_hi = self.bcx.ins().select(overflow, zero128, result_hi);
        CraneliftValue::I256(result_lo, result_hi)
    }

    /// 256-bit arithmetic (signed) right shift.
    fn sshr_i256(&mut self, a: CraneliftValue, n: CraneliftValue) -> CraneliftValue {
        let (a_lo, a_hi) = a.i256();
        let (n_lo, n_hi) = n.i256();

        // Sign fill: all-ones if negative, all-zeros if positive.
        let sign_fill = self.bcx.ins().sshr_imm(a_hi, 127);

        let n_hi_nz = self.bcx.ins().icmp_imm(IntCC::NotEqual, n_hi, 0);
        let n64 = self.bcx.ins().ireduce(types::I64, n_lo);
        let n64_ge256 = self.bcx.ins().icmp_imm(IntCC::UnsignedGreaterThanOrEqual, n64, 256);
        let n_lo_hi = {
            let (_lo_lo, lo_hi) = self.bcx.ins().isplit(n_lo);
            self.bcx.ins().icmp_imm(IntCC::NotEqual, lo_hi, 0)
        };
        let inner_overflow = self.bcx.ins().bor(n64_ge256, n_lo_hi);
        let overflow = self.bcx.ins().bor(n_hi_nz, inner_overflow);

        let n_ge_128 = self.bcx.ins().icmp_imm(IntCC::UnsignedGreaterThanOrEqual, n64, 128);
        let n_mod128_i64 = self.bcx.ins().band_imm(n64, 127);
        let n_mod128 = self.bcx.ins().uextend(types::I128, n_mod128_i64);
        let zero128 = self.zero128();

        // For n in [0, 128):
        //   hi_small = a_hi >> n  (arithmetic)
        //   lo_small = (a_lo >> n) | carry  where carry = (n==0) ? 0 : (a_hi << (128-n))
        let hi_small = self.bcx.ins().sshr(a_hi, n_mod128);
        let n_eq_0 = self.bcx.ins().icmp_imm(IntCC::Equal, n_mod128_i64, 0);
        let complement_i64 = self.bcx.ins().irsub_imm(n_mod128_i64, 128);
        let complement = self.bcx.ins().uextend(types::I128, complement_i64);
        let carry = self.bcx.ins().ishl(a_hi, complement);
        let carry = self.bcx.ins().select(n_eq_0, zero128, carry);
        let lo_a_shifted = self.bcx.ins().ushr(a_lo, n_mod128);
        let lo_small = self.bcx.ins().bor(lo_a_shifted, carry);

        // For n in [128, 256):
        //   hi_mid = sign_fill
        //   lo_mid = a_hi >> (n - 128)  (arithmetic)
        let lo_mid = self.bcx.ins().sshr(a_hi, n_mod128);

        let result_hi = self.bcx.ins().select(n_ge_128, sign_fill, hi_small);
        let result_lo = self.bcx.ins().select(n_ge_128, lo_mid, lo_small);

        // Overflow: return sign fill.
        let result_lo = self.bcx.ins().select(overflow, sign_fill, result_lo);
        let result_hi = self.bcx.ins().select(overflow, sign_fill, result_hi);
        CraneliftValue::I256(result_lo, result_hi)
    }

    /// 256-bit count-leading-zeros.
    fn clz_i256(&mut self, a: CraneliftValue) -> CraneliftValue {
        let (a_lo, a_hi) = a.i256();
        let zero128 = self.zero128();

        let hi_is_zero = self.bcx.ins().icmp_imm(IntCC::Equal, a_hi, 0);

        // CLZ of the high half (i128).
        let clz_hi_raw = self.bcx.ins().clz(a_hi);
        // CLZ of the full 256-bit value when hi != 0: just clz(hi).
        // CLZ of the full 256-bit value when hi == 0: 128 + clz(lo).
        let clz_lo_raw = self.bcx.ins().clz(a_lo);
        // 128 + clz(lo) — represented as I256
        let one28 = self.u128_const(128);
        let clz_lo_128 = self.bcx.ins().iadd(one28, clz_lo_raw);

        let clz128 = self.bcx.ins().select(hi_is_zero, clz_lo_128, clz_hi_raw);
        CraneliftValue::I256(clz128, zero128)
    }

    /// 256-bit byte-swap.
    fn bswap_i256(&mut self, a: CraneliftValue) -> CraneliftValue {
        let (a_lo, a_hi) = a.i256();
        // Swap bytes within each half AND swap the halves.
        let new_lo = self.bcx.ins().bswap(a_hi);
        let new_hi = self.bcx.ins().bswap(a_lo);
        CraneliftValue::I256(new_lo, new_hi)
    }

    /// 256-bit unsigned comparison.
    fn icmp_i256(
        &mut self,
        cond: revmc_backend::IntCC,
        a: CraneliftValue,
        b: CraneliftValue,
    ) -> CraneliftValue {
        let (a_lo, a_hi) = a.i256();
        let (b_lo, b_hi) = b.i256();
        let clif_cond = convert_intcc(cond);
        let result = match cond {
            revmc_backend::IntCC::Equal => {
                let hi_eq = self.bcx.ins().icmp(IntCC::Equal, a_hi, b_hi);
                let lo_eq = self.bcx.ins().icmp(IntCC::Equal, a_lo, b_lo);
                self.bcx.ins().band(hi_eq, lo_eq)
            }
            revmc_backend::IntCC::NotEqual => {
                let hi_ne = self.bcx.ins().icmp(IntCC::NotEqual, a_hi, b_hi);
                let lo_ne = self.bcx.ins().icmp(IntCC::NotEqual, a_lo, b_lo);
                self.bcx.ins().bor(hi_ne, lo_ne)
            }
            revmc_backend::IntCC::UnsignedLessThan
            | revmc_backend::IntCC::UnsignedGreaterThan
            | revmc_backend::IntCC::UnsignedLessThanOrEqual
            | revmc_backend::IntCC::UnsignedGreaterThanOrEqual => {
                // Compare hi halves; if equal, fall back to lo halves.
                let hi_cmp = self.bcx.ins().icmp(clif_cond, a_hi, b_hi);
                let hi_eq = self.bcx.ins().icmp(IntCC::Equal, a_hi, b_hi);
                let lo_cmp = self.bcx.ins().icmp(clif_cond, a_lo, b_lo);
                let hi_eq_and_lo = self.bcx.ins().band(hi_eq, lo_cmp);
                self.bcx.ins().bor(hi_cmp, hi_eq_and_lo)
            }
            revmc_backend::IntCC::SignedLessThan
            | revmc_backend::IntCC::SignedGreaterThan
            | revmc_backend::IntCC::SignedLessThanOrEqual
            | revmc_backend::IntCC::SignedGreaterThanOrEqual => {
                // For signed comparison, compare hi halves signed; if equal, lo unsigned.
                let unsigned_cond = match cond {
                    revmc_backend::IntCC::SignedLessThan => IntCC::UnsignedLessThan,
                    revmc_backend::IntCC::SignedGreaterThan => IntCC::UnsignedGreaterThan,
                    revmc_backend::IntCC::SignedLessThanOrEqual => IntCC::UnsignedLessThanOrEqual,
                    revmc_backend::IntCC::SignedGreaterThanOrEqual => {
                        IntCC::UnsignedGreaterThanOrEqual
                    }
                    _ => unreachable!(),
                };
                let hi_cmp = self.bcx.ins().icmp(clif_cond, a_hi, b_hi);
                let hi_eq = self.bcx.ins().icmp(IntCC::Equal, a_hi, b_hi);
                let lo_cmp = self.bcx.ins().icmp(unsigned_cond, a_lo, b_lo);
                let hi_eq_and_lo = self.bcx.ins().band(hi_eq, lo_cmp);
                self.bcx.ins().bor(hi_cmp, hi_eq_and_lo)
            }
        };
        CraneliftValue::Native(result)
    }

    /// Compare I256 against a small immediate.
    fn icmp_imm_i256(
        &mut self,
        cond: revmc_backend::IntCC,
        a: CraneliftValue,
        rhs: i64,
    ) -> CraneliftValue {
        let b = self.build_iconst_256(U256::from(rhs as u64));
        self.icmp_i256(cond, a, b)
    }

    /// Select between two I256 values.
    fn select_i256(
        &mut self,
        cond: Value,
        then_v: CraneliftValue,
        else_v: CraneliftValue,
    ) -> CraneliftValue {
        let (tlo, thi) = then_v.i256();
        let (elo, ehi) = else_v.i256();
        CraneliftValue::I256(
            self.bcx.ins().select(cond, tlo, elo),
            self.bcx.ins().select(cond, thi, ehi),
        )
    }

    /// Load a 256-bit value from memory.
    fn load_i256(&mut self, ptr: Value, flags: MemFlags) -> CraneliftValue {
        let lo = self.bcx.ins().load(types::I128, flags, ptr, 0);
        let hi = self.bcx.ins().load(types::I128, flags, ptr, 16);
        CraneliftValue::I256(lo, hi)
    }

    /// Store a 256-bit value to memory.
    fn store_i256(&mut self, val: CraneliftValue, ptr: Value, flags: MemFlags) {
        let (lo, hi) = val.i256();
        self.bcx.ins().store(flags, lo, ptr, 0);
        self.bcx.ins().store(flags, hi, ptr, 16);
    }

    /// Load a 160-bit (20-byte) value from memory.
    /// Represented as (lo: i128 = bytes[0..16], hi: i128 = bytes[16..20] zero-extended from i32).
    fn load_i160(&mut self, ptr: Value, flags: MemFlags) -> CraneliftValue {
        let lo = self.bcx.ins().load(types::I128, flags, ptr, 0);
        let hi32 = self.bcx.ins().load(types::I32, flags, ptr, 16);
        let hi = self.bcx.ins().uextend(types::I128, hi32);
        CraneliftValue::I160(lo, hi)
    }

    /// Store a 160-bit (20-byte) value to memory.
    fn store_i160(&mut self, val: CraneliftValue, ptr: Value, flags: MemFlags) {
        let (lo, hi) = match val {
            CraneliftValue::I160(lo, hi) => (lo, hi),
            _ => panic!("store_i160: expected I160 value"),
        };
        self.bcx.ins().store(flags, lo, ptr, 0);
        let hi32 = self.bcx.ins().ireduce(types::I32, hi);
        self.bcx.ins().store(flags, hi32, ptr, 16);
    }

    /// Byte-swap a 160-bit (20-byte) value.
    ///
    /// Given I160(lo, hi) where lo = bytes[0..15] as i128 and hi = bytes[16..19] as i32 (in i128):
    ///   bswapped lo = bytes[19..4] reversed = bswap_hi32 in low bytes, bswap_lo >> 32 in high
    ///   bswapped hi = bytes[3..0] reversed  = low 4 bytes of (bswap_lo >> 96)
    fn bswap_i160(&mut self, val: CraneliftValue) -> CraneliftValue {
        let (lo, hi) = match val {
            CraneliftValue::I160(lo, hi) => (lo, hi),
            _ => panic!("bswap_i160: expected I160 value"),
        };
        let hi32 = self.bcx.ins().ireduce(types::I32, hi);
        let bswap_lo = self.bcx.ins().bswap(lo);
        let bswap_hi32 = self.bcx.ins().bswap(hi32);
        let bswap_hi32_ext = self.bcx.ins().uextend(types::I128, bswap_hi32);
        // new_lo: [bswap_hi32 in bytes 0-3] | [bswap_lo bytes 0-11 in bytes 4-15]
        let bswap_lo_shifted = self.bcx.ins().ishl_imm(bswap_lo, 32);
        let new_lo = self.bcx.ins().bor(bswap_hi32_ext, bswap_lo_shifted);
        // new_hi: lower 4 bytes of (bswap_lo >> 96), zero-extended to i128
        let bswap_lo_hi4 = self.bcx.ins().ushr_imm(bswap_lo, 96);
        let new_hi32 = self.bcx.ins().ireduce(types::I32, bswap_lo_hi4);
        let new_hi = self.bcx.ins().uextend(types::I128, new_hi32);
        CraneliftValue::I160(new_lo, new_hi)
    }
}

// ---------------------------------------------------------------------------
// Builder implementation
// ---------------------------------------------------------------------------

impl<'a> Builder for EvmCraneliftBuilder<'a> {
    fn create_block(&mut self, name: &str) -> Block {
        let block = self.bcx.create_block();
        if !name.is_empty() && self.comments.enabled() {
            self.comments.add_comment(block, name);
        }
        block
    }

    fn create_block_after(&mut self, after: Block, name: &str) -> Block {
        let block = self.create_block(name);
        self.bcx.insert_block_after(block, after);
        block
    }

    fn switch_to_block(&mut self, block: Block) {
        self.bcx.switch_to_block(block);
    }

    fn seal_block(&mut self, block: Block) {
        self.bcx.seal_block(block);
    }

    fn seal_all_blocks(&mut self) {
        self.bcx.seal_all_blocks();
    }

    fn set_current_block_cold(&mut self) {
        let block = self.bcx.current_block().unwrap();
        self.bcx.set_cold_block(block);
    }

    fn current_block(&mut self) -> Option<Block> {
        self.bcx.current_block()
    }

    fn block_addr(&mut self, _block: Block) -> Option<CraneliftValue> {
        None
    }

    fn add_comment_to_current_inst(&mut self, comment: &str) {
        let Some(block) = self.bcx.current_block() else { return };
        let Some(inst) = self.bcx.func.layout.last_inst(block) else { return };
        self.comments.add_comment(inst, comment);
    }

    fn fn_param(&mut self, index: usize) -> CraneliftValue {
        // Map logical param index to native block-param index.
        // I256    → 2 native i128 params (in outer functions built via build_function).
        // I256Sig → 4 native i64 params  (in inner IR-builtin functions; reconstruct via iconcat).
        let mut native_idx = 0usize;
        for (i, ty) in self.fn_param_types.clone().iter().enumerate() {
            if i == index {
                let params = self.bcx.block_params(self.entry_block).to_vec();
                return match ty {
                    CraneliftType::I256 => {
                        CraneliftValue::I256(params[native_idx], params[native_idx + 1])
                    }
                    CraneliftType::I256Sig => {
                        // 4 × i64: (lo_lo, lo_hi, hi_lo, hi_hi) → I256(i128 lo, i128 hi)
                        let lo_lo = params[native_idx];
                        let lo_hi = params[native_idx + 1];
                        let hi_lo = params[native_idx + 2];
                        let hi_hi = params[native_idx + 3];
                        let lo = self.bcx.ins().iconcat(lo_lo, lo_hi);
                        let hi = self.bcx.ins().iconcat(hi_lo, hi_hi);
                        CraneliftValue::I256(lo, hi)
                    }
                    CraneliftType::I160 => panic!("I160 fn params not supported"),
                    CraneliftType::Native(_) => CraneliftValue::Native(params[native_idx]),
                };
            }
            native_idx += match ty {
                CraneliftType::I256 => 2,
                CraneliftType::I256Sig => 4,
                _ => 1,
            };
        }
        panic!("fn_param index {index} out of bounds (len={})", self.fn_param_types.len())
    }

    fn num_fn_params(&self) -> usize {
        self.fn_param_types.len()
    }

    fn bool_const(&mut self, value: bool) -> CraneliftValue {
        CraneliftValue::Native(self.bcx.ins().iconst(types::I8, value as i64))
    }

    fn iconst(&mut self, ty: CraneliftType, value: i64) -> CraneliftValue {
        match ty {
            CraneliftType::I256 | CraneliftType::I256Sig => {
                self.build_iconst_256(U256::from(value as u64))
            }
            CraneliftType::I160 => panic!("iconst not supported for I160"),
            CraneliftType::Native(t) => {
                CraneliftValue::Native(self.bcx.ins().iconst(t, value))
            }
        }
    }

    fn uconst(&mut self, ty: CraneliftType, value: u64) -> CraneliftValue {
        self.iconst(ty, value as i64)
    }

    fn iconst_256(&mut self, value: U256) -> CraneliftValue {
        self.build_iconst_256(value)
    }

    fn str_const(&mut self, value: &str) -> CraneliftValue {
        let mut data = DataDescription::new();
        data.define(value.as_bytes().into());
        let msg_id = self.module.get_mut().declare_anonymous_data(false, false).unwrap();
        let _ = self.module.get_mut().define_data(msg_id, &data);
        let local_msg_id = self.module.get().declare_data_in_func(msg_id, self.bcx.func);
        if self.comments.enabled() {
            self.comments.add_comment(local_msg_id, value);
        }
        CraneliftValue::Native(self.bcx.ins().global_value(self.ptr_type, local_msg_id))
    }

    fn nullptr(&mut self) -> CraneliftValue {
        CraneliftValue::Native(self.bcx.ins().iconst(self.ptr_type, 0))
    }

    fn new_stack_slot_raw(&mut self, ty: CraneliftType, name: &str) -> StackSlot {
        let _ = name;
        self.bcx.create_sized_stack_slot(StackSlotData {
            kind: StackSlotKind::ExplicitSlot,
            size: ty.byte_size(),
            align_shift: 1,
        })
    }

    fn stack_load(&mut self, ty: CraneliftType, slot: StackSlot, name: &str) -> CraneliftValue {
        let _ = name;
        match ty {
            CraneliftType::I256 | CraneliftType::I256Sig => {
                let lo = self.bcx.ins().stack_load(types::I128, slot, 0);
                let hi = self.bcx.ins().stack_load(types::I128, slot, 16);
                CraneliftValue::I256(lo, hi)
            }
            CraneliftType::I160 => {
                let lo = self.bcx.ins().stack_load(types::I128, slot, 0);
                let hi32 = self.bcx.ins().stack_load(types::I32, slot, 16);
                let hi = self.bcx.ins().uextend(types::I128, hi32);
                CraneliftValue::I160(lo, hi)
            }
            CraneliftType::Native(t) => {
                CraneliftValue::Native(self.bcx.ins().stack_load(t, slot, 0))
            }
        }
    }

    fn stack_store(&mut self, value: CraneliftValue, slot: StackSlot) {
        match value {
            CraneliftValue::I256(lo, hi) => {
                self.bcx.ins().stack_store(lo, slot, 0);
                self.bcx.ins().stack_store(hi, slot, 16);
            }
            CraneliftValue::I160(lo, hi) => {
                self.bcx.ins().stack_store(lo, slot, 0);
                let hi32 = self.bcx.ins().ireduce(types::I32, hi);
                self.bcx.ins().stack_store(hi32, slot, 16);
            }
            CraneliftValue::Native(v) => {
                self.bcx.ins().stack_store(v, slot, 0);
            }
        }
    }

    fn stack_addr(&mut self, ty: CraneliftType, slot: StackSlot) -> CraneliftValue {
        CraneliftValue::Native(self.bcx.ins().stack_addr(ty.native(), slot, 0))
    }

    fn load(&mut self, ty: CraneliftType, ptr: CraneliftValue, name: &str) -> CraneliftValue {
        let _ = name;
        let p = ptr.native();
        match ty {
            CraneliftType::I256 | CraneliftType::I256Sig => self.load_i256(p, MemFlags::trusted()),
            CraneliftType::I160 => self.load_i160(p, MemFlags::trusted()),
            CraneliftType::Native(t) => {
                CraneliftValue::Native(self.bcx.ins().load(t, MemFlags::trusted(), p, 0))
            }
        }
    }

    fn load_unaligned(
        &mut self,
        ty: CraneliftType,
        ptr: CraneliftValue,
        name: &str,
    ) -> CraneliftValue {
        let _ = name;
        let p = ptr.native();
        match ty {
            CraneliftType::I256 | CraneliftType::I256Sig => {
                self.load_i256(p, MemFlags::new().with_notrap())
            }
            CraneliftType::I160 => self.load_i160(p, MemFlags::new().with_notrap()),
            CraneliftType::Native(t) => {
                CraneliftValue::Native(
                    self.bcx.ins().load(t, MemFlags::new().with_notrap(), p, 0),
                )
            }
        }
    }

    fn store(&mut self, value: CraneliftValue, ptr: CraneliftValue) {
        let p = ptr.native();
        match value {
            CraneliftValue::I256(..) => self.store_i256(value, p, MemFlags::trusted()),
            CraneliftValue::I160(..) => self.store_i160(value, p, MemFlags::trusted()),
            CraneliftValue::Native(v) => {
                self.bcx.ins().store(MemFlags::trusted(), v, p, 0);
            }
        }
    }

    fn store_unaligned(&mut self, value: CraneliftValue, ptr: CraneliftValue) {
        let p = ptr.native();
        match value {
            CraneliftValue::I256(..) => self.store_i256(value, p, MemFlags::new().with_notrap()),
            CraneliftValue::I160(..) => self.store_i160(value, p, MemFlags::new().with_notrap()),
            CraneliftValue::Native(v) => {
                self.bcx.ins().store(MemFlags::new().with_notrap(), v, p, 0);
            }
        }
    }

    fn nop(&mut self) {
        self.bcx.ins().nop();
    }

    fn ret(&mut self, values: &[CraneliftValue]) {
        if let Some(sret_ptr) = self.sret_ptr {
            // Inside an sret inner function: write the I256 result to the output pointer
            // instead of returning it via registers.
            for v in values {
                match v {
                    CraneliftValue::I256(lo, hi) => {
                        self.bcx.ins().store(MemFlags::trusted(), *lo, sret_ptr, 0);
                        self.bcx.ins().store(MemFlags::trusted(), *hi, sret_ptr, 16);
                    }
                    CraneliftValue::Native(n) => {
                        // Native return in an sret function: shouldn't normally happen.
                        // Emit as a regular return value.
                        self.bcx.ins().return_(&[*n]);
                        return;
                    }
                    CraneliftValue::I160(..) => panic!("ret sret: I160 not supported"),
                }
            }
            self.bcx.ins().return_(&[]);
        } else {
            // Normal return: native values only (outer EVM function returns i8 or nothing).
            let mut native: Vec<Value> = Vec::with_capacity(values.len());
            for v in values {
                match v {
                    CraneliftValue::Native(n) => native.push(*n),
                    CraneliftValue::I256(..) => {
                        panic!("ret: I256 in non-sret function (outer function should not return I256)")
                    }
                    CraneliftValue::I160(..) => panic!("ret: I160 not supported"),
                }
            }
            self.bcx.ins().return_(&native);
        }
    }

    fn icmp(
        &mut self,
        cond: revmc_backend::IntCC,
        lhs: CraneliftValue,
        rhs: CraneliftValue,
    ) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => {
                self.icmp_i256(cond, lhs, rhs)
            }
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().icmp(convert_intcc(cond), l, r))
            }
            _ => panic!("icmp: mismatched value types"),
        }
    }

    fn icmp_imm(
        &mut self,
        cond: revmc_backend::IntCC,
        lhs: CraneliftValue,
        rhs: i64,
    ) -> CraneliftValue {
        match lhs {
            CraneliftValue::I256(..) => self.icmp_imm_i256(cond, lhs, rhs),
            CraneliftValue::I160(..) => panic!("icmp_imm not supported for I160"),
            CraneliftValue::Native(v) => {
                CraneliftValue::Native(self.bcx.ins().icmp_imm(convert_intcc(cond), v, rhs))
            }
        }
    }

    fn is_null(&mut self, ptr: CraneliftValue) -> CraneliftValue {
        CraneliftValue::Native(self.bcx.ins().icmp_imm(IntCC::Equal, ptr.native(), 0))
    }

    fn is_not_null(&mut self, ptr: CraneliftValue) -> CraneliftValue {
        CraneliftValue::Native(self.bcx.ins().icmp_imm(IntCC::NotEqual, ptr.native(), 0))
    }

    fn br(&mut self, dest: Block) {
        self.bcx.ins().jump(dest, &[]);
    }

    fn brif(&mut self, cond: CraneliftValue, then_block: Block, else_block: Block) {
        self.bcx.ins().brif(cond.native(), then_block, &[], else_block, &[]);
    }

    fn switch(
        &mut self,
        index: CraneliftValue,
        default: Block,
        targets: &[(u64, Block)],
        default_is_cold: bool,
    ) {
        let _ = default_is_cold;
        // Cranelift Switch requires a native integer; reduce I256 to i64 (PC values are small).
        let idx = match index {
            CraneliftValue::Native(v) => v,
            CraneliftValue::I256(lo, _hi) => self.bcx.ins().ireduce(types::I64, lo),
            CraneliftValue::I160(..) => panic!("switch: I160 not supported"),
        };
        let mut switch = cranelift::frontend::Switch::new();
        for (value, block) in targets {
            switch.set_entry(*value as u128, *block);
        }
        switch.emit(&mut self.bcx, idx, default)
    }

    fn br_indirect(&mut self, _address: CraneliftValue, _destinations: &[Block]) {
        unimplemented!()
    }

    fn phi(
        &mut self,
        ty: CraneliftType,
        incoming: &[(CraneliftValue, Block)],
    ) -> CraneliftValue {
        let current = self.current_block().unwrap();
        match ty {
            CraneliftType::I256 | CraneliftType::I256Sig => {
                let lo_param = self.bcx.append_block_param(current, types::I128);
                let hi_param = self.bcx.append_block_param(current, types::I128);
                for &(value, pred_block) in incoming {
                    let (lo, hi) = value.i256();
                    // Patch the predecessor's existing terminator (jump) in place so it
                    // passes phi values as block arguments.  switch_to_block() would panic
                    // on a filled block, so we use a raw-pointer split to borrow the two
                    // disjoint dfg fields (insts + value_lists) simultaneously.
                    let last_inst = self.bcx.func.layout.last_inst(pred_block).unwrap();
                    // SAFETY: insts and value_lists are distinct, non-overlapping fields of
                    // DataFlowGraph; we hold &mut Function so no other concurrent access.
                    let (insts, pool) = unsafe {
                        let ptr = &mut self.bcx.func.dfg
                            as *mut cranelift::codegen::ir::DataFlowGraph;
                        (&mut (*ptr).insts, &mut (*ptr).value_lists)
                    };
                    match &mut insts[last_inst] {
                        cranelift::codegen::ir::InstructionData::Jump { destination, .. } => {
                            destination.append_argument(lo, pool);
                            destination.append_argument(hi, pool);
                        }
                        cranelift::codegen::ir::InstructionData::Brif { blocks, .. } => {
                            let bc = if blocks[0].block(&*pool) == current {
                                &mut blocks[0]
                            } else {
                                &mut blocks[1]
                            };
                            bc.append_argument(lo, pool);
                            bc.append_argument(hi, pool);
                        }
                        _ => panic!("phi/I256: predecessor block does not end with a jump or brif"),
                    }
                }
                CraneliftValue::I256(lo_param, hi_param)
            }
            CraneliftType::I160 => panic!("phi not supported for I160"),
            CraneliftType::Native(t) => {
                let param = self.bcx.append_block_param(current, t);
                for &(value, pred_block) in incoming {
                    let v = value.native();
                    let last_inst = self.bcx.func.layout.last_inst(pred_block).unwrap();
                    let (insts, pool) = unsafe {
                        let ptr = &mut self.bcx.func.dfg
                            as *mut cranelift::codegen::ir::DataFlowGraph;
                        (&mut (*ptr).insts, &mut (*ptr).value_lists)
                    };
                    match &mut insts[last_inst] {
                        cranelift::codegen::ir::InstructionData::Jump { destination, .. } => {
                            destination.append_argument(v, pool);
                        }
                        cranelift::codegen::ir::InstructionData::Brif { blocks, .. } => {
                            let t0 = blocks[0].block(&*pool);
                            let t1 = blocks[1].block(&*pool);
                            let bc = if t0 == current {
                                &mut blocks[0]
                            } else if t1 == current {
                                &mut blocks[1]
                            } else {
                                panic!(
                                    "phi/Native: pred {pred_block:?} ends with brif ({t0:?}, {t1:?}) neither match current {current:?}; inst={last_inst:?} v={v:?}"
                                );
                            };
                            bc.append_argument(v, pool);
                        }
                        _ => panic!("phi/Native: predecessor block does not end with a jump or brif"),
                    }
                }
                CraneliftValue::Native(param)
            }
        }
    }

    fn select(
        &mut self,
        cond: CraneliftValue,
        then_value: CraneliftValue,
        else_value: CraneliftValue,
    ) -> CraneliftValue {
        let c = cond.native();
        match (then_value, else_value) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => {
                self.select_i256(c, then_value, else_value)
            }
            (CraneliftValue::Native(t), CraneliftValue::Native(e)) => {
                CraneliftValue::Native(self.bcx.ins().select(c, t, e))
            }
            _ => panic!("select: mismatched value types"),
        }
    }

    fn lazy_select(
        &mut self,
        cond: CraneliftValue,
        ty: CraneliftType,
        then_value: impl FnOnce(&mut Self) -> CraneliftValue,
        else_value: impl FnOnce(&mut Self) -> CraneliftValue,
    ) -> CraneliftValue {
        let then_block = if let Some(current) = self.current_block() {
            self.create_block_after(current, "then")
        } else {
            self.create_block("then")
        };
        let else_block = self.create_block_after(then_block, "else");
        let done_block = self.create_block_after(else_block, "contd");

        self.brif(cond, then_block, else_block);

        match ty {
            CraneliftType::I256 | CraneliftType::I256Sig => {
                let lo_param = self.bcx.append_block_param(done_block, types::I128);
                let hi_param = self.bcx.append_block_param(done_block, types::I128);

                self.seal_block(then_block);
                self.switch_to_block(then_block);
                let tv = then_value(self);
                let (tlo, thi) = tv.i256();
                self.bcx.ins().jump(done_block, &[tlo, thi]);

                self.seal_block(else_block);
                self.switch_to_block(else_block);
                let ev = else_value(self);
                let (elo, ehi) = ev.i256();
                self.bcx.ins().jump(done_block, &[elo, ehi]);

                self.seal_block(done_block);
                self.switch_to_block(done_block);
                CraneliftValue::I256(lo_param, hi_param)
            }
            CraneliftType::I160 => panic!("lazy_select not supported for I160"),
            CraneliftType::Native(t) => {
                let done_value = self.bcx.append_block_param(done_block, t);

                self.seal_block(then_block);
                self.switch_to_block(then_block);
                let tv = then_value(self);
                self.bcx.ins().jump(done_block, &[tv.native()]);

                self.seal_block(else_block);
                self.switch_to_block(else_block);
                let ev = else_value(self);
                self.bcx.ins().jump(done_block, &[ev.native()]);

                self.seal_block(done_block);
                self.switch_to_block(done_block);
                CraneliftValue::Native(done_value)
            }
        }
    }

    // ------------------------------------------------------------------
    // Arithmetic
    // ------------------------------------------------------------------

    fn iadd(&mut self, lhs: CraneliftValue, rhs: CraneliftValue) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => self.add_i256(lhs, rhs),
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().iadd(l, r))
            }
            _ => panic!("iadd: mismatched types"),
        }
    }

    fn isub(&mut self, lhs: CraneliftValue, rhs: CraneliftValue) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => self.sub_i256(lhs, rhs),
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().isub(l, r))
            }
            _ => panic!("isub: mismatched types"),
        }
    }

    fn imul(&mut self, lhs: CraneliftValue, rhs: CraneliftValue) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => self.mul_i256(lhs, rhs),
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().imul(l, r))
            }
            _ => panic!("imul: mismatched types"),
        }
    }

    fn udiv(&mut self, lhs: CraneliftValue, rhs: CraneliftValue) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => self.divrem_i256(
                lhs,
                rhs,
                "revmc_i256_udiv",
                revmc_i256_udiv as *const () as usize,
            ),
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().udiv(l, r))
            }
            _ => panic!("udiv: mismatched types"),
        }
    }

    fn sdiv(&mut self, lhs: CraneliftValue, rhs: CraneliftValue) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => self.divrem_i256(
                lhs,
                rhs,
                "revmc_i256_sdiv",
                revmc_i256_sdiv as *const () as usize,
            ),
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().sdiv(l, r))
            }
            _ => panic!("sdiv: mismatched types"),
        }
    }

    fn urem(&mut self, lhs: CraneliftValue, rhs: CraneliftValue) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => self.divrem_i256(
                lhs,
                rhs,
                "revmc_i256_urem",
                revmc_i256_urem as *const () as usize,
            ),
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().urem(l, r))
            }
            _ => panic!("urem: mismatched types"),
        }
    }

    fn srem(&mut self, lhs: CraneliftValue, rhs: CraneliftValue) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => self.divrem_i256(
                lhs,
                rhs,
                "revmc_i256_srem",
                revmc_i256_srem as *const () as usize,
            ),
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().srem(l, r))
            }
            _ => panic!("srem: mismatched types"),
        }
    }

    fn iadd_imm(&mut self, lhs: CraneliftValue, rhs: i64) -> CraneliftValue {
        match lhs {
            CraneliftValue::I256(..) => {
                let rhs_v = self.build_iconst_256(U256::from(rhs as u64));
                self.add_i256(lhs, rhs_v)
            }
            CraneliftValue::I160(..) => panic!("iadd_imm not supported for I160"),
            CraneliftValue::Native(v) => {
                CraneliftValue::Native(self.bcx.ins().iadd_imm(v, rhs))
            }
        }
    }

    fn isub_imm(&mut self, lhs: CraneliftValue, rhs: i64) -> CraneliftValue {
        match lhs {
            CraneliftValue::I256(..) => {
                // For I256, adding the negated value is wrong (sign doesn't extend to 256 bits).
                // e.g. isub_imm(x, 1) via iadd_imm(x, -1) would add 2^64-1 instead of -1.
                // Use sub_i256 with the positive value instead.
                let rhs_v = self.build_iconst_256(U256::from(rhs as u64));
                self.sub_i256(lhs, rhs_v)
            }
            _ => self.iadd_imm(lhs, -rhs),
        }
    }

    fn imul_imm(&mut self, lhs: CraneliftValue, rhs: i64) -> CraneliftValue {
        match lhs {
            CraneliftValue::I256(..) => {
                let rhs_v = self.build_iconst_256(U256::from(rhs as u64));
                self.mul_i256(lhs, rhs_v)
            }
            CraneliftValue::I160(..) => panic!("imul_imm not supported for I160"),
            CraneliftValue::Native(v) => {
                CraneliftValue::Native(self.bcx.ins().imul_imm(v, rhs))
            }
        }
    }

    fn uadd_overflow(
        &mut self,
        lhs: CraneliftValue,
        rhs: CraneliftValue,
    ) -> (CraneliftValue, CraneliftValue) {
        match (lhs, rhs) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => {
                let (a_lo, a_hi) = lhs.i256();
                let (b_lo, b_hi) = rhs.i256();
                let (sum_lo, carry_lo) = self.bcx.ins().uadd_overflow(a_lo, b_lo);
                let carry_lo128 = self.bcx.ins().uextend(types::I128, carry_lo);
                let (sum_hi_tmp, carry_hi1) = self.bcx.ins().uadd_overflow(a_hi, b_hi);
                let (sum_hi, carry_hi2) =
                    self.bcx.ins().uadd_overflow(sum_hi_tmp, carry_lo128);
                let overflow = self.bcx.ins().bor(carry_hi1, carry_hi2);
                (
                    CraneliftValue::I256(sum_lo, sum_hi),
                    CraneliftValue::Native(overflow),
                )
            }
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                let (s, o) = self.bcx.ins().uadd_overflow(l, r);
                (CraneliftValue::Native(s), CraneliftValue::Native(o))
            }
            _ => panic!("uadd_overflow: mismatched types"),
        }
    }

    fn usub_overflow(
        &mut self,
        lhs: CraneliftValue,
        rhs: CraneliftValue,
    ) -> (CraneliftValue, CraneliftValue) {
        match (lhs, rhs) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => {
                let (a_lo, a_hi) = lhs.i256();
                let (b_lo, b_hi) = rhs.i256();
                let (diff_lo, borrow_lo) = self.bcx.ins().usub_overflow(a_lo, b_lo);
                let borrow_lo128 = self.bcx.ins().uextend(types::I128, borrow_lo);
                let (diff_hi_tmp, borrow_hi1) = self.bcx.ins().usub_overflow(a_hi, b_hi);
                let (diff_hi, borrow_hi2) =
                    self.bcx.ins().usub_overflow(diff_hi_tmp, borrow_lo128);
                let overflow = self.bcx.ins().bor(borrow_hi1, borrow_hi2);
                (
                    CraneliftValue::I256(diff_lo, diff_hi),
                    CraneliftValue::Native(overflow),
                )
            }
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                let (s, o) = self.bcx.ins().usub_overflow(l, r);
                (CraneliftValue::Native(s), CraneliftValue::Native(o))
            }
            _ => panic!("usub_overflow: mismatched types"),
        }
    }

    fn uadd_sat(&mut self, lhs: CraneliftValue, rhs: CraneliftValue) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => {
                let (sum, overflow) = self.uadd_overflow(lhs, rhs);
                let max = self.build_iconst_256(U256::MAX);
                let ov = overflow.native();
                self.select_i256(ov, max, sum)
            }
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().uadd_sat(l, r))
            }
            _ => panic!("uadd_sat: mismatched types"),
        }
    }

    fn umax(&mut self, lhs: CraneliftValue, rhs: CraneliftValue) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => {
                let cmp = self.icmp_i256(revmc_backend::IntCC::UnsignedGreaterThanOrEqual, lhs, rhs);
                let c = cmp.native();
                self.select_i256(c, lhs, rhs)
            }
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().umax(l, r))
            }
            _ => panic!("umax: mismatched types"),
        }
    }

    fn umin(&mut self, lhs: CraneliftValue, rhs: CraneliftValue) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => {
                let cmp = self.icmp_i256(revmc_backend::IntCC::UnsignedLessThanOrEqual, lhs, rhs);
                let c = cmp.native();
                self.select_i256(c, lhs, rhs)
            }
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().umin(l, r))
            }
            _ => panic!("umin: mismatched types"),
        }
    }

    fn bswap(&mut self, value: CraneliftValue) -> CraneliftValue {
        match value {
            CraneliftValue::I256(..) => self.bswap_i256(value),
            CraneliftValue::I160(..) => self.bswap_i160(value),
            CraneliftValue::Native(v) => CraneliftValue::Native(self.bcx.ins().bswap(v)),
        }
    }

    fn bitor(&mut self, lhs: CraneliftValue, rhs: CraneliftValue) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(alo, ahi), CraneliftValue::I256(blo, bhi)) => {
                CraneliftValue::I256(
                    self.bcx.ins().bor(alo, blo),
                    self.bcx.ins().bor(ahi, bhi),
                )
            }
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().bor(l, r))
            }
            _ => panic!("bitor: mismatched types"),
        }
    }

    fn bitand(&mut self, lhs: CraneliftValue, rhs: CraneliftValue) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(alo, ahi), CraneliftValue::I256(blo, bhi)) => {
                CraneliftValue::I256(
                    self.bcx.ins().band(alo, blo),
                    self.bcx.ins().band(ahi, bhi),
                )
            }
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().band(l, r))
            }
            _ => panic!("bitand: mismatched types"),
        }
    }

    fn bitxor(&mut self, lhs: CraneliftValue, rhs: CraneliftValue) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(alo, ahi), CraneliftValue::I256(blo, bhi)) => {
                CraneliftValue::I256(
                    self.bcx.ins().bxor(alo, blo),
                    self.bcx.ins().bxor(ahi, bhi),
                )
            }
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().bxor(l, r))
            }
            _ => panic!("bitxor: mismatched types"),
        }
    }

    fn bitnot(&mut self, value: CraneliftValue) -> CraneliftValue {
        match value {
            CraneliftValue::I256(lo, hi) => CraneliftValue::I256(
                self.bcx.ins().bnot(lo),
                self.bcx.ins().bnot(hi),
            ),
            CraneliftValue::I160(..) => panic!("bitnot not supported for I160"),
            CraneliftValue::Native(v) => CraneliftValue::Native(self.bcx.ins().bnot(v)),
        }
    }

    fn clz(&mut self, value: CraneliftValue) -> CraneliftValue {
        match value {
            CraneliftValue::I256(..) => self.clz_i256(value),
            CraneliftValue::I160(..) => panic!("clz not supported for I160"),
            CraneliftValue::Native(v) => CraneliftValue::Native(self.bcx.ins().clz(v)),
        }
    }

    fn bitor_imm(&mut self, lhs: CraneliftValue, rhs: i64) -> CraneliftValue {
        match lhs {
            CraneliftValue::I256(..) => {
                let rhs_v = self.build_iconst_256(U256::from(rhs as u64));
                self.bitor(lhs, rhs_v)
            }
            CraneliftValue::I160(..) => panic!("bitor_imm not supported for I160"),
            CraneliftValue::Native(v) => {
                CraneliftValue::Native(self.bcx.ins().bor_imm(v, rhs))
            }
        }
    }

    fn bitand_imm(&mut self, lhs: CraneliftValue, rhs: i64) -> CraneliftValue {
        match lhs {
            CraneliftValue::I256(..) => {
                let rhs_v = self.build_iconst_256(U256::from(rhs as u64));
                self.bitand(lhs, rhs_v)
            }
            CraneliftValue::I160(..) => panic!("bitand_imm not supported for I160"),
            CraneliftValue::Native(v) => {
                CraneliftValue::Native(self.bcx.ins().band_imm(v, rhs))
            }
        }
    }

    fn bitxor_imm(&mut self, lhs: CraneliftValue, rhs: i64) -> CraneliftValue {
        match lhs {
            CraneliftValue::I256(..) => {
                let rhs_v = self.build_iconst_256(U256::from(rhs as u64));
                self.bitxor(lhs, rhs_v)
            }
            CraneliftValue::I160(..) => panic!("bitxor_imm not supported for I160"),
            CraneliftValue::Native(v) => {
                CraneliftValue::Native(self.bcx.ins().bxor_imm(v, rhs))
            }
        }
    }

    fn ishl(&mut self, lhs: CraneliftValue, rhs: CraneliftValue) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => self.shl_i256(lhs, rhs),
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().ishl(l, r))
            }
            _ => panic!("ishl: mismatched types"),
        }
    }

    fn ushr(&mut self, lhs: CraneliftValue, rhs: CraneliftValue) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => self.ushr_i256(lhs, rhs),
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().ushr(l, r))
            }
            _ => panic!("ushr: mismatched types"),
        }
    }

    fn sshr(&mut self, lhs: CraneliftValue, rhs: CraneliftValue) -> CraneliftValue {
        match (lhs, rhs) {
            (CraneliftValue::I256(..), CraneliftValue::I256(..)) => self.sshr_i256(lhs, rhs),
            (CraneliftValue::Native(l), CraneliftValue::Native(r)) => {
                CraneliftValue::Native(self.bcx.ins().sshr(l, r))
            }
            _ => panic!("sshr: mismatched types"),
        }
    }

    fn zext(&mut self, ty: CraneliftType, value: CraneliftValue) -> CraneliftValue {
        match ty {
            CraneliftType::I256 | CraneliftType::I256Sig => {
                // Extend a native or I160 value to I256 by zero-extending.
                let zero128 = self.zero128();
                match value {
                    CraneliftValue::I160(lo, hi) => {
                        // I160 → I256: lo stays, hi is already zero-extended (upper 96 bits = 0).
                        let _ = zero128;
                        CraneliftValue::I256(lo, hi)
                    }
                    CraneliftValue::Native(v) => {
                        let vty = self.bcx.func.dfg.value_type(v);
                        let lo = if vty == types::I128 {
                            v
                        } else {
                            self.bcx.ins().uextend(types::I128, v)
                        };
                        CraneliftValue::I256(lo, zero128)
                    }
                    CraneliftValue::I256(lo, _hi) => CraneliftValue::I256(lo, zero128),
                }
            }
            CraneliftType::I160 => {
                // Extend a native value to I160.
                let lo = match value {
                    CraneliftValue::Native(v) => {
                        let vty = self.bcx.func.dfg.value_type(v);
                        if vty == types::I128 {
                            v
                        } else {
                            self.bcx.ins().uextend(types::I128, v)
                        }
                    }
                    CraneliftValue::I160(lo, _) => lo,
                    CraneliftValue::I256(lo, _) => lo,
                };
                let zero128 = self.zero128();
                CraneliftValue::I160(lo, zero128)
            }
            CraneliftType::Native(t) => {
                CraneliftValue::Native(self.bcx.ins().uextend(t, value.native()))
            }
        }
    }

    fn sext(&mut self, ty: CraneliftType, value: CraneliftValue) -> CraneliftValue {
        match ty {
            CraneliftType::I256 | CraneliftType::I256Sig => {
                let lo = match value {
                    CraneliftValue::Native(v) => {
                        let vty = self.bcx.func.dfg.value_type(v);
                        if vty == types::I128 {
                            v
                        } else {
                            self.bcx.ins().sextend(types::I128, v)
                        }
                    }
                    CraneliftValue::I256(lo, _) => lo,
                    CraneliftValue::I160(lo, _) => lo,
                };
                // Sign fill for hi: broadcast sign bit of lo across all 128 bits.
                let hi = self.bcx.ins().sshr_imm(lo, 127);
                CraneliftValue::I256(lo, hi)
            }
            CraneliftType::I160 => panic!("sext not supported for I160 target"),
            CraneliftType::Native(t) => {
                CraneliftValue::Native(self.bcx.ins().sextend(t, value.native()))
            }
        }
    }

    fn ireduce(&mut self, to: CraneliftType, value: CraneliftValue) -> CraneliftValue {
        let to_native = to.native(); // ireduce always reduces to a native type
        match value {
            CraneliftValue::I256(lo, _hi) | CraneliftValue::I160(lo, _hi) => {
                // Truncate: take the lo half and reduce further if needed.
                if to_native == types::I128 {
                    CraneliftValue::Native(lo)
                } else {
                    CraneliftValue::Native(self.bcx.ins().ireduce(to_native, lo))
                }
            }
            CraneliftValue::Native(v) => {
                CraneliftValue::Native(self.bcx.ins().ireduce(to_native, v))
            }
        }
    }

    fn inttoptr(&mut self, value: CraneliftValue, _ty: CraneliftType) -> CraneliftValue {
        value
    }

    fn gep(
        &mut self,
        ty: CraneliftType,
        ptr: CraneliftValue,
        indexes: &[CraneliftValue],
        name: &str,
    ) -> CraneliftValue {
        let _ = name;
        let stride = ty.byte_size() as i64;
        let idx = indexes.first().unwrap().native();
        let offset = self.bcx.ins().imul_imm(idx, stride);
        CraneliftValue::Native(self.bcx.ins().iadd(ptr.native(), offset))
    }

    fn tail_call(
        &mut self,
        function: FuncRef,
        args: &[CraneliftValue],
        tail_call: TailCallKind,
    ) -> Option<CraneliftValue> {
        if tail_call != TailCallKind::None {
            todo!("tail calls not yet supported in Cranelift backend");
        }
        // I256 values are passed as 4 × i64 (lo_lo, lo_hi, hi_lo, hi_hi) to match
        // the ABI used in get_or_build_function (Cranelift x64 rejects i128 in sigs).
        let mut native_args: Vec<Value> = Vec::with_capacity(args.len() * 4);
        for arg in args {
            match arg {
                CraneliftValue::Native(v) => native_args.push(*v),
                CraneliftValue::I256(lo, hi) => {
                    let (lo_lo, lo_hi) = self.bcx.ins().isplit(*lo);
                    let (hi_lo, hi_hi) = self.bcx.ins().isplit(*hi);
                    native_args.push(lo_lo);
                    native_args.push(lo_hi);
                    native_args.push(hi_lo);
                    native_args.push(hi_hi);
                }
                CraneliftValue::I160(..) => panic!("tail_call: I160 not supported"),
            }
        }

        // sret functions: allocate a 32-byte stack slot, pass its address as the
        // last arg, call the function, then load the I256 result from the slot.
        if self.sret_funcs.contains(&function) {
            let slot = self.bcx.create_sized_stack_slot(StackSlotData {
                kind: StackSlotKind::ExplicitSlot,
                size: 32,
                align_shift: 4,
            });
            let out_ptr = self.bcx.ins().stack_addr(self.ptr_type, slot, 0);
            native_args.push(out_ptr);
            self.bcx.ins().call(function, &native_args);
            let lo = self.bcx.ins().load(types::I128, MemFlags::trusted(), out_ptr, 0);
            let hi = self.bcx.ins().load(types::I128, MemFlags::trusted(), out_ptr, 16);
            return Some(CraneliftValue::I256(lo, hi));
        }

        let ins = self.bcx.ins().call(function, &native_args);
        let results = self.bcx.inst_results(ins).to_vec();
        match results.len() {
            0 => None,
            1 => Some(CraneliftValue::Native(results[0])),
            n => panic!("tail_call: unexpected {n} return values"),
        }
    }

    fn is_compile_time_known(&mut self, _value: CraneliftValue) -> Option<CraneliftValue> {
        None
    }

    fn memcpy(&mut self, dst: CraneliftValue, src: CraneliftValue, len: CraneliftValue) {
        let config = self.module.get().target_config();
        self.bcx.call_memcpy(config, dst.native(), src.native(), len.native())
    }

    fn unreachable(&mut self) {
        // TrapCode::user(0) would be None (NonZeroU8 can't be 0); use 1.
        self.bcx.ins().trap(TrapCode::user(1).unwrap());
    }

    fn get_or_build_function(
        &mut self,
        name: &str,
        params: &[CraneliftType],
        ret: Option<CraneliftType>,
        linkage: revmc_backend::Linkage,
        build: impl FnOnce(&mut Self),
    ) -> FuncRef {
        if let Some(f) = self.get_function(name) {
            return f;
        }

        // Cranelift's x64 ABI does not support i128 or 4×i64 multi-value returns.
        // For I256 return values we use a struct-return (sret) pointer: the function
        // takes void return + an extra *mut u256 param at the end, and writes the
        // result there.  I256 params are still 4×i64 (lo_lo, lo_hi, hi_lo, hi_hi).
        let has_sret = matches!(ret, Some(CraneliftType::I256 | CraneliftType::I256Sig));
        let ptr_type = self.ptr_type;
        let mut sig = self.module.get().make_signature();
        if let Some(ret_ty) = ret {
            if !has_sret {
                match ret_ty {
                    CraneliftType::I160 => {
                        panic!("get_or_build_function: I160 return not supported")
                    }
                    CraneliftType::Native(t) => sig.returns.push(AbiParam::new(t)),
                    CraneliftType::I256 | CraneliftType::I256Sig => unreachable!(),
                }
            }
            // I256 return: no entry in sig.returns; sret ptr is appended to params below.
        }
        // Map each logical param type to the I256Sig variant so fn_param() knows
        // to use 4×i64 reconstruction for I256 params in this inner function.
        let inner_param_types: Vec<CraneliftType> = params
            .iter()
            .map(|t| match t {
                CraneliftType::I256 => CraneliftType::I256Sig,
                other => *other,
            })
            .collect();
        for param in &inner_param_types {
            match param {
                CraneliftType::I256Sig => {
                    for _ in 0..4 {
                        sig.params.push(AbiParam::new(types::I64));
                    }
                }
                CraneliftType::I256 => unreachable!("mapped above"),
                CraneliftType::I160 => panic!("get_or_build_function: I160 param not supported"),
                CraneliftType::Native(t) => sig.params.push(AbiParam::new(*t)),
            }
        }
        if has_sret {
            // Extra hidden parameter: pointer to the 32-byte output slot.
            sig.params.push(AbiParam::new(ptr_type));
        }

        let id =
            self.module.get_mut().declare_function(name, convert_linkage(linkage), &sig).unwrap();

        let mut func = Function::new();
        func.signature = sig;
        let mut builder_ctx = FunctionBuilderContext::new();
        let new_bcx = FunctionBuilder::new(&mut func, &mut builder_ctx);
        // SAFETY: lifetime extension to tie the FunctionBuilder to 'a.
        let new_bcx =
            unsafe { std::mem::transmute::<FunctionBuilder<'_>, FunctionBuilder<'a>>(new_bcx) };
        let old_bcx = std::mem::replace(&mut self.bcx, std::mem::ManuallyDrop::new(new_bcx));

        // Save and replace fn_param_types with the I256Sig-mapped types so that
        // fn_param() inside build() reconstructs I256 from 4×i64 correctly.
        let old_fn_param_types =
            std::mem::replace(&mut self.fn_param_types, inner_param_types);
        let old_entry_block = self.entry_block;
        let old_sret_ptr = self.sret_ptr.take();

        let entry = self.bcx.create_block();
        self.entry_block = entry;
        self.bcx.append_block_params_for_function_params(entry);
        self.bcx.switch_to_block(entry);

        // If sret, the last block param is the output pointer.
        if has_sret {
            let all_params = self.bcx.block_params(entry).to_vec();
            self.sret_ptr = Some(*all_params.last().unwrap());
        }

        build(self);

        // Finalize the inner function's builder before restoring.
        // finalize() takes self by value; use ManuallyDrop to take ownership safely.
        let inner_bcx = std::mem::replace(&mut self.bcx, old_bcx);
        let mut inner = std::mem::ManuallyDrop::into_inner(inner_bcx);
        inner.seal_all_blocks();
        inner.finalize();
        // The FunctionBuilder borrow on `func` is now released; compile and define it.
        // Without this, the JIT can declare the function but never resolve its symbol.
        let mut inner_ctx = cranelift::codegen::Context::new();
        inner_ctx.func = func;
        self.module.get_mut().define_function(id, &mut inner_ctx).unwrap();
        self.fn_param_types = old_fn_param_types;
        self.entry_block = old_entry_block;
        self.sret_ptr = old_sret_ptr;

        // Declare the FuncRef in the OUTER (caller) function after restoring its builder.
        // FuncRefs are per-function indices; using an inner-function FuncRef in the outer
        // function would silently reference the wrong callee.
        let f = self.module.get_mut().declare_func_in_func(id, self.bcx.func);
        if has_sret {
            self.sret_funcs.insert(f);
        }
        f
    }

    fn get_function(&mut self, name: &str) -> Option<FuncRef> {
        self.module
            .get()
            .get_name(name)
            .and_then(|id| match id {
                FuncOrDataId::Func(f) => Some(f),
                FuncOrDataId::Data(_) => None,
            })
            .map(|id| self.module.get_mut().declare_func_in_func(id, self.bcx.func))
    }

    fn get_printf_function(&mut self) -> FuncRef {
        if let Some(f) = self.get_function("printf") {
            return f;
        }
        unimplemented!()
    }

    fn add_function(
        &mut self,
        name: &str,
        params: &[CraneliftType],
        ret: Option<CraneliftType>,
        address: Option<usize>,
        linkage: revmc_backend::Linkage,
    ) -> FuncRef {
        let mut sig = self.module.get().make_signature();
        if let Some(ret) = ret {
            sig.returns.push(AbiParam::new(ret.native()));
        }
        for param in params {
            sig.params.push(AbiParam::new(param.native()));
        }
        if let Some(address) = address {
            self.symbols.insert(name.to_string(), address as *const u8);
        }
        let id =
            self.module.get_mut().declare_function(name, convert_linkage(linkage), &sig).unwrap();
        self.module.get_mut().declare_func_in_func(id, self.bcx.func)
    }

    fn add_function_attribute(
        &mut self,
        function: Option<FuncRef>,
        attribute: revmc_backend::Attribute,
        loc: revmc_backend::FunctionAttributeLocation,
    ) {
        let _ = function;
        let _ = attribute;
        let _ = loc;
        // TODO: map LLVM attributes to Cranelift equivalents.
    }
}

// ---------------------------------------------------------------------------
// Symbols, ModuleWrapper, helpers (unchanged from original)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
struct Symbols(Arc<RwLock<HashMap<String, usize>>>);

impl Symbols {
    fn new() -> Self {
        Self::default()
    }

    fn get(&self, name: &str) -> Option<*const u8> {
        self.0.read().unwrap().get(name).copied().map(|addr| addr as *const u8)
    }

    fn insert(&self, name: String, ptr: *const u8) -> Option<*const u8> {
        self.0.write().unwrap().insert(name, ptr as usize).map(|addr| addr as *const u8)
    }
}

enum ModuleWrapper {
    Jit(JITModule),
    Aot(ObjectModule),
}

impl ModuleWrapper {
    fn new(aot: bool, opt_level: OptimizationLevel, symbols: &Symbols) -> Result<Self> {
        if aot { Self::new_aot(opt_level) } else { Self::new_jit(opt_level, symbols.clone()) }
    }

    fn new_jit(opt_level: OptimizationLevel, symbols: Symbols) -> Result<Self> {
        let mut flag_builder = settings::builder();
        flag_builder.set("opt_level", opt_level_flag(opt_level))?;
        flag_builder.set("is_pic", "false")?;
        let isa_builder = cranelift_native::builder().map_err(|s| eyre!(s))?;
        let isa = isa_builder.finish(settings::Flags::new(flag_builder))?;

        let mut builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        builder.symbol_lookup_fn(Box::new(move |s| symbols.get(s)));
        Ok(Self::Jit(JITModule::new(builder)))
    }

    fn new_aot(opt_level: OptimizationLevel) -> Result<Self> {
        let mut flag_builder = settings::builder();
        flag_builder.set("opt_level", opt_level_flag(opt_level))?;
        let isa_builder = cranelift_native::builder().map_err(|s| eyre!(s))?;
        let isa = isa_builder.finish(settings::Flags::new(flag_builder))?;

        let builder =
            ObjectBuilder::new(isa, "jit".to_string(), cranelift_module::default_libcall_names())?;
        Ok(Self::Aot(ObjectModule::new(builder)))
    }

    fn is_aot(&self) -> bool {
        matches!(self, Self::Aot(_))
    }

    #[inline]
    fn get(&self) -> &dyn Module {
        match self {
            Self::Jit(module) => module,
            Self::Aot(module) => module,
        }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut dyn Module {
        match self {
            Self::Jit(module) => module,
            Self::Aot(module) => module,
        }
    }

    #[allow(clippy::result_large_err)]
    fn finalize_definitions(&mut self) -> Result<(), ModuleError> {
        match self {
            Self::Jit(module) => module.finalize_definitions(),
            Self::Aot(_) => Ok(()),
        }
    }

    fn get_finalized_function(&self, id: FuncId) -> Result<*const u8> {
        match self {
            Self::Jit(module) => Ok(module.get_finalized_function(id)),
            Self::Aot(_) => Err(eyre!("cannot get finalized JIT function in AOT mode")),
        }
    }
}

fn convert_intcc(cond: revmc_backend::IntCC) -> IntCC {
    match cond {
        revmc_backend::IntCC::Equal => IntCC::Equal,
        revmc_backend::IntCC::NotEqual => IntCC::NotEqual,
        revmc_backend::IntCC::SignedLessThan => IntCC::SignedLessThan,
        revmc_backend::IntCC::SignedGreaterThanOrEqual => IntCC::SignedGreaterThanOrEqual,
        revmc_backend::IntCC::SignedGreaterThan => IntCC::SignedGreaterThan,
        revmc_backend::IntCC::SignedLessThanOrEqual => IntCC::SignedLessThanOrEqual,
        revmc_backend::IntCC::UnsignedLessThan => IntCC::UnsignedLessThan,
        revmc_backend::IntCC::UnsignedGreaterThanOrEqual => IntCC::UnsignedGreaterThanOrEqual,
        revmc_backend::IntCC::UnsignedGreaterThan => IntCC::UnsignedGreaterThan,
        revmc_backend::IntCC::UnsignedLessThanOrEqual => IntCC::UnsignedLessThanOrEqual,
    }
}

fn convert_linkage(linkage: revmc_backend::Linkage) -> Linkage {
    match linkage {
        revmc_backend::Linkage::Import => Linkage::Import,
        revmc_backend::Linkage::Public => Linkage::Export,
        revmc_backend::Linkage::Private => Linkage::Local,
    }
}

fn opt_level_flag(opt_level: OptimizationLevel) -> &'static str {
    match opt_level {
        OptimizationLevel::None => "none",
        OptimizationLevel::Less | OptimizationLevel::Default | OptimizationLevel::Aggressive => {
            "speed"
        }
    }
}
