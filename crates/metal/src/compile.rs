//! Shader compilation: `LanguageVersion`, `MathMode`, and the `CompileOptions`, `Library`,
//! `Function` and `ComputePipeline` methods.

use crate::{CompileOptions, ComputePipeline, Device, Error, Function, Library, Result, autorelease_pool, objc, owned};
use crate::objc::{Id, NSInteger, NSUInteger, NIL, id, msg, nserror_description};

/// MTLLanguageVersion.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LanguageVersion(usize);

impl LanguageVersion {
    pub const V3_2: LanguageVersion = LanguageVersion((3 << 16) + 2);
}

/// MTLMathMode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(isize)]
pub enum MathMode {
    Safe = 0,
    Relaxed = 1,
    Fast = 2,
}

impl CompileOptions {
    /// The project-wide FP contract (docs/FP_CONTRACT.md): safe math mode, precise
    /// library functions, pinned language version.
    pub fn bit_exact() -> Result<Self> {
        let o = Self::new()?;
        o.set_math_mode(MathMode::Safe);
        o.set_precise_fp_functions(true);
        o.set_language_version(LanguageVersion::V3_2);
        Ok(o)
    }

    /// Tier T1 fast compilation options (`ExecMode::Fast`): fast math, FP contraction allowed,
    /// hardware matrix units (`simdgroup_matrix`) permitted, pinned language version.
    pub fn fast_t1() -> Result<Self> {
        let o = Self::new()?;
        o.set_math_mode(MathMode::Fast);
        o.set_precise_fp_functions(false);
        o.set_language_version(LanguageVersion::V3_2);
        Ok(o)
    }

    /// Metal's default options (fast math on, contraction allowed). Probes only.
    pub fn new() -> Result<Self> {
        let cls = objc::class(c"MTLCompileOptions").ok_or(Error::ObjectCreation("MTLCompileOptions class"))?;
        // SAFETY: `cls` is the MTLCompileOptions class; alloc -> +1 uninitialised, init
        // consumes it and returns +1 or nil.
        unsafe {
            let a: id = msg!(id; cls, "alloc");
            owned(msg!(id; a, "init"), "MTLCompileOptions init")
        }
        .map(CompileOptions)
    }

    pub fn set_math_mode(&self, m: MathMode) {
        // SAFETY: live MTLCompileOptions; setter takes MTLMathMode (NSInteger).
        unsafe { msg!((); self.as_ptr(), "setMathMode:", m as NSInteger => NSInteger) };
    }

    pub fn set_precise_fp_functions(&self, precise: bool) {
        // SAFETY: live MTLCompileOptions; setter takes MTLMathFloatingPointFunctions (NSInteger).
        unsafe { msg!((); self.as_ptr(), "setMathFloatingPointFunctions:", precise as NSInteger => NSInteger) };
    }

    pub fn set_language_version(&self, v: LanguageVersion) {
        // SAFETY: live MTLCompileOptions; setter takes MTLLanguageVersion (NSUInteger).
        unsafe { msg!((); self.as_ptr(), "setLanguageVersion:", v.0 => NSUInteger) };
    }
}

impl Library {
    pub fn function(&self, name: &str) -> Result<Function> {
        autorelease_pool(|| {
            let n = objc::nsstring(name).ok_or(Error::ObjectCreation("NSString"))?;
            // SAFETY: live MTLLibrary and NSString; `newFunctionWithName:` returns +1 or nil.
            let p = unsafe { msg!(id; self.as_ptr(), "newFunctionWithName:", n.as_ptr() => id) };
            // SAFETY: +1 or nil.
            unsafe { Id::from_owned(p) }.map(Function).ok_or_else(|| Error::FunctionNotFound(name.to_string()))
        })
    }
}

impl Function {
    pub fn name(&self) -> String {
        autorelease_pool(|| {
            // SAFETY: live MTLFunction; `name` returns an autoreleased NSString used in-pool.
            unsafe { objc::string_from_nsstring(msg!(id; self.as_ptr(), "name")) }
        })
    }
}

impl ComputePipeline {
    pub fn max_total_threads_per_threadgroup(&self) -> usize {
        // SAFETY: live pipeline state; property returns NSUInteger.
        unsafe { msg!(NSUInteger; self.as_ptr(), "maxTotalThreadsPerThreadgroup") }
    }

    /// Bytes of statically declared threadgroup memory of the compiled kernel (`staticThreadgroupMemoryLength`).
    pub fn static_threadgroup_memory_length(&self) -> usize {
        // SAFETY: live pipeline state; property returns NSUInteger.
        unsafe { msg!(NSUInteger; self.as_ptr(), "staticThreadgroupMemoryLength") }
    }

    pub fn thread_execution_width(&self) -> usize {
        // SAFETY: live pipeline state; property returns NSUInteger.
        unsafe { msg!(NSUInteger; self.as_ptr(), "threadExecutionWidth") }
    }
}

/// How a compiled compute kernel uses its register file, decoded from the private
/// `MTLComputePipelineReflectionInternal` `usageFlags` bitfield.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SpillFlags {
    /// `usageFlags` bit 0 (`kernelRegisterSpill`).
    pub register_spill: bool,
    /// `usageFlags` bit 4 (`kernelThreadInvariantRegisterSpill`).
    pub thread_invariant_register_spill: bool,
}

impl SpillFlags {
    /// `kernelRegisterSpill` mask (bit 0).
    pub const REGISTER_SPILL_MASK: u64 = 1;
    /// `kernelThreadInvariantRegisterSpill` mask (bit 4).
    pub const THREAD_INVARIANT_REGISTER_SPILL_MASK: u64 = 1 << 4;

    /// Decode the raw `usageFlags` bitfield (`{?=b1b1b1b1b1b1b1b57}`, low bit first).
    pub fn from_usage_flags(usage_flags: u64) -> Self {
        Self {
            register_spill: usage_flags & Self::REGISTER_SPILL_MASK != 0,
            thread_invariant_register_spill: usage_flags & Self::THREAD_INVARIANT_REGISTER_SPILL_MASK != 0,
        }
    }
}

/// `MTLPipelineOptionBindingInfo` (`MTLPipelineOptionArgumentInfo` alias), `1 << 0`
/// (`MTLDevice.h`): asks Metal for argument binding info in the reflection object.
/// Empirically required — passing `0` (no options) yields a nil `reflection` out-pointer.
const MTL_PIPELINE_OPTION_BINDING_INFO: NSUInteger = 1;

impl Device {
    /// Compile `func` with reflection and report its register-spill flags.
    ///
    /// Calls `newComputePipelineStateWithFunction:options:reflection:error:` with a non-null
    /// reflection out-pointer (no binary-archive lookup and never `pipeline.reflection`, which
    /// is nil for device-created pipelines). Fails closed with `Error` if compilation fails,
    /// the reflection is nil, or it does not respond to `usageFlags`.
    pub fn compute_pipeline_spill_flags(&self, func: &Function) -> Result<SpillFlags> {
        for attempt in 0..2 {
            let res = autorelease_pool(|| {
                let mut refl: id = NIL;
                let mut err: id = NIL;
                // SAFETY: live MTLDevice and MTLFunction; `refl` and `err` are valid
                // out-pointers for autoreleased objects read inside this pool. The options
                // value is a valid `MTLPipelineOption` bitmask requesting reflection info.
                let p = unsafe {
                    msg!(id; self.as_ptr(), "newComputePipelineStateWithFunction:options:reflection:error:",
                        func.as_ptr() => id, MTL_PIPELINE_OPTION_BINDING_INFO => NSUInteger,
                        &mut refl as *mut id => *mut id, &mut err as *mut id => *mut id)
                };
                // SAFETY: +1 or nil per the method's naming convention.
                let _pipeline = unsafe { Id::from_owned(p) }.ok_or_else(|| Error::PipelineCreation {
                    function: func.name(),
                    // SAFETY: `err` is nil or the NSError Metal stored.
                    message: unsafe { nserror_description(err) },
                })?;
                if refl.is_null() {
                    return Err(Error::Internal(format!("{}: compute pipeline reflection is nil", func.name())));
                }
                // SAFETY: `refl` is a live (autoreleased, in-pool) reflection object and the
                // selector argument is a registered runtime constant.
                let has_usage_flags = unsafe {
                    msg!(bool; refl, "respondsToSelector:", objc::sel(c"usageFlags") => objc::Sel)
                };
                if !has_usage_flags {
                    return Err(Error::Unsupported(format!(
                        "{}: compute pipeline reflection has no usageFlags selector",
                        func.name()
                    )));
                }
                // SAFETY: the reflection responds to `usageFlags`, which returns the 64-bit
                // bitfield `{?=b1b1b1b1b1b1b1b57}` by value (in x0 on arm64).
                let usage_flags: u64 = unsafe { msg!(u64; refl, "usageFlags") };
                Ok(SpillFlags::from_usage_flags(usage_flags))
            });
            match res {
                Err(Error::PipelineCreation { ref message, .. })
                    if attempt == 0 && message.contains("XPC_ERROR_CONNECTION_INTERRUPTED") =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                other => return other,
            }
        }
        Err(Error::ObjectCreation("MTLComputePipelineState"))
    }
}

#[cfg(test)]
mod tests {
    use super::SpillFlags;

    #[test]
    fn spill_flags_decode_bit_0_and_bit_4() {
        let none = SpillFlags::from_usage_flags(0);
        assert!(!none.register_spill && !none.thread_invariant_register_spill);
        let rs = SpillFlags::from_usage_flags(1);
        assert!(rs.register_spill && !rs.thread_invariant_register_spill);
        let tis = SpillFlags::from_usage_flags(1 << 4);
        assert!(!tis.register_spill && tis.thread_invariant_register_spill);
        let both = SpillFlags::from_usage_flags(1 | (1 << 4));
        assert!(both.register_spill && both.thread_invariant_register_spill);
    }

    #[test]
    fn spill_flags_ignore_non_spill_bits() {
        // Bits 1..3 (barrier / atomics) and 5..7 (other atomics) and 8..63 are not spills.
        for bit in [1u32, 2, 3, 5, 6, 7, 8, 16, 32, 63] {
            let f = SpillFlags::from_usage_flags(1u64 << bit);
            assert!(!f.register_spill, "bit {bit} must not set register_spill");
            assert!(!f.thread_invariant_register_spill, "bit {bit} must not set thread_invariant_register_spill");
        }
        let all = SpillFlags::from_usage_flags(u64::MAX);
        assert!(all.register_spill && all.thread_invariant_register_spill);
    }
}
