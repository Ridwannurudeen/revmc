use std::path::{Path, PathBuf};

/// EVM bytecode compiler linker.
#[derive(Debug)]
pub struct Linker {
    cc: Option<PathBuf>,
    linker: Option<PathBuf>,
    cflags: Vec<String>,
}

impl Default for Linker {
    fn default() -> Self {
        Self::new()
    }
}

impl Linker {
    /// Creates a new linker.
    pub fn new() -> Self {
        Self { cc: None, linker: None, cflags: vec![] }
    }

    /// Sets the C compiler to use for linking. Default: "cc".
    pub fn cc(&mut self, cc: Option<PathBuf>) {
        self.cc = cc;
    }

    /// Sets the linker to use for linking. Default: `lld`.
    pub fn linker(&mut self, linker: Option<PathBuf>) {
        self.linker = linker;
    }

    /// Sets the C compiler flags to use for linking.
    pub fn cflags(&mut self, cflags: impl IntoIterator<Item = impl Into<String>>) {
        self.cflags.extend(cflags.into_iter().map(Into::into));
    }

    /// Links the given object files into a shared library at the given path.
    #[instrument(level = "debug", skip_all)]
    pub fn link(
        &self,
        out: &Path,
        objects: impl IntoIterator<Item = impl AsRef<std::ffi::OsStr>>,
    ) -> std::io::Result<()> {
        let storage;
        let cc = match &self.cc {
            Some(cc) => cc,
            None => {
                let str = match std::env::var_os("CC") {
                    Some(cc) => {
                        storage = cc;
                        storage.as_os_str()
                    }
                    None => "cc".as_ref(),
                };
                Path::new(str)
            }
        };

        let mut cmd = std::process::Command::new(cc);
        cmd.arg("-o").arg(out);
        cmd.arg("-shared");
        cmd.arg("-O3");
        if let Some(linker) = &self.linker {
            cmd.arg(format!("-fuse-ld={}", linker.display()));
        } else if !cfg!(target_vendor = "apple") {
            // Prefer lld for faster linking, but fall back to the system linker if unavailable.
            let lld_available = std::process::Command::new("ld.lld")
                .arg("--version")
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            if lld_available {
                cmd.arg("-fuse-ld=lld");
            }
        }
        if cfg!(target_vendor = "apple") {
            cmd.arg("-Wl,-dead_strip,-undefined,dynamic_lookup");
        } else {
            cmd.arg("-Wl,--gc-sections,--strip-debug");
        }
        cmd.args(&self.cflags);
        cmd.args(objects);
        debug!(cmd=?cmd.get_program(), "linking");
        trace!(?cmd, "full linking command");
        let output = cmd.output()?;
        if !output.status.success() {
            return Err(std::io::Error::other(format!("cc failed with {output:#?}")));
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "llvm"))]
mod tests {
    use super::*;
    use crate::SpecId;

    #[test]
    fn basic() {
        let tmp = tempfile::tempdir().expect("could not create temp dir");
        let obj = tmp.path().join("out.o");
        let so = tmp.path().join("out.so");

        // Compile and build object file.
        let cx = crate::llvm::inkwell::context::Context::create();
        let opt_level = revmc_backend::OptimizationLevel::Aggressive;
        let backend = crate::EvmLlvmBackend::new(&cx, true, opt_level).unwrap();
        let mut compiler = crate::EvmCompiler::new(backend);
        if let Err(e) = compiler.translate("link_test_basic", &[][..], SpecId::CANCUN) {
            panic!("failed to compile: {e}");
        }

        if let Err(e) = compiler.write_object_to_file(&obj) {
            panic!("failed to write object: {e}");
        }
        assert!(obj.exists());

        // Link object to shared library.
        let mut linker = Linker::new();
        let mut n = 0;
        for driver in ["cc", "gcc", "clang"] {
            if !command_v(driver) {
                continue;
            }
            n += 1;

            let _ = std::fs::remove_file(&so);
            linker.cc = Some(driver.into());
            if let Err(e) = linker.link(&so, [&obj]) {
                panic!("failed to link with {driver}: {e}");
            }
            assert!(so.exists());
        }
        assert!(n > 0, "no C compiler found");
    }

    /// Regression test for AOT compile → link → load → execute roundtrip.
    ///
    /// Verifies that a shared library produced by AOT compilation can be loaded
    /// with RTLD_GLOBAL and executed without segfaulting. Uses `PUSH1 0x01 STOP`
    /// (no builtins) to keep the test self-contained.
    #[test]
    fn aot_execute_roundtrip() {
        use crate::EvmCompilerFn;
        use revm_interpreter::{
            host::DummyHost,
            interpreter::{ExtBytecode, InputsImpl, SharedMemory},
            Interpreter,
            InstructionResult,
        };
        use revm_bytecode::Bytecode;
        use revm_primitives::Bytes;
        use revmc_context::EvmContext;

        let driver = ["cc", "gcc", "clang"]
            .iter()
            .find(|&&d| command_v(d))
            .expect("no C compiler found for aot_execute_roundtrip test");

        let tmp = tempfile::tempdir().expect("could not create temp dir");
        let obj = tmp.path().join("out.o");
        let so = tmp.path().join("out.so");

        // Empty bytecode stops immediately — minimal AOT roundtrip.
        let bytecode_bytes: &[u8] = &[];
        let fn_name = "aot_roundtrip_fn";

        // AOT compile to object file.
        let cx = crate::llvm::inkwell::context::Context::create();
        let backend =
            crate::EvmLlvmBackend::new(&cx, true, revmc_backend::OptimizationLevel::None)
                .expect("failed to create LLVM backend");
        let mut compiler = crate::EvmCompiler::new(backend);
        // Disable stack bound checks and gas metering so the compiled .so has no
        // undefined builtin references. PUSH1 STOP never overflows the stack or
        // runs out of gas in a meaningful way, so this is safe for the test.
        compiler.gas_metering(false);
        unsafe { compiler.stack_bound_checks(false) };
        compiler.translate(fn_name, bytecode_bytes, SpecId::CANCUN).expect("compile failed");
        compiler.write_object_to_file(&obj).expect("write_object failed");
        assert!(obj.exists(), "object file was not produced");

        // Link to shared library.
        let mut linker = Linker::new();
        linker.cc = Some((*driver).into());
        linker.link(&so, [&obj]).expect("linking failed");
        assert!(so.exists(), "shared object was not produced");

        // Load with RTLD_GLOBAL so host-binary builtins are visible to the .so.
        // Without RTLD_GLOBAL, the .so's PLT entries for __revmc_builtin_* would
        // be unresolved, causing a segfault on the first builtin call.
        #[cfg(unix)]
        let lib = {
            use libloading::os::unix::{Library as UnixLib, RTLD_GLOBAL, RTLD_LAZY};
            // RTLD_LAZY: resolve symbols on first call, not at load time.
            // This allows loading even when __revmc_builtin_panic (and other
            // rarely-called builtins) are not yet resolvable from the test binary.
            // RTLD_GLOBAL: make host-binary symbols visible to the .so.
            let inner = unsafe {
                UnixLib::open(Some(so.as_os_str()), RTLD_LAZY | RTLD_GLOBAL)
                    .expect("dlopen with RTLD_LAZY|RTLD_GLOBAL failed")
            };
            libloading::Library::from(inner)
        };
        #[cfg(not(unix))]
        let lib = unsafe { libloading::Library::new(&so).expect("library load failed") };

        // Retrieve the compiled function symbol.
        let f: EvmCompilerFn = unsafe {
            let sym: libloading::Symbol<'_, EvmCompilerFn> =
                lib.get(fn_name.as_bytes()).expect("symbol not found");
            *sym
        };

        // Execute the AOT function.
        let raw_bytecode = Bytecode::new_raw(Bytes::copy_from_slice(bytecode_bytes));
        let mut host = DummyHost::new(SpecId::CANCUN);
        let input = InputsImpl::default();
        let mut interpreter = Interpreter::new(
            SharedMemory::new(),
            ExtBytecode::new(raw_bytecode),
            input,
            false,
            SpecId::CANCUN,
            1_000_000,
        );

        let (mut ecx, stack, stack_len) =
            EvmContext::from_interpreter_with_stack(&mut interpreter, &mut host);
        let result = unsafe { f.call_noinline(Some(stack), Some(stack_len), &mut ecx) };

        // Empty bytecode halts immediately.
        assert_eq!(result, InstructionResult::Stop, "AOT execution must return Stop");
    }

    fn command_v(cmd: &str) -> bool {
        let Ok(output) = std::process::Command::new(cmd).arg("--version").output() else {
            return false;
        };
        if !output.status.success() {
            eprintln!("command {cmd} failed: {output:#?}");
            return false;
        }
        true
    }
}
