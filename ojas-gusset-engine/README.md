# ojas-gusset-engine

`ojas-gusset-engine` compiles the umbrella `staticlib` archive (`libgusset.a`) consumed by the Go client package (`github.com/bharathvbcr/ojas/go`) via CGO and `pkg-config`.

---

## Build & Linking Pipeline

```mermaid
flowchart TD
    accTitle: ojas-gusset-engine static library build and Go CGO linking pipeline
    accDescr: Follows Rust crates compiling into the libgusset.a staticlib archive, wiring platform linker flags through macOS or Linux pkg-config files, and linking into Go tests via CGO.
    subgraph CargoStack["Rust Compilation & Staging"]
        Crates["ojas-capi and the crates it links: ojas-core, ojas-cpu, ojas-data, ojas-device, ojas-infer, ojas-io, ojas-model, ojas-wgpu, ojas-metal (macOS)"]
        Engine["ojas-gusset-engine (crate-type = ['staticlib'])"]
        Stage["cargo run -p xtask -- stage-gusset [--release]\n(builds libgusset.a + gussetseal -strip-lto)"]
        Archive["target/gusset-stage/[debug|release]/libgusset.a"]
    end

    subgraph LinkConfig["pkg-config Wiring"]
        PCMac["go/gusset.pc & go/release/gusset.pc\n(macOS: -lobjc and Apple frameworks)"]
        PCLinux["go/linux/gusset.pc & go/linux/release/gusset.pc\n(Linux: -lgcc_s -lutil -lrt -lpthread -lm -ldl -lc)"]
    end

    subgraph GoBuild["Go CGO Integration"]
        GoTest["go test -a -tags gusset_pkgconfig ./..."]
    end

    Crates --> Engine
    Engine --> Stage
    Stage --> Archive
    Archive --> PCMac
    Archive --> PCLinux
    PCMac --> GoTest
    PCLinux --> GoTest
```

---

## Pkg-Config Specification (`go/gusset.pc`)

All four manifests pin `Version: 0.0.3`, omit sibling `includedir` paths (Go discovers `gusset.h` via `#cgo CFLAGS: -I${SRCDIR}` inside the `gusset` module), and point `libdir` at the clean staged directory containing only the stripped `libgusset.a`:

```ini
prefix=${pcfiledir}/..
libdir=${prefix}/target/gusset-stage/debug

Name: gusset
Description: ojas umbrella staticlib (libgusset.a), macOS, debug profile
Version: 0.0.3
Libs: -L${libdir} -lgusset -lpthread -lm -ldl -lobjc -framework Metal -framework Foundation -framework QuartzCore -framework CoreFoundation -framework CoreGraphics -framework Accelerate -framework AudioToolbox -framework AVFoundation -framework CoreMedia -framework CoreVideo -framework ImageIO -framework VideoToolbox
```

Manifest paths relative to `go/`:
- `go/` — macOS debug (`target/gusset-stage/debug`)
- `go/release/` — macOS release (`target/gusset-stage/release`)
- `go/linux/` — Linux debug (`target/gusset-stage/debug`, glibc flags)
- `go/linux/release/` — Linux release (`target/gusset-stage/release`, glibc flags)

---

## Compilation Invariants & Reminders

> [!IMPORTANT]
> **LLVM Bitcode Stripping (GO-2026-6853):** Go 1.26.11 and 1.27.4+ reject unstripped Rust staticlibs in local `-L` directories. `cargo run -p xtask -- stage-gusset [--release]` strips LLVM bitcode sections via `gussetseal -strip-lto` into `target/gusset-stage/<profile>/libgusset.a`. Stripping requires `llvm-objcopy`, the rustup `llvm-tools` component (`rustup component add llvm-tools`), or GNU `objcopy` on Linux. If stripping fails, any prior staged archive is removed so stale links cannot succeed.

> [!CAUTION]
> **Go Build Cache Invalidation:** Go's build caching mechanism does not monitor changes to externally built C/Rust archives like `libgusset.a`. When rebuilding `ojas-gusset-engine`, **always run `go test` with the `-a` flag** (force recompile) to avoid linking against stale object files:
> ```bash
> cargo run -p xtask -- stage-gusset
> cd go && PKG_CONFIG_PATH="$PWD" go test -a -tags gusset_pkgconfig -v -count=1 ./...
> ```

> [!NOTE]
> On Linux machines, point `PKG_CONFIG_PATH` to `go/linux` (debug) or `go/linux/release` (release) so that macOS-specific frameworks (`-framework Accelerate`, `-framework Metal`) are omitted in favor of standard Linux glibc libraries (`-lgcc_s -lutil -lrt -lpthread -lm -ldl -lc`).
