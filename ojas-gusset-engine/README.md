# ojas-gusset-engine

`ojas-gusset-engine` compiles the umbrella `staticlib` archive (`libgusset.a`) consumed by the Go client package (`github.com/bharathvbcr/ojas/go`) via CGO and `pkg-config`.

---

## Build & Linking Pipeline

```mermaid
flowchart TD
    accTitle: ojas-gusset-engine static library build and Go CGO linking pipeline
    accDescr: Follows Rust crates compiling into the libgusset.a staticlib archive, wiring platform linker flags through macOS or Linux pkg-config files, and linking into Go tests via CGO.
    subgraph CargoStack["Rust Compilation Stack"]
        Crates["ojas-capi and the crates it links: ojas-core, ojas-cpu, ojas-data, ojas-device, ojas-infer, ojas-io, ojas-model, ojas-wgpu, ojas-metal (macOS)"]
        Engine["ojas-gusset-engine (crate-type = ['staticlib'])"]
        Build["cargo build -p ojas-gusset-engine [--release]"]
        Archive["target/[debug|release]/libgusset.a"]
    end

    subgraph LinkConfig["Install & pkg-config Packaging (make install)"]
        Strip["gussetseal -strip-lto (strips LLVM bitcode for GO-2026-6853)"]
        PrefixLib["$(PREFIX)/lib/libgusset.a"]
        PCGen["$(PREFIX)/lib/pkgconfig/gusset.pc (Version: 0.0.3, OS-specific Libs)"]
    end

    subgraph GoBuild["Go CGO Integration"]
        GoTest["PKG_CONFIG_PATH=$PREFIX/lib/pkgconfig go test -a -tags gusset_pkgconfig ./..."]
    end

    Crates --> Engine
    Engine --> Build
    Build --> Archive
    Archive --> Strip
    Strip --> PrefixLib
    PrefixLib --> PCGen
    PCGen --> GoTest
```

---

## Prefix Install & Pkg-Config Specification

Building `ojas-gusset-engine` from source requires the sibling checkout layout (`../tessl` and `../../devtools/gusset`; see the repository [Quick start](../README.md#quick-start)) and an `objcopy` (`rustup component add llvm-tools`, `llvm-objcopy`, or Linux binutils `objcopy`) so `gussetseal -strip-lto` can remove LLVM bitcode sections required by Go 1.26.11 and 1.27.4+ (GO-2026-6853).

```bash
# Build, strip LLVM bitcode, and install into an out-of-tree prefix
make install PREFIX=/opt/ojas PROFILE=release

# Staged install for container packaging (DESTDIR is never written into gusset.pc)
make install PREFIX=/usr/local DESTDIR=/tmp/stage PROFILE=release

# Remove installed artifacts
make uninstall PREFIX=/opt/ojas
```

`make install` generates `$(PREFIX)/lib/pkgconfig/gusset.pc` from [`gusset.pc.in`](../gusset.pc.in) with `Version: 0.0.3`, an absolute `libdir`, and OS-specific linker flags (no sibling checkout paths, no `DESTDIR`):

* **macOS (`Darwin`):**
  ```ini
  libdir=/opt/ojas/lib

  Name: gusset
  Description: ojas umbrella staticlib (libgusset.a), macOS (release profile)
  Version: 0.0.3
  Libs: -L${libdir} -lgusset -lpthread -lm -ldl -lobjc -framework Metal -framework Foundation -framework QuartzCore -framework CoreFoundation -framework CoreGraphics -framework Accelerate -framework AudioToolbox -framework AVFoundation -framework CoreMedia -framework CoreVideo -framework ImageIO -framework VideoToolbox
  ```
* **Linux (`Linux`):**
  ```ini
  libdir=/opt/ojas/lib

  Name: gusset
  Description: ojas umbrella staticlib (libgusset.a), Linux (release profile)
  Version: 0.0.3
  Libs: -L${libdir} -lgusset -lgcc_s -lutil -lrt -lpthread -lm -ldl -lc
  ```

`PREFIX` (as well as `LIBDIR` and `PKGCONFIGDIR`) must not contain whitespace because `pkg-config` splits `Libs` on whitespace.

---

## Compilation Invariants & Reminders

> [!CAUTION]
> **Go Build Cache Invalidation:** Go's build cache does not monitor changes to externally built static archives (`libgusset.a`) or `pkg-config` prefixes. After reinstalling `ojas-gusset-engine`, switching branches, or toggling `PROFILE=debug|release`, **always pass `-a`** on the next `go build` or `go test`:
> ```bash
> make install PREFIX=/opt/ojas PROFILE=debug
> cd go && PKG_CONFIG_PATH=/opt/ojas/lib/pkgconfig go test -a -tags gusset_pkgconfig -v -count=1 ./...
> ```

> [!NOTE]
> **`CGO_LDFLAGS` fallback:** External Go builds that do not use `pkg-config` can omit `-tags gusset_pkgconfig` and pass `CGO_LDFLAGS="-L/opt/ojas/lib -lgusset <os-libs>"` directly (using the Linux or macOS flags listed above).
