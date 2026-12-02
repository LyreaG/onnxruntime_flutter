# Refactor plan

What the refactor should change, in what order, and the design already agreed for typed provider options. Work starts after #4 (PR #5, ONNX Runtime 1.22 headers and provider options) is merged: it regenerates the bindings and reshapes the provider API this builds on.

**No release between #5 and the refactor.** Apps go from the old flags straight to the typed options in one breaking change; #5's option maps are only an internal step.

## Why

The plugin works, but it's written in an older Dart/FFI style and nothing guards a big change. Findings in `lib/` (about 3,600 hand-written lines):

| Finding | Where | Effect today |
|---|---|---|
| No unit tests besides the provider tests | `test/` | A refactor could break inference unnoticed |
| Every native object needs a manual `release()` | `OrtSession`, `OrtValue`, `OrtRunOptions`, `OrtSessionOptions` | Forgetting one leaks native memory |
| Native functions looked up at every call (74 `asFunction`) | `ort_session.dart` 31, `ort_value.dart` 24, `ort_env.dart` 16 | Repeated work and very long call sites |
| `session.run()` is synchronous | `ort_session.dart` | Blocks the UI thread unless you use `runAsync` |
| C enums generated as int constants | `ffigen_onnxruntime.yaml` (`enums: as-int`) | Kept only so #5 didn't touch the hand-written code |
| Large type `switch` blocks | `ort_value.dart` (1,243 lines) | Hard to change safely |
| Hand-rolled isolate code | `ort_isolate_session.dart` | `Isolate.run` covers most of it now |
| 13-line if-chain in `OrtProvider.valueOf` | `ort_provider.dart` | One enum lookup would do |

## Order of work

Each step is its own PR, and step 1's tests must pass before the next one starts.

- [ ] **1. Unit tests first.** Create a session, run it and read the results on the example models (bool, float, int64, string, VAD), against the real 1.22 library, like `test/provider_options_test.dart` does.
- [ ] **2. Finalizers instead of manual `release()`.** `NativeFinalizer` frees native memory when Dart collects the object; `release()` stays as the early way out.
- [ ] **3. Look up native functions once.** Cache each `asFunction` result instead of resolving it at every call.
- [ ] **4. Real Dart enums from ffigen.** Drop `enums: as-int` and switch the hand-written code to the generated enums.
- [ ] **5. Async-first API.** Make the non-blocking path the default, using `Isolate.run` instead of the hand-rolled isolate session.
- [ ] **6. Typed provider options.** One options class per provider, replacing #5's maps in the public API (design below).
- [ ] **7. `appendDefaultProviders` with `prefer` and `configure`.** Same option classes; returns what it picked and why the others were skipped.
- [ ] **8. Clean-ups.** `OrtProvider.valueOf`, the `ort_value.dart` switches, the CPU-only leftover `_appendExecutionProvider`.

## Typed provider options

#5 gives every provider a `Map<String, String>` of ONNX Runtime's option names. The refactor replaces that in the public API with one options class per provider: autocomplete, compile-time checks, and enums or bools instead of magic strings. The maps stay underneath, and as an `extra` escape hatch.

### Manual: exactly these providers, in this order

```dart
options
  ..appendCudaProvider(CudaOptions(deviceId: 1, gpuMemLimit: 4 << 30))
  ..appendCPUProvider(const CpuOptions(useArena: false));

options.appendCoreMLProvider(CoreMLOptions(modelFormat: CoreMLModelFormat.mlProgram));

// Keys without a parameter yet: raw ONNX Runtime keys through extra.
options.appendCudaProvider(CudaOptions(deviceId: 1, extra: {'sdpa_kernel': '1'}));
```

### Automatic: `appendDefaultProviders`

```dart
// Plain: default order, default options.
final result = options.appendDefaultProviders();

// configure: default order, but each provider uses your options if it's reached.
// Written once, it sets up every platform without changing which provider wins.
final result = options.appendDefaultProviders(configure: [
  CoreMLOptions(modelFormat: CoreMLModelFormat.mlProgram, modelCacheDirectory: dir),
  NnapiOptions(useFp16: true),
  CudaOptions(gpuMemLimit: 4 << 30),
  CpuOptions(useArena: false),
]);
// iPhone → CoreML (MLProgram, cached); Android → NNAPI (FP16); Windows → CUDA (4 GB); else CPU

// prefer: these first, then the default order for everything else.
final result = options.appendDefaultProviders(
  prefer: [TensorRTOptions(fp16: true, engineCacheEnable: true, engineCachePath: dir)],
  configure: [CoreMLOptions(modelCacheDirectory: dir)],
);
// → TensorRT(+CUDA), CoreML(cached), NNAPI, QNN, CUDA, DirectML, ROCm, DNNL, XNNPACK, CPU

// Strict: only what you list, then CPU.
final result = options.appendDefaultProviders(prefer: [CudaOptions(deviceId: 1)], tryOthers: false);

// Every automatic call says what happened.
print('Running on ${result.picked}');
for (final s in result.skipped) {
  print('  skipped ${s.provider}: ${s.reason}');
}
// Running on OrtProvider.cpu
//   skipped OrtProvider.tensorrt: ...nvinfer_10.dll which is missing
//   skipped OrtProvider.cuda: ...cudnn64_9.dll which is missing
//   skipped OrtProvider.coreml: not in this ONNX Runtime build
```

| You want | Call |
|---|---|
| Exactly these providers, in this order | `appendXProvider(XOptions(...))` one by one, CPU last |
| Best available, no setup | `appendDefaultProviders()` |
| Best available, with settings per provider | `appendDefaultProviders(configure: [...])` |
| These first, then best available | `appendDefaultProviders(prefer: [...])` |
| Only these, then CPU | `appendDefaultProviders(prefer: [...], tryOthers: false)` |

### The classes

```dart
sealed class ProviderOptions {
  const ProviderOptions({this.extra = const {}});

  /// Raw ONNX Runtime keys this class has no parameter for yet.
  final Map<String, String> extra;

  OrtProvider get provider;

  /// Adds this provider to [options]; one-line forwarder to appendXProvider.
  /// Private: only appendDefaultProviders' loop uses it.
  void _appendTo(OrtSessionOptions options);
}

enum CudnnConvAlgoSearch { exhaustive, heuristic, defaultAlgo }

final class CudaOptions extends ProviderOptions {
  const CudaOptions({this.deviceId, this.gpuMemLimit, this.cudnnConvAlgoSearch,
      this.enableCudaGraph, this.useTf32, /* ...other CUDA keys */ super.extra});

  final int? deviceId;
  final int? gpuMemLimit;
  final CudnnConvAlgoSearch? cudnnConvAlgoSearch;
  final bool? enableCudaGraph;
  final bool? useTf32;

  @override
  OrtProvider get provider => OrtProvider.cuda;

  /// Only what you set; the rest keeps ONNX Runtime's default.
  Map<String, String> toMap() => {
        if (deviceId != null) 'device_id': '$deviceId',
        if (gpuMemLimit != null) 'gpu_mem_limit': '$gpuMemLimit',
        if (cudnnConvAlgoSearch != null)
          'cudnn_conv_algo_search': switch (cudnnConvAlgoSearch!) {
            CudnnConvAlgoSearch.exhaustive => 'EXHAUSTIVE',
            CudnnConvAlgoSearch.heuristic => 'HEURISTIC',
            CudnnConvAlgoSearch.defaultAlgo => 'DEFAULT',
          },
        if (enableCudaGraph != null) 'enable_cuda_graph': enableCudaGraph! ? '1' : '0',
        if (useTf32 != null) 'use_tf32': useTf32! ? '1' : '0',
        ...extra,
      };

  @override
  void _appendTo(OrtSessionOptions options) => options.appendCudaProvider(this);
}

final class TensorRTOptions extends ProviderOptions {
  // ...fields and toMap() like CudaOptions
  @override
  void _appendTo(OrtSessionOptions options) {
    options.appendTensorRTProvider(this); // throws → nothing was added
    // CUDA takes what TensorRT can't run. If only CUDA fails, TensorRT alone
    // is still a valid result, not a reason to fall through.
    try {
      options.appendCudaProvider(const CudaOptions());
    } on OrtException {}
  }
}

// Flag providers become bools; the class turns them into ONNX Runtime's integer.
final class NnapiOptions extends ProviderOptions {
  const NnapiOptions({this.useFp16 = false, this.useNchw = false,
      this.cpuDisabled = false, this.cpuOnly = false})
      : assert(!(cpuDisabled && cpuOnly), 'cpuDisabled and cpuOnly conflict');
  final bool useFp16, useNchw, cpuDisabled, cpuOnly;
  // ...
}

final class CpuOptions extends ProviderOptions {
  const CpuOptions({this.useArena = true});
  final bool useArena; // → use_arena 1/0
  @override
  OrtProvider get provider => OrtProvider.cpu;
  @override
  void _appendTo(OrtSessionOptions options) => options.appendCPUProvider(this);
}
```

### `appendDefaultProviders`

```dart
typedef ProviderSkip = ({OrtProvider provider, String reason});

const defaultProviderOrder = <ProviderOptions>[
  CoreMLOptions(), NnapiOptions(), QnnOptions(), CudaOptions(),
  DirectMLOptions(), RocmOptions(), DnnlOptions(), XnnpackOptions(),
];

({OrtProvider picked, List<ProviderSkip> skipped}) appendDefaultProviders({
  List<ProviderOptions> prefer = const [],
  List<ProviderOptions> configure = const [],
  bool tryOthers = true,
}) {
  if (prefer.any((p) => p is CpuOptions)) {
    throw ArgumentError('CPU is always added last; put CpuOptions in configure');
  }
  final preferred = {for (final p in prefer) p.provider};
  final configured = {for (final c in configure) c.provider: c};
  // configure for a provider that's never reached would be silently ignored.
  for (final c in configure) {
    if (c is! CpuOptions && !defaultProviderOrder.any((d) => d.provider == c.provider)) {
      throw ArgumentError('${c.provider} is not in the default order; use prefer');
    }
  }

  final order = [
    ...prefer,
    if (tryOthers)
      for (final d in defaultProviderOrder)
        if (!preferred.contains(d.provider)) configured[d.provider] ?? d,
  ];

  final available = OrtEnv.instance.availableProviders().toSet();
  final skipped = <ProviderSkip>[];
  var picked = OrtProvider.cpu;

  for (final p in order) {
    if (!available.contains(p.provider)) {
      skipped.add((provider: p.provider, reason: 'not in this ONNX Runtime build'));
      continue;
    }
    try {
      p._appendTo(this);
      picked = p.provider;
      break;
    } on OrtException catch (e) {
      // Compiled in but can't load here (e.g. cuDNN missing). Bad options
      // throw ArgumentError instead, which is not caught.
      skipped.add((provider: p.provider, reason: e.message));
    }
  }

  (configured[OrtProvider.cpu] ?? const CpuOptions())._appendTo(this);
  return (picked: picked, skipped: skipped);
}
```

### Rules

- **One options class per provider**, every parameter optional and nullable: only what you set is sent; the rest keeps ONNX Runtime's default.
- **Typed options replace the maps in the public API.** The maps live on inside (`toMap()`) and as `extra` for raw keys, so there's one way to add a provider, not two.
- **Flag providers become bools** (`NnapiOptions(useFp16: true)`, `CpuOptions(useArena: false)`); `CPUFlags` and `NnapiFlags` become internal.
- **`prefer`** goes first, in your order, and replaces that provider's default options. Use it for providers outside the default order (TensorRT, OpenVINO, MIGraphX, CANN).
- **`configure`** only swaps a default provider's options; its position doesn't change. Listing a provider that's not in the default order throws `ArgumentError` instead of being silently ignored.
- A provider in both: **`prefer` wins** and it isn't tried again later.
- **`tryOthers: false`**: only `prefer`, then CPU.
- **CPU is always the last step**, configured through `configure`. In `prefer` it throws: placed first it would take every operator. To run on CPU only, call `appendCPUProvider` directly.
- **Stops at the first provider that succeeds**, then adds CPU. TensorRT also adds CUDA after itself.
- **Skips providers not in the build** by checking `availableProviders()` first.
- **Only `OrtException` means "try the next one".** Bad options throw `ArgumentError`, which is not caught, so a typo isn't hidden by a fallback.
- **Returns `(picked, skipped)`** with a reason for each skip, and is synchronous (no `Future`).
- **`_appendTo` is private**: users only see `appendXProvider(...)` and `appendDefaultProviders(...)`.

### Needs from the rest of the refactor

- A public `OrtException` with ONNX Runtime's code and message (today it's the private `_OrtException`).
- `availableProviders()` must not throw on provider names `OrtProvider` doesn't know (e.g. WebGPU in some builds).

### Trade-offs

| | Typed classes | String maps (#5) |
|---|---|---|
| Autocomplete and IDE docs | yes | no |
| Typo in a key | compile error (`extra`: ONNX Runtime error) | runtime error |
| Values | enums and bools | strings like `'HEURISTIC'`, `'1'` |
| Code to write | ~100 parameters across 13 classes (TensorRT alone ~45) | none |
| ONNX Runtime upgrade | new keys need new parameters; `extra` covers the gap | works immediately |

## Also consider

- **Expose `Get…ProviderOptionsAsString`** (CUDA, TensorRT, ROCm, oneDNN, CANN; already in the 1.22 bindings). Returns every option with its real value from the loaded binary, defaults included. Only works where the provider loads.
- **Options for QNN and XNNPACK**: both take none today, though ONNX Runtime 1.22 supports keys for them.

## Decided against

- **Switching to method channels.** It would mean five native implementations (Kotlin, Swift/ObjC, C++) instead of one Dart layer, slower small calls (every tensor serialized and copied), and per-SDK limits on provider options. FFI plus finalizers, an async-first API and a shared API for web gets the same benefits.
- **One shared options map for all providers.** ONNX Runtime rejects keys it doesn't know (CUDA throws on `trt_fp16_enable`), and keys like `device_id` exist on many providers. Every provider would fail on the others' keys. Each provider gets its own options.

## Related work

| Item | Status | Notes |
|---|---|---|
| #4 ORT 1.22 headers and provider options | PR #5, ready to merge | Maps for every provider, invented flags removed, API 22 required, per-provider docs in `doc/providers/`. |
| Desktop binaries | Done (#6, #7) | Windows, Linux and macOS download from this repo's `onnxruntime-1.22.0` release. |
| Swift Package Manager, macOS | Done (#8, #10) | See `macos_swiftpm.md`. |
| iOS binary | Open (#9) | The `onnxruntime-c` pod's download host is dead; blocks fresh iOS builds and iOS Swift Package Manager. |
| macOS deployment target | To write | The ORT binary targets macOS 13.3; the example targets 12.0. |
| Step 3: new providers | To write | The 6 new headers (ACL, ArmNN, RKNPU, TVM, VSINPU, OpenVINO) plus VitisAI, SNPE, WebGPU, TensorRT-RTX. The by-name ones are about 5 lines each. |
| Flutter web | After this refactor | A `dart:js_interop` implementation on onnxruntime-web behind the shared API; WebNN and WebGPU live there. |

Code snippets are the agreed shape, not final code.
