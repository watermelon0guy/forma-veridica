# sift-wgpu (локальная копия)

Копия крейта `sift-wgpu 0.1.0` с **одной правкой**, без которой GPU-путь
(`GpuSiftV2`, `SiftBackend::WebGpu*`) на нативном Vulkan не работает вообще.

## Что исправлено

`src/gpu_sift_v2.rs`, чтение результатов из GPU. Автор закомментировал опрос
устройства:

```rust
// Native polling usually requires Maintain::Wait but wgpu 25+ might have changed api.
// For now commenting out to avoid IDE errors if Maintain is missing.
// self.device.poll(wgpu::Maintain::Wait);
```

В wgpu 25 API переименован (`Maintain` -> `PollType`). Без явного опроса
`map_async` на native не разрешается никогда: `detect()` зависает навсегда, и
это воспроизводится на всех бэкендах (vulkan/gl) и всех адаптерах. Заменено на:

```rust
let _ = self.device.poll(wgpu::PollType::Wait);
```

## Что осталось неисправленным

Все найденные GPU-точки имеют `octave = 0` (поле не заполняется), и число точек
сильно зависит от `contrast_threshold`: при 0.04 — 496, при 0.01 — 1371,
при 0.001 — 4814 (примерно как у CPU-пути, 4907). Похоже, GPU-детектор считает
только базовую октаву; для нашей задачи это надо проверить отдельно.

## Как обновлять

При обновлении `sift-wgpu` в `Cargo.toml` копию нужно перегенерировать и заново
применить правку. Проверка: `cargo run --release -p lib_cv --example sift_bench`
не должен зависать на строке `[gpu] new() готов`.
