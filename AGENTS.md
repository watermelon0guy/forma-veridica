# AGENTS.md — forma-veridica

## Что это

Rust-workspace для многокамерной (`N >= 2`) калибровки (ChArUco и шахматная доска, `calib-targets`, `vision-calibration`) и поточной 3D-реконструкции траекторий точек (всепаровый SIFT-матчинг, трекинг LK или аффинный IC-GN, нормализованный DLT+LM с 3D-ковариацией `sigma_3d_mm`). Выход — `frame_*.ply`, `tracks.csv`, `summary.yaml`.

## Крейты

| Крейт | Роль |
|---|---|
| `lib_cv` | CV-ядро: детекторы ChArUco/шахматки, калибровка и отчёт качества (`calibration/`), матчинг и триангуляция (`reconstruction.rs`), трекеры (`tracking.rs`, `dic.rs`), видео (`video.rs`) |
| `lib_pipeline` | Оркестрация `run_calibration` / `run_reconstruction` (`runner.rs`), YAML-конфиги (`config.rs`), сводка (`summary.rs`) |
| `calibration_app` | GUI и CLI калибровки и печати мишеней |
| `reconstruction_app` | GUI и CLI 3D-реконструкции |
| `cloud_viewer` | Просмотр `frame_*.ply` как видео с привязкой к `tracks.csv` |
| `lib_ui` | Общие UI-виджеты (egui) |

## Сборка и проверки

Окружение описано в `flake.nix` (нужны FFmpeg и libclang; через `direnv` подхватывается автоматически):

```sh
direnv exec . cargo build
direnv exec . cargo test --workspace
direnv exec . cargo clippy --workspace --all-targets
```

GUI-приложения в сессии агента не запускать (нужен дисплей).

## Инварианты и конвенции

- **Семплирование по PTS:** ось времени — фактические кадры камеры 0; границы seek — `[0, duration)`.
- **Без воскрешений:** потерянная камера закрывается для трека навсегда; трек жив при `>= 2` видимых камерах и умирает при провале 3D-гейта.
- **Калибровка:** `CalibrationBundle` хранит экспорт, паспорт (`width×height` по каждой камере) и отчёт качества (holdout + метрология в мм). При сохранении `per_feature_residuals` и `image_manifest` очищаются (лимит `serde_yml` — 65 536 элементов). Реконструкция принимает только `Pinhole + Identity`.
- **Координаты:** не смешивать искажённые пиксели (трекер/детектор) и `undistort_points` (эпиполярка/DLT); Lowe-ratio считается по квадратам (`0.5625 = 0.75²`).
- **Стиль:** комментарии на русском; в `*.rs` только ASCII-операторы (`<=`, `>=`, `!=`); короткий английский императив в subject коммита (`<= 50` символов). Не коммитить без запроса пользователя.
