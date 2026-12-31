# AGENTS.md - forma-veridica

## Что это

Rust-workspace для многокамерной (`N >= 2`) калибровки (ChArUco и шахматная доска, `calib-targets`, `vision-calibration`) и поточной 3D-реконструкции траекторий точек (всепаровый SIFT-матчинг, трекинг LK или аффинный IC-GN, нормализованный DLT+LM с 3D-ковариацией `sigma_3d_mm`). Выход - `frame_*.ply`, `tracks.csv`, `summary.yaml`.

## Крейты

| Крейт | Роль |
|---|---|
| `lib_cv` | CV-ядро: детекторы ChArUco/шахматки, калибровка и отчёт качества (`calibration/`), матчинг и триангуляция (`reconstruction.rs`), ROI (`roi.rs`), трекеры (`tracking.rs`, `dic.rs`), видео (`video.rs`) |
| `lib_pipeline` | Оркестрация `run_calibration` / `run_reconstruction` / `preview_frame0_seeds` (`runner.rs`), YAML-конфиги (`config.rs`), проекты (`project.rs`), сводка (`summary.rs`) |
| `lib_ui` | Дизайн-система ("Тёплый вольфрам", IBM Plex, Dark/Light + 5 акцентов, `DESIGN.md`), векторные иконки, 3D-движок и сцена калибровки (`scene3d.rs`), асинхронная синхронизация видео (`video_sync.rs`), редактор ROI-кисти (`roi_editor.rs`), дашборды отчётов |
| `app` (`forma-veridica`) | Единое GUI-приложение (вкладки Мишень / Калибровка / Реконструкция / Просмотр 3D + проекты `project.yaml`) и CLI (`calibrate`, `reconstruct`, `view`) |
| `xtask` | Релизная автоматизация (`cargo xtask package` и `cargo xtask release`, не входит в `default-members`) |

## Сборка и проверки

Окружение описано в `flake.nix` (нужны FFmpeg и libclang; через `direnv` подхватывается автоматически):

```sh
direnv exec . cargo build
direnv exec . cargo test --workspace
direnv exec . cargo clippy --workspace --all-targets
```

GUI-приложения в сессии агента не запускать (нужен дисплей).

## Инварианты и конвенции

- **Семплирование по PTS:** ось времени - фактические кадры камеры 0; границы seek - `[0, duration)`.
- **Без воскрешений:** потерянная камера закрывается для трека навсегда; трек жив при `>= 2` видимых камерах и умирает при провале 3D-гейта.
- **Калибровка:** `CalibrationBundle` хранит экспорт, паспорт (`width×height` по каждой камере) и отчёт качества (holdout + метрология в мм). При сохранении `per_feature_residuals` и `image_manifest` очищаются (лимит `serde_yml` - 65 536 элементов). Реконструкция принимает только `Pinhole + Identity`.
- **Координаты:** не смешивать искажённые пиксели (трекер/детектор) и `undistort_points` (эпиполярка/DLT); Lowe-ratio считается по квадратам (`0.5625 = 0.75²`).
- **Дизайн UI:** канон оформления ("Тёплый вольфрам" × Delta/Zed/Vals, `0px` углы, пунктир и точечные матрицы, 5 акцентов, кастомные виджеты, anti-jitter и антипаттерны) зафиксирован в `DESIGN.md` - сверяться с ним при любых правках в `lib_ui/` и `app/src/`.
- **Релизы и `CHANGELOG.md`:** заметки версий ведутся в `CHANGELOG.md` под заголовками `## [<ver>] - YYYY-MM-DD` с подсекциями `### Русский` и `### English` (без служебных комментариев в файле). Упаковка и публикация на GitHub Releases выполняются через `cargo xtask package` / `cargo xtask release` (поверх `nix build .#windows`): в описание GitHub Release попадают обе секции, а в `manifest.json` для автоапдейтера - `### Русский`.
- **Стиль:** комментарии на русском; в `*.rs` только ASCII-операторы (`<=`, `>=`, `!=`); не использовать кавычки-ёлочки и длинные/средние тире - везде только обычные кавычки `"` и дефисы `-`; короткий английский императив в subject коммита (`<= 50` символов). Не коммитить без запроса пользователя.
