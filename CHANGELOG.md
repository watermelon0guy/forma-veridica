# Changelog / История изменений

## [0.2.0] - 2026-12-31

### Русский

#### Добавлено

- **Единое приложение `forma-veridica` (GUI + CLI):** 4 рабочие вкладки - "Мишень" (конструктор ChArUco и шахматной доски с превью, расчётом физических габаритов и экспортом PNG 300 DPI / SVG), "Калибровка", "Реконструкция" и "Просмотр 3D", менеджер проектов (`project.yaml`) и CLI-подкоманды `calibrate`, `reconstruct`, `view`, `update`.
- **Дизайн-система "Тёплый вольфрам":** тёмная и светлая темы, 5 акцентных пресетов, встроенные шрифты IBM Plex, кастомные векторные иконки и прецизионные контролы.
- **Многокамерная калибровка (`N >= 2`):** поддержка мишеней ChArUco и шахматной доски, камер с разнородными разрешениями, паспорта калибровки (`width×height`), holdout-валидации, метрологии в миллиметрах, интерактивной 3D-сцены стенда и дашборда отчёта качества.
- **Поточная 3D-реконструкция траекторий (`N >= 2` камер):** синхронизация по PTS камеры 0, всепаровый SIFT-матчинг, трекеры Lucas-Kanade (LK) и аффинный IC-GN (DIC), интерактивный редактор полигональных ROI-масок и превью сидов на кадре 0, нормализованная триангуляция DLT+LM с оценкой 3D-ковариации (`sigma_3d_mm`), экспорт `frame_*.ply`, `tracks.csv` и `summary.yaml`.
- **Интерактивный 3D-просмотрщик облаков точек:** воспроизведение последовательностей `frame_*.ply`, аналитические раскраски (`Цвет`, `Глубина Z`, `σ_3D`, `Уверенность`, `|ΔX|`), отображение 3D-траекторий и выбор точки кликом, наложение видео камер `0..N-1` и кликабельная полоса графиков метрик из `summary.yaml`.
- **Встроенный хостинг-агностичный автоапдейтер (фича `self-update`):** фоновая проверка и установка обновлений в GUI и CLI (`forma-veridica update`), проверка контрольной суммы SHA-256 по HTTPS, распаковка `zstd` с защитой от архивных бомб и блокировка перезапуска при активном расчёте или несохранённых изменениях в проекте.
- **Кросс-сборка Windows и релизная автоматизация:** воспроизводимая сборка статического `forma-veridica.exe` через Nix (`nix build .#windows` и `nix build .#windows-no-updater`) с минимальным статическим FFmpeg (белый список видеодемуксеров и декодеров камер), релизным профилем `[profile.release]` (`lto = "thin"`, `codegen-units = 1`, `strip = "symbols"`) и скриптами упаковки и публикации релизов.

#### Изменено

- **Унификация утилит:** отдельные устаревшие приложения (`calibration_app`, `reconstruction_app`, `cloud_viewer`, `generate_calibration_pattern`) объединены в единый бинарь `forma-veridica`.
- **Переносимые настройки (`state.yaml`):** добавлена атомарная запись файла настроек и разрешение пути на Windows через `APPDATA` и `USERPROFILE` (с приоритетом абсолютного `XDG_CONFIG_HOME`), а также сохранение выбранного акцента и состояния автопроверки обновлений.

#### Исправлено

- **Детектор ChArUco и решатель калибровки:** исправлены обработка поворотов доски, порядок декодирования маркеров, фильтрация углов и пошаговая калибровка с переиндексацией видов.
- **Эпиполярный матчинг, трекинг и видео:** переведён матчинг на симметричное расстояние Сэмпсона и взаимную проверку пар, обеспечено безвозвратное закрытие трека при провале 3D-гейта, исправлена обработка пропусков PTS и lookahead при воспроизведении видео.

### English

#### Added

- **Unified `forma-veridica` application (GUI + CLI):** 4 workflow tabs - Target (ChArUco and chessboard designer with preview, physical dimensions, and 300 DPI PNG / SVG export), Calibration, Reconstruction, and 3D Viewer - plus `project.yaml` project management and CLI subcommands (`calibrate`, `reconstruct`, `view`, `update`).
- **"Warm Tungsten" UI design system:** dark and light themes, 5 accent presets, bundled IBM Plex fonts, custom vector icons, and precision controls.
- **Multi-camera (`N >= 2`) calibration:** ChArUco and chessboard targets, heterogeneous camera resolutions, calibration passport (`width×height`), holdout validation, millimeter-scale metrology, interactive 3D rig scene, and quality report dashboard.
- **Streaming 3D trajectory reconstruction (`N >= 2` cameras):** camera-0 PTS timeline synchronization, all-pairs SIFT matching, Lucas-Kanade (LK) and affine IC-GN (DIC) trackers, interactive polygonal ROI mask editor with frame-0 seed preview, normalized DLT+LM triangulation with 3D covariance estimation (`sigma_3d_mm`), and export to `frame_*.ply`, `tracks.csv`, and `summary.yaml`.
- **Interactive 3D point cloud viewer:** `frame_*.ply` sequence playback, analytical color modes (RGB color, depth `Z`, `σ_3D`, confidence, `|ΔX|`), 3D track trajectories and point picking, camera `0..N-1` video overlay, and clickable `summary.yaml` metric charts.
- **Built-in hosting-agnostic self-updater (`self-update` Cargo feature):** background update checks and installation in GUI and CLI (`forma-veridica update`), HTTPS download with SHA-256 verification, Zstd decompression with bomb protection, and restart guard during active computations or unsaved project changes.
- **Reproducible Windows cross-compilation and release automation:** Nix-built static `forma-veridica.exe` (`nix build .#windows` and `nix build .#windows-no-updater`) with minimal static FFmpeg (allowlisted camera video codecs), `[profile.release]` optimization (`lto = "thin"`, `codegen-units = 1`, `strip = "symbols"`), and release packaging/publishing scripts.

#### Changed

- **Unified binary:** replaced legacy standalone applications (`calibration_app`, `reconstruction_app`, `cloud_viewer`, `generate_calibration_pattern`) with the single `forma-veridica` executable.
- **Portable user settings (`state.yaml`):** added atomic writes and Windows path resolution via `APPDATA` and `USERPROFILE` (respecting absolute `XDG_CONFIG_HOME`), along with persisting accent preset and update-check state.

#### Fixed

- **ChArUco detection and calibration solver:** fixed board rotation handling, marker decoding order, corner filtering, and stepwise calibration view-index remapping.
- **Epipolar matching, tracking, and video playback:** switched to symmetric Sampson distance and mutual 2-way seed matching, enforced permanent track closure on 3D gate failures, and fixed PTS gap and lookahead handling in video playback.
