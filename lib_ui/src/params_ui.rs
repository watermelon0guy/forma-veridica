//! Строгие инспекторы параметров калибровки и реконструкции.
//!
//! Принцип анти-перегрузки: 4–6 основных параметров всегда открыты наверху,
//! инженерные настройки свёрнуты в аккуратные секции со счётчиком отличий
//! от значений по умолчанию и кнопкой сброса.

use std::ops::RangeInclusive;

use eframe::egui::{Align, DragValue, Layout, Ui, vec2};
use lib_cv::calibration::{DatasetParams, DetectionParams, SolverParams};
use lib_cv::dic::{IcgnMode, IcgnParams};
use lib_pipeline::config::{
    CalibrationConfig, ReconstructionParams, SamplingParams, TrackerKind,
};

use crate::theme::{
    Palette, caption, collapsing_section, inspector_section_label, muted, segment_button,
    segmented_track,
};

// ============================================================================
// Инспектор параметров калибровки
// ============================================================================

/// Считает число инженерных параметров калибровки, отличающихся от дефолтных.
fn count_modified_calibration_advanced(cfg: &CalibrationConfig) -> usize {
    let mut n = 0usize;
    let s_def = SamplingParams::default();
    if (cfg.sampling.pair_search_frames - s_def.pair_search_frames).abs() > 1e-6 {
        n += 1;
    }
    if (cfg.sampling.max_pair_skew_ms - s_def.max_pair_skew_ms).abs() > 1e-6 {
        n += 1;
    }
    let d_def = DatasetParams::default();
    if cfg.dataset.min_cameras_per_frame != d_def.min_cameras_per_frame {
        n += 1;
    }
    let slv_def = SolverParams::default();
    if (cfg.solver.max_reproj_error - slv_def.max_reproj_error).abs() > 1e-6 {
        n += 1;
    }
    if cfg.solver.min_points_per_view != slv_def.min_points_per_view {
        n += 1;
    }
    if cfg.solver.remove_sparse_views != slv_def.remove_sparse_views {
        n += 1;
    }
    if cfg.charuco_board.is_some() {
        let det = &cfg.detection;
        let dd = DetectionParams::default();
        if (det.border_px - dd.border_px).abs() > 1e-5 {
            n += 1;
        }
        if (det.min_size_rel - dd.min_size_rel).abs() > 1e-5 {
            n += 1;
        }
        if (det.max_size_rel - dd.max_size_rel).abs() > 1e-5 {
            n += 1;
        }
        if det.refine_window_px != dd.refine_window_px {
            n += 1;
        }
        if det.refine_iterations != dd.refine_iterations {
            n += 1;
        }
        if (det.refine_epsilon - dd.refine_epsilon).abs() > 1e-5 {
            n += 1;
        }
        if (det.min_border_score - dd.min_border_score).abs() > 1e-5 {
            n += 1;
        }
        if det.min_markers_per_corner != dd.min_markers_per_corner {
            n += 1;
        }
        if (det.corner_border_margin_px - dd.corner_border_margin_px).abs() > 1e-5 {
            n += 1;
        }
    }
    n
}

/// Рисует параметры калибровки в правой панели инспектора.
/// Возвращает `true`, если изменились параметры детекции (нужно обновить подсветку мишени).
pub fn show_calibration_params(ui: &mut Ui, p: &Palette, cfg: &mut CalibrationConfig) -> bool {
    let mut detection_changed = false;
    let is_charuco = cfg.charuco_board.is_some();

    inspector_section_label(ui, p, "Основные параметры", 0);
    ui.add_space(4.0);

    param_u64(
        ui,
        p,
        "Шаг кадров",
        "Обрабатывать каждый N-й кадр опорной камеры",
        &mut cfg.frame_step,
        1..=120,
        "",
    );
    param_f32(
        ui,
        p,
        "Фильтр статики",
        "Минимальное смещение доски между видами; 0 отключает фильтр статичных дублей",
        &mut cfg.dataset.min_board_motion_px,
        0.0..=50.0,
        0.2,
        " px",
    );
    param_usize(
        ui,
        p,
        "Мин. углов на камеру",
        "Минимальное число углов мишени на камеру для приёмки вида",
        &mut cfg.dataset.min_corners_per_view,
        4..=100,
        "",
    );

    ui.add_space(8.0);
    let mod_count = count_modified_calibration_advanced(cfg);
    inspector_section_label(ui, p, "Расширенные", mod_count);
    ui.add_space(2.0);

    collapsing_section(
        ui,
        p,
        "calib_sampling_section",
        "Синхронизация кадров (sampling)",
        false,
        |ui| {
            sampling_params_ui(ui, p, &mut cfg.sampling);
        },
    );

    collapsing_section(
        ui,
        p,
        "calib_solver_section",
        "Отбор и солвер",
        false,
        |ui| {
            let max_cams = cfg.cameras.len().max(2);
            param_usize(
                ui,
                p,
                "Мин. камер на вид",
                "Минимальное число камер, видящих доску одновременно, для rig-вида",
                &mut cfg.dataset.min_cameras_per_frame,
                2..=max_cams,
                "",
            );
            param_f64(
                ui,
                p,
                "Порог репроекции",
                "Точки с ошибкой перепроекции выше порога отбрасываются в солвере",
                &mut cfg.solver.max_reproj_error,
                0.1..=10.0,
                0.05,
                " px",
            );
            param_usize(
                ui,
                p,
                "Мин. точек на вид",
                "Минимальное число точек после фильтрации выбросов",
                &mut cfg.solver.min_points_per_view,
                4..=60,
                "",
            );
            ui.checkbox(&mut cfg.solver.remove_sparse_views, "Удалять разреженные виды")
                .on_hover_text("Отбрасывать вид целиком, если после фильтрации осталось мало точек");
        },
    );

    if is_charuco {
        collapsing_section(
            ui,
            p,
            "calib_charuco_det_section",
            "Детекция ChArUco",
            false,
            |ui| {
                let d = &mut cfg.detection;
                detection_changed |= param_f32(
                    ui,
                    p,
                    "Отступ от края",
                    "Маркеры ближе этого расстояния к краю кадра отбрасываются",
                    &mut d.border_px,
                    0.0..=50.0,
                    0.2,
                    " px",
                );
                detection_changed |= param_f32(
                    ui,
                    p,
                    "Мин. размер маркера",
                    "Нижняя граница периметра маркера относительно медианного",
                    &mut d.min_size_rel,
                    0.1..=1.0,
                    0.02,
                    "",
                );
                detection_changed |= param_f32(
                    ui,
                    p,
                    "Макс. размер маркера",
                    "Верхняя граница периметра маркера относительно медианного",
                    &mut d.max_size_rel,
                    1.0..=3.0,
                    0.02,
                    "",
                );
                detection_changed |= param_u32(
                    ui,
                    p,
                    "Окно уточнения углов",
                    "Радиус окна cornerSubPix",
                    &mut d.refine_window_px,
                    1..=20,
                    " px",
                );
                detection_changed |= param_usize(
                    ui,
                    p,
                    "Итераций уточнения",
                    "Максимальное число итераций cornerSubPix",
                    &mut d.refine_iterations,
                    1..=100,
                    "",
                );
                detection_changed |= param_f32(
                    ui,
                    p,
                    "Точность уточнения",
                    "Критерий остановки cornerSubPix",
                    &mut d.refine_epsilon,
                    0.001..=1.0,
                    0.005,
                    "",
                );
                detection_changed |= param_f32(
                    ui,
                    p,
                    "Чистота границы",
                    "Минимальный score границы маркера при декодировании",
                    &mut d.min_border_score,
                    0.0..=1.0,
                    0.02,
                    "",
                );
                detection_changed |= param_usize(
                    ui,
                    p,
                    "Мин. маркеров на угол",
                    "Число соседних маркеров для интерполяции угла",
                    &mut d.min_markers_per_corner,
                    1..=4,
                    "",
                );
                detection_changed |= param_f32(
                    ui,
                    p,
                    "Отступ углов от края",
                    "Углы ближе этого расстояния к краю кадра отбрасываются",
                    &mut d.corner_border_margin_px,
                    0.0..=20.0,
                    0.2,
                    " px",
                );
            },
        );
    }

    if mod_count > 0 {
        ui.add_space(4.0);
        if ui
            .small_button("Сбросить расширенные по умолчанию")
            .clicked()
        {
            cfg.sampling = SamplingParams::default();
            let keep_motion = cfg.dataset.min_board_motion_px;
            let keep_corners = cfg.dataset.min_corners_per_view;
            cfg.dataset = DatasetParams {
                min_board_motion_px: keep_motion,
                min_corners_per_view: keep_corners,
                ..DatasetParams::default()
            };
            let keep_fix = cfg.solver.fix_camera.clone();
            cfg.solver = SolverParams {
                fix_camera: keep_fix,
                ..SolverParams::default()
            };
            cfg.detection = DetectionParams::default();
            detection_changed = true;
        }
    }

    detection_changed
}

// ============================================================================
// Инспектор параметров реконструкции
// ============================================================================

fn count_modified_reconstruction_advanced(params: &ReconstructionParams) -> usize {
    let def = ReconstructionParams::default();
    let mut n = 0usize;
    if (params.epipolar_threshold_px - def.epipolar_threshold_px).abs() > 1e-6 {
        n += 1;
    }
    if (params.seed_band_px - def.seed_band_px).abs() > 1e-6 {
        n += 1;
    }
    if (params.seed_ratio - def.seed_ratio).abs() > 1e-5 {
        n += 1;
    }
    if (params.sampling.pair_search_frames - def.sampling.pair_search_frames).abs() > 1e-6 {
        n += 1;
    }
    if (params.sampling.max_pair_skew_ms - def.sampling.max_pair_skew_ms).abs() > 1e-6 {
        n += 1;
    }
    match params.tracker {
        TrackerKind::Lk => {
            if params.lk_window != def.lk_window {
                n += 1;
            }
            if params.lk_max_iterations != def.lk_max_iterations {
                n += 1;
            }
            if params.lk_pyramid_levels != def.lk_pyramid_levels {
                n += 1;
            }
            if (params.anchor_fb_threshold_px - def.anchor_fb_threshold_px).abs() > 1e-5 {
                n += 1;
            }
            if (params.anchor_lk_error_max - def.anchor_lk_error_max).abs() > 1e-5 {
                n += 1;
            }
        }
        TrackerKind::Icgn => {
            let ic = &params.icgn;
            let id = IcgnParams::default();
            if ic.mode != id.mode {
                n += 1;
            }
            if ic.window_radius != id.window_radius {
                n += 1;
            }
            if ic.search_radius != id.search_radius {
                n += 1;
            }
            if (ic.z_fail - id.z_fail).abs() > 1e-6 {
                n += 1;
            }
            if (ic.z_update - id.z_update).abs() > 1e-6 {
                n += 1;
            }
            if ic.max_iterations != id.max_iterations {
                n += 1;
            }
            if (ic.min_peak_margin - id.min_peak_margin).abs() > 1e-6 {
                n += 1;
            }
        }
    }
    n
}

/// Рисует параметры реконструкции в правой панели инспектора.
/// Возвращает `true`, если пользователь изменил хотя бы один параметр.
pub fn show_reconstruction_params(ui: &mut Ui, p: &Palette, params: &mut ReconstructionParams) -> bool {
    let mut changed = false;
    inspector_section_label(ui, p, "Основные параметры", 0);
    ui.add_space(4.0);

    // Сегментированный переключатель трекера IC-GN / LK.
    ui.horizontal(|ui| {
        ui.label(muted("Трекер", p)).on_hover_text(
            "IC-GN (DIC) — аффинный корреляционный трекер (рекомендуется); LK — оптический поток сдвига",
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            segmented_track(ui, p, |ui| {
                if segment_button(ui, p, params.tracker == TrackerKind::Icgn, "IC-GN (DIC)")
                    .clicked()
                {
                    params.tracker = TrackerKind::Icgn;
                    changed = true;
                }
                if segment_button(ui, p, params.tracker == TrackerKind::Lk, "LK").clicked() {
                    params.tracker = TrackerKind::Lk;
                    changed = true;
                }
            });
        });
    });

    changed |= param_u64(
        ui,
        p,
        "Шаг кадров",
        "Обрабатывать каждый N-й кадр опорной камеры",
        &mut params.frame_step,
        1..=200,
        "",
    );

    // Коридор глубин Z камеры 0 (в мм).
    let mut depth_enabled = params.depth_min_mm > 0.0 || params.depth_max_mm > 0.0;
    ui.horizontal(|ui| {
        if ui
            .checkbox(&mut depth_enabled, "Коридор глубин Z")
            .on_hover_text("Отбрасывать 3D-точки вне рабочего диапазона расстояний от камеры 0")
            .changed()
        {
            changed = true;
            if depth_enabled {
                if params.depth_min_mm <= 0.0 {
                    params.depth_min_mm = 50.0;
                }
                if params.depth_max_mm <= params.depth_min_mm {
                    params.depth_max_mm = params.depth_min_mm + 300.0;
                }
            } else {
                params.depth_min_mm = 0.0;
                params.depth_max_mm = 0.0;
            }
        }
    });
    if depth_enabled {
        ui.horizontal(|ui| {
            ui.label(caption("от", p));
            changed |= ui.add(
                DragValue::new(&mut params.depth_min_mm)
                    .range(0.0..=50_000.0)
                    .speed(1.0)
                    .suffix(" мм"),
            ).changed();
            ui.label(caption("до", p));
            changed |= ui.add(
                DragValue::new(&mut params.depth_max_mm)
                    .range(0.0..=50_000.0)
                    .speed(1.0)
                    .suffix(" мм"),
            ).changed();
        });
        if params.depth_min_mm > 0.0
            && params.depth_max_mm > 0.0
            && params.depth_min_mm >= params.depth_max_mm
        {
            ui.colored_label(p.err, "Минимум глубины должен быть меньше максимума");
        }
    }

    changed |= param_f32(
        ui,
        p,
        "Мин. уверенность",
        "Точки облака с уверенностью триангуляции ниже порога отбрасываются",
        &mut params.min_confidence,
        0.0..=1.0,
        0.01,
        "",
    );

    ui.add_space(8.0);
    let mod_count = count_modified_reconstruction_advanced(params);
    inspector_section_label(ui, p, "Расширенные", mod_count);
    ui.add_space(2.0);

    collapsing_section(
        ui,
        p,
        "recon_seed_epipolar_section",
        "Матчинг сидов и эпиполярка",
        false,
        |ui| {
            changed |= param_f64(
                ui,
                p,
                "Эпиполярный гейт",
                "Максимальное отклонение трека от эпиполярной линии",
                &mut params.epipolar_threshold_px,
                0.5..=50.0,
                0.2,
                " px",
            );
            changed |= param_f64(
                ui,
                p,
                "Полоса сидов",
                "Полуширина эпиполярной полосы для поиска SIFT-пар на кадре 0 (< 7 px)",
                &mut params.seed_band_px,
                0.5..=6.9,
                0.1,
                " px",
            );
            changed |= param_f32(
                ui,
                p,
                "Lowe ratio (квадрат)",
                "Порог уникальности дескриптора по квадратам расстояний (0.5625 = 0.75²)",
                &mut params.seed_ratio,
                0.1..=0.98,
                0.01,
                "",
            );
        },
    );

    let tracker_title = match params.tracker {
        TrackerKind::Icgn => "Настройки IC-GN (DIC)",
        TrackerKind::Lk => "Настройки Lucas-Kanade",
    };
    collapsing_section(
        ui,
        p,
        "recon_tracker_section",
        tracker_title,
        false,
        |ui| match params.tracker {
            TrackerKind::Icgn => {
                let ic = &mut params.icgn;
                ui.horizontal(|ui| {
                    ui.label(muted("Опора", p)).on_hover_text(
                        "Reference — опора обновляется при падении ZNCC; Chain — всегда прошлый кадр",
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        segmented_track(ui, p, |ui| {
                            if segment_button(
                                ui,
                                p,
                                ic.mode == IcgnMode::Reference,
                                "Reference",
                            )
                            .clicked()
                            {
                                ic.mode = IcgnMode::Reference;
                                changed = true;
                            }
                            if segment_button(ui, p, ic.mode == IcgnMode::Chain, "Chain").clicked()
                            {
                                ic.mode = IcgnMode::Chain;
                                changed = true;
                            }
                        });
                    });
                });
                changed |= param_i32(
                    ui,
                    p,
                    "Радиус окна",
                    "Полуразмер опорного окна (окно 2r+1)",
                    &mut ic.window_radius,
                    3..=64,
                    " px",
                );
                changed |= param_i32(
                    ui,
                    p,
                    "Радиус перебора",
                    "Грубый поиск целых сдвигов при промахе IC-GN",
                    &mut ic.search_radius,
                    0..=64,
                    " px",
                );
                changed |= param_f64(
                    ui,
                    p,
                    "Порог ZNCC отказа",
                    "Корреляция ниже порога считается потерей точки",
                    &mut ic.z_fail,
                    0.05..=0.99,
                    0.01,
                    "",
                );
                changed |= param_f64(
                    ui,
                    p,
                    "Порог ZNCC опоры",
                    "При падении ZNCC ниже порога опора обновляется на прошлый кадр",
                    &mut ic.z_update,
                    0.05..=1.0,
                    0.01,
                    "",
                );
                if ic.z_update < ic.z_fail {
                    ic.z_update = ic.z_fail;
                }
                changed |= param_usize(
                    ui,
                    p,
                    "Макс. итераций",
                    "Лимит итераций Гаусса-Ньютона",
                    &mut ic.max_iterations,
                    1..=200,
                    "",
                );
                changed |= param_f64(
                    ui,
                    p,
                    "Отрыв пика",
                    "Минимальный отрыв лучшего пика от второго (защита от периодических текстур)",
                    &mut ic.min_peak_margin,
                    0.0..=0.95,
                    0.01,
                    "",
                );
            }
            TrackerKind::Lk => {
                ui.horizontal(|ui| {
                    ui.label(muted("Окно LK", p))
                        .on_hover_text("Нечётный размер окна оптического потока");
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let resp = ui.add(
                            DragValue::new(&mut params.lk_window)
                                .range(3..=31)
                                .suffix(" px"),
                        );
                        if resp.changed() {
                            changed = true;
                            if params.lk_window.is_multiple_of(2) {
                                params.lk_window = params.lk_window.saturating_sub(1).max(3);
                            }
                        }
                    });
                });
                changed |= param_usize(
                    ui,
                    p,
                    "Итераций LK",
                    "Максимальное число итераций уточнения",
                    &mut params.lk_max_iterations,
                    1..=100,
                    "",
                );
                changed |= param_usize(
                    ui,
                    p,
                    "Уровней пирамиды",
                    "Глубина пирамиды изображений",
                    &mut params.lk_pyramid_levels,
                    1..=8,
                    "",
                );
                changed |= param_f32(
                    ui,
                    p,
                    "Порог прям.-обр. (FB)",
                    "Максимальное расхождение прямого и обратного прохода LK",
                    &mut params.anchor_fb_threshold_px,
                    0.1..=10.0,
                    0.05,
                    " px",
                );
                changed |= param_f32(
                    ui,
                    p,
                    "Макс. фотометр. ошибка",
                    "Порог среднего остатка яркости окна; 0 — выключено",
                    &mut params.anchor_lk_error_max,
                    0.0..=255.0,
                    0.5,
                    "",
                );
            }
        },
    );

    collapsing_section(
        ui,
        p,
        "recon_sampling_section",
        "Синхронизация кадров (sampling)",
        false,
        |ui| {
            changed |= sampling_params_ui(ui, p, &mut params.sampling);
        },
    );

    if mod_count > 0 {
        ui.add_space(4.0);
        if ui
            .small_button("Сбросить расширенные по умолчанию")
            .clicked()
        {
            let def = ReconstructionParams::default();
            params.epipolar_threshold_px = def.epipolar_threshold_px;
            params.seed_band_px = def.seed_band_px;
            params.seed_ratio = def.seed_ratio;
            params.sampling = def.sampling;
            params.lk_window = def.lk_window;
            params.lk_max_iterations = def.lk_max_iterations;
            params.lk_pyramid_levels = def.lk_pyramid_levels;
            params.anchor_fb_threshold_px = def.anchor_fb_threshold_px;
            params.anchor_lk_error_max = def.anchor_lk_error_max;
            params.icgn = def.icgn;
            changed = true;
        }
    }
    changed
}

fn sampling_params_ui(ui: &mut Ui, p: &Palette, s: &mut SamplingParams) -> bool {
    let mut changed = false;
    changed |= param_f64(
        ui,
        p,
        "Окно поиска пары",
        "Радиус поиска парного кадра в кадрах номинального FPS",
        &mut s.pair_search_frames,
        0.5..=20.0,
        0.1,
        " кадр.",
    );
    changed |= param_f64(
        ui,
        p,
        "Макс. скос времени",
        "Порог приёмки пары кадров разных камер по разнице PTS",
        &mut s.max_pair_skew_ms,
        1.0..=500.0,
        1.0,
        " мс",
    );
    changed
}

// --- Выровненные строки параметров (подпись слева, поле справа) ---

#[allow(clippy::too_many_arguments)]
fn param_f32(
    ui: &mut Ui,
    p: &Palette,
    label: &str,
    hint: &str,
    value: &mut f32,
    range: RangeInclusive<f32>,
    speed: f64,
    suffix: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(muted(label, p)).on_hover_text(hint);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            changed = ui
                .add_sized(
                    vec2(72.0, 22.0),
                    DragValue::new(value).range(range).speed(speed).suffix(suffix),
                )
                .changed();
        });
    });
    changed
}

#[allow(clippy::too_many_arguments)]
fn param_f64(
    ui: &mut Ui,
    p: &Palette,
    label: &str,
    hint: &str,
    value: &mut f64,
    range: RangeInclusive<f64>,
    speed: f64,
    suffix: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(muted(label, p)).on_hover_text(hint);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            changed = ui
                .add_sized(
                    vec2(72.0, 22.0),
                    DragValue::new(value).range(range).speed(speed).suffix(suffix),
                )
                .changed();
        });
    });
    changed
}

fn param_u32(
    ui: &mut Ui,
    p: &Palette,
    label: &str,
    hint: &str,
    value: &mut u32,
    range: RangeInclusive<u32>,
    suffix: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(muted(label, p)).on_hover_text(hint);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            changed = ui
                .add_sized(
                    vec2(72.0, 22.0),
                    DragValue::new(value).range(range).suffix(suffix),
                )
                .changed();
        });
    });
    changed
}

fn param_u64(
    ui: &mut Ui,
    p: &Palette,
    label: &str,
    hint: &str,
    value: &mut u64,
    range: RangeInclusive<u64>,
    suffix: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(muted(label, p)).on_hover_text(hint);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            changed = ui
                .add_sized(
                    vec2(72.0, 22.0),
                    DragValue::new(value).range(range).suffix(suffix),
                )
                .changed();
        });
    });
    changed
}

fn param_i32(
    ui: &mut Ui,
    p: &Palette,
    label: &str,
    hint: &str,
    value: &mut i32,
    range: RangeInclusive<i32>,
    suffix: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(muted(label, p)).on_hover_text(hint);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            changed = ui
                .add_sized(
                    vec2(72.0, 22.0),
                    DragValue::new(value).range(range).suffix(suffix),
                )
                .changed();
        });
    });
    changed
}

fn param_usize(
    ui: &mut Ui,
    p: &Palette,
    label: &str,
    hint: &str,
    value: &mut usize,
    range: RangeInclusive<usize>,
    suffix: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(muted(label, p)).on_hover_text(hint);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            changed = ui
                .add_sized(
                    vec2(72.0, 22.0),
                    DragValue::new(value).range(range).suffix(suffix),
                )
                .changed();
        });
    });
    changed
}
