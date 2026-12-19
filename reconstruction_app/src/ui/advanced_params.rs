use std::ops::RangeInclusive;

use eframe::egui::{CollapsingHeader, DragValue, Ui, Window};
use lib_cv::dic::IcgnMode;
use lib_pipeline::config::{ReconstructionParams, TrackerKind};

use crate::app::ReconstructionApp;

/// Окно параметров реконструкции. Показывается поверх экрана
/// выравнивания видео, когда `app.advanced_params_open == true`.
pub fn advanced_params_window(app: &mut ReconstructionApp, ui: &Ui) {
    if !app.advanced_params_open {
        return;
    }

    Window::new("Параметры реконструкции")
        .collapsible(false)
        .open(&mut app.advanced_params_open)
        .show(ui.ctx(), |ui| {
            reconstruction_params_ui(&mut app.reconstruction_config.params, ui);
        });
}

fn reconstruction_params_ui(params: &mut ReconstructionParams, ui: &mut Ui) {
    CollapsingHeader::new("Реконструкция")
        .default_open(true)
        .show(ui, |ui| {
            drag_u64(
                ui,
                "Шаг кадров",
                "Обрабатывать каждый N-й кадр видео",
                &mut params.frame_step,
                1..=50,
            );
            drag_f64(
                ui,
                "Эпиполярный порог, px",
                "Максимальное отклонение точки от эпиполярной линии, при котором матч считается валидным",
                &mut params.epipolar_threshold_px,
                0.5..=50.0,
            );
            ui.horizontal(|ui| {
                ui.label("Трекер").on_hover_text(
                    "LK — только сдвиг окна; IC-GN (DIC) — аффинная модель окна с ZNCC",
                );
                ui.selectable_value(&mut params.tracker, TrackerKind::Lk, "LK");
                ui.selectable_value(&mut params.tracker, TrackerKind::Icgn, "IC-GN (DIC)");
            });
            match params.tracker {
                TrackerKind::Lk => {
                    drag_odd_usize(
                        ui,
                        "Окно optical flow, px",
                        "Размер окна поиска Lucas-Kanade (нечётное)",
                        &mut params.lk_window,
                        3..=31,
                    );
                    drag_usize(
                        ui,
                        "Итераций optical flow",
                        "Максимальное число итераций уточнения положения точки",
                        &mut params.lk_max_iterations,
                        1..=100,
                    );
                    drag_usize(
                        ui,
                        "Уровней пирамиды",
                        "Число уровней пирамиды изображений для optical flow",
                        &mut params.lk_pyramid_levels,
                        1..=8,
                    );
                }
                TrackerKind::Icgn => {
                    icgn_params_ui(&mut params.icgn, ui);
                }
            }
            drag_f32(
                ui,
                "Мин. уверенность точки",
                "Точки облака с уверенностью ниже порога отбрасываются",
                &mut params.min_confidence,
                0.0..=1.0,
            );
        });
}

fn icgn_params_ui(icgn: &mut lib_cv::dic::IcgnParams, ui: &mut Ui) {
    ui.horizontal(|ui| {
        ui.label("Режим опоры").on_hover_text(
            "Reference — опора меняется на прошлый кадр при падении ZNCC; \
             Chain — опора всегда прошлый кадр",
        );
        ui.selectable_value(&mut icgn.mode, IcgnMode::Reference, "Reference");
        ui.selectable_value(&mut icgn.mode, IcgnMode::Chain, "Chain");
    });
    drag_i32(
        ui,
        "Радиус окна IC-GN, px",
        "Полуразмер опорного окна (окно 2r+1)",
        &mut icgn.window_radius,
        3..=64,
    );
    drag_i32(
        ui,
        "Радиус перебора, px",
        "Радиус грубого перебора целых сдвигов при неудаче IC-GN",
        &mut icgn.search_radius,
        0..=64,
    );
    drag_f64(
        ui,
        "Порог ZNCC отказа",
        "Измерение ниже этого ZNCC считается провалом",
        &mut icgn.z_fail,
        0.01..=0.99,
    );
    drag_f64(
        ui,
        "Порог ZNCC смены опоры",
        "При ZNCC ниже порога опора в режиме Reference обновляется на прошлый кадр",
        &mut icgn.z_update,
        0.01..=1.0,
    );
    if icgn.z_update < icgn.z_fail {
        icgn.z_update = icgn.z_fail;
    }
    drag_usize(
        ui,
        "Макс. итераций IC-GN",
        "Максимальное число итераций обратного композиционного Гаусса-Ньютона",
        &mut icgn.max_iterations,
        1..=200,
    );
    drag_f64(
        ui,
        "Мин. отрыв пика",
        "Минимальный отрыв лучшего пика перебора от второго; защита от периодической текстуры",
        &mut icgn.min_peak_margin,
        0.0..=0.99,
    );
}

fn drag_i32(ui: &mut Ui, label: &str, hint: &str, value: &mut i32, range: RangeInclusive<i32>) {
    ui.horizontal(|ui| {
        ui.label(label).on_hover_text(hint);
        ui.add(DragValue::new(value).range(range));
    });
}

fn drag_f32(ui: &mut Ui, label: &str, hint: &str, value: &mut f32, range: RangeInclusive<f32>) {
    ui.horizontal(|ui| {
        ui.label(label).on_hover_text(hint);
        ui.add(DragValue::new(value).range(range).speed(0.05));
    });
}

fn drag_f64(ui: &mut Ui, label: &str, hint: &str, value: &mut f64, range: RangeInclusive<f64>) {
    ui.horizontal(|ui| {
        ui.label(label).on_hover_text(hint);
        ui.add(DragValue::new(value).range(range).speed(0.05));
    });
}

fn drag_u64(ui: &mut Ui, label: &str, hint: &str, value: &mut u64, range: RangeInclusive<u64>) {
    ui.horizontal(|ui| {
        ui.label(label).on_hover_text(hint);
        ui.add(DragValue::new(value).range(range));
    });
}

fn drag_usize(
    ui: &mut Ui,
    label: &str,
    hint: &str,
    value: &mut usize,
    range: RangeInclusive<usize>,
) {
    ui.horizontal(|ui| {
        ui.label(label).on_hover_text(hint);
        ui.add(DragValue::new(value).range(range));
    });
}

/// DragValue для значения, которое обязано быть нечётным (например, окно LK).
/// Чётное значение, введённое пользователем, сдвигается вниз к ближайшему нечётному.
fn drag_odd_usize(
    ui: &mut Ui,
    label: &str,
    hint: &str,
    value: &mut usize,
    range: RangeInclusive<usize>,
) {
    ui.horizontal(|ui| {
        ui.label(label).on_hover_text(hint);
        let response = ui.add(DragValue::new(value).range(range));
        if response.changed() && *value % 2 == 0 {
            *value = (*value).saturating_sub(1).max(3);
        }
    });
}
