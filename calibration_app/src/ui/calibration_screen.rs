use eframe::egui::{CentralPanel, Color32, ProgressBar, RichText, ScrollArea, Ui};

use crate::app::{CalibrationApp, CalibrationStep};
use lib_cv::calibration::{
    CalibrationQualityReport, QualityStatus, save_calibration_bundle,
};

use std::sync::mpsc::TryRecvError;

fn status_color(status: QualityStatus) -> Color32 {
    match status {
        QualityStatus::Ok => Color32::from_rgb(46, 160, 67),
        QualityStatus::Warn => Color32::from_rgb(210, 150, 0),
        QualityStatus::Fail => Color32::from_rgb(200, 50, 50),
    }
}

fn fmt_reproj(reproj: &Option<lib_cv::calibration::ReprojSummary>) -> String {
    match reproj {
        Some(reproj) => format!(
            "median {:.3}, p95 {:.3}, max {:.3} px (n={})",
            reproj.median, reproj.p95, reproj.max, reproj.count
        ),
        None => "нет данных".to_owned(),
    }
}

fn draw_quality_report(ui: &mut Ui, report: &CalibrationQualityReport) {
    let color = status_color(report.status);
    ui.label(
        RichText::new(format!(" {} ", report.status.label_ru()))
            .color(Color32::WHITE)
            .background_color(color)
            .strong()
            .size(20.0),
    );
    ui.add_space(4.0);
    ui.label(format!(
        "Видов рига: {}; сэмплов: {} (пропущено по гэпам: {}, статичных: {}); база: {}",
        report.rig_views_used,
        report.samples_processed,
        report.samples_skipped_gap,
        report.samples_skipped_static,
        report
            .baseline_mm
            .map(|value| format!("{value:.2} мм"))
            .unwrap_or_else(|| "н/д".to_owned()),
    ));
    ui.label(format!(
        "Репроекция рига: {}",
        fmt_reproj(&report.rig_reproj)
    ));

    ui.add_space(4.0);
    ui.label(RichText::new("Проверки").strong());
    for check in &report.checks {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("[{}]", check.status.label_ru()))
                    .color(status_color(check.status))
                    .strong(),
            );
            ui.label(format!("{}: {}", check.name, check.message));
        });
    }

    ui.add_space(4.0);
    ui.label(RichText::new("Камеры").strong());
    for camera in &report.per_camera {
        ui.group(|ui| {
            ui.label(
                RichText::new(format!(
                    "Камера {}: видов {}, углов {}",
                    camera.camera_index, camera.views, camera.corners
                ))
                .strong(),
            );
            ui.label(format!("Репроекция: {}", fmt_reproj(&camera.reproj)));
            ui.label(format!(
                "fx={:.1}, fy={:.1}, cx={:.1}, cy={:.1}; главная точка в кадре: {}",
                camera.fx,
                camera.fy,
                camera.cx,
                camera.cy,
                if camera.principal_point_in_frame {
                    "да"
                } else {
                    "нет"
                }
            ));
            ui.label(format!(
                "Покрытие кадра: {:.1}% (bbox {:.1}% x {:.1}%)",
                camera.coverage_fraction * 100.0,
                camera.bbox_coverage_x * 100.0,
                camera.bbox_coverage_y * 100.0,
            ));
        });
    }

    if let Some(holdout) = &report.holdout {
        ui.add_space(4.0);
        ui.label(RichText::new("Holdout").strong());
        ui.label(format!(
            "train: {} видов, holdout: {} видов, оценено: {}",
            holdout.train_views, holdout.holdout_views, holdout.evaluated_views
        ));
        ui.label(format!("Репроекция: {}", fmt_reproj(&holdout.reproj)));
        for (index, camera) in holdout.per_camera.iter().enumerate() {
            ui.label(format!(
                "Камера {index}: {}",
                fmt_reproj(camera)
            ));
        }
    }

    if let Some(metrology) = &report.metrology {
        ui.add_space(4.0);
        ui.label(RichText::new("Метрология в мм").strong());
        ui.label(format!(
            "Шаг доски: {:.3} мм ({}), видов: {}, рёбер: {}",
            metrology.nominal_step_mm,
            if metrology.from_holdout {
                "holdout"
            } else {
                "все виды"
            },
            metrology.views_measured,
            metrology.edges_measured,
        ));
        ui.label(format!(
            "Смещение шага: {:+.4} мм; |ошибка| median {:.4}, p95 {:.4}, max {:.4} мм; p95 {:.2}%",
            metrology.step_bias_mm,
            metrology.step_abs_error_median_mm,
            metrology.step_abs_error_p95_mm,
            metrology.step_abs_error_max_mm,
            metrology.step_rel_error_p95_pct,
        ));
        ui.label(format!(
            "Плоскостность RMS: median {:.4} мм, p95 {:.4} мм",
            metrology.flatness_rms_median_mm, metrology.flatness_rms_p95_mm
        ));
    }
}

pub fn calibration_screen(app: &mut CalibrationApp, ui: &mut Ui) {
    let mut reset_requested = false;
    CentralPanel::default().show(ui, |ui| {
        if app.calibration_thread.is_none()
            && app.calibration_result_rx.is_none()
            && app.calibration_result.is_none()
            && app.calibration_error.is_none()
        {
            app.start_calibration_thread();
        }

        if let Some(ref rx) = app.calibration_result_rx {
            match rx.try_recv() {
                Ok(Ok(result)) => {
                    app.calibration_result = Some(result);
                    app.calibration_thread = None;
                    app.calibration_result_rx = None;
                }
                Ok(Err(err)) => {
                    log::error!("Ошибка калибровки: {err}");
                    app.calibration_error = Some(err);
                    app.calibration_thread = None;
                    app.calibration_result_rx = None;
                }
                Err(TryRecvError::Empty) => {
                    // Ещё работает
                }
                Err(TryRecvError::Disconnected) => {
                    // Воркер завершился, не прислав ни результата, ни ошибки
                    // (например, паника). Раньше это молча сбрасывало состояние и
                    // экран запускал калибровку заново — бесконечный цикл (17.4/15.2).
                    log::error!("Поток калибровки завершился без результата");
                    app.calibration_error =
                        Some("Поток калибровки завершился без результата (возможна паника в воркере)".to_owned());
                    app.calibration_thread = None;
                    app.calibration_result_rx = None;
                }
            }
        }

        ui.vertical_centered(|ui| {
            ui.add_space(50.0);

            if app.calibration_thread.is_some() || app.calibration_result_rx.is_some() {
                // Калибровка идёт
                ui.heading("Выполняется калибровка...");
                ui.add_space(30.0);

                let progress = app.calibration_progress.lock().unwrap();

                let progress_bar = ProgressBar::new(progress.percent)
                    .text(format!("{:.0}%", progress.percent * 100.0))
                    .animate(true) // анимация полоски
                    .desired_width(400.0);

                ui.add(progress_bar);
            } else if let Some(ref result) = app.calibration_result {
                // Калибровка завершена: показываем отчёт о качестве.
                ui.heading("Калибровка завершена!");
                ui.add_space(10.0);
                ScrollArea::vertical().max_height(480.0).show(ui, |ui| {
                    ui.vertical(|ui| {
                        if let Some(quality) = &result.quality {
                            draw_quality_report(ui, quality);
                        } else {
                            ui.label("Отчёт о качестве не сформирован");
                        }
                    });
                });
                ui.add_space(15.0);

                let is_fail = result
                    .quality
                    .as_ref()
                    .is_some_and(|quality| quality.status == QualityStatus::Fail);
                let save_label = if is_fail {
                    "Сохранить несмотря на брак"
                } else {
                    "Сохранить результат"
                };
                ui.horizontal(|ui| {
                    if ui.button(save_label).clicked()
                        && let Some(path) = rfd::FileDialog::new()
                            .add_filter("yaml", &["yml", "yaml"])
                            .save_file()
                    {
                        let path = path.with_extension("yaml");
                        if let Err(error) = save_calibration_bundle(&path, result) {
                            log::error!("Не удалось сохранить калибровку: {error}");
                        }
                    }
                    if ui.button("Вернуться к настройке").clicked() {
                        reset_requested = true;
                    }
                });
            } else if let Some(ref err) = app.calibration_error {
                ui.heading(RichText::new("Ошибка калибровки").color(eframe::egui::Color32::RED));
                ui.add_space(10.0);
                ui.label(err);
                ui.add_space(20.0);
                if ui.button("Вернуться к настройке").clicked() {
                    reset_requested = true;
                }
            } else {
                ui.heading("Подготовка...");
            }
        });
    });

    if reset_requested {
        app.reset_run_state();
        app.state = CalibrationStep::SetupCharucoBoard;
    }
}
