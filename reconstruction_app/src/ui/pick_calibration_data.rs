use std::sync::Arc;

use eframe::egui::{Button, CentralPanel, RichText, Ui};
use lib_cv::calibration::{load_calibration_bundle, QualityStatus};
use log::error;

use crate::app::{PipelineState, ReconstructionApp};

fn pick_camera_parameters_file(
    app: &mut ReconstructionApp,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(file_path) = rfd::FileDialog::new()
        .set_title("Выбрать файл параметров")
        .pick_file()
    {
        match load_calibration_bundle(&file_path) {
            Ok(data) => {
                app.calibration_data = Some(Arc::new(data));
                // Путь нужен, чтобы конфиг, сохранённый из GUI,
                // можно было воспроизвести через CLI без ручной правки.
                app.reconstruction_config.calibration_path = file_path;
            }
            Err(e) => {
                error!("Не вышло загрузить данные калибровки: {e}");
                return Err(e);
            }
        }
    }
    Ok(())
}

pub fn pick_calibration_screen(app: &mut ReconstructionApp, ui: &mut Ui) {
    CentralPanel::default().show(ui, |ui| {
        ui.vertical_centered(|ui| {
            ui.heading("Параметры камер");

            match &app.calibration_data {
                None => {
                    ui.label(RichText::new("Выберите файл с параметрами камер"));
                    let pick_button = Button::new(RichText::new("Выбрать"));

                    if ui.add(pick_button).clicked() {
                        let _ = pick_camera_parameters_file(app);
                    }
                }
                Some(calib_data) => {
                    let num_cameras = calib_data.export.cameras.len();
                    ui.label(format!("В параметрах найдено камер: {num_cameras}"));
                    match &calib_data.metadata {
                        Some(metadata) => {
                            ui.add_space(6.0);
                            ui.label(RichText::new("Паспорт калибровки").strong());
                            ui.label(format!(
                                "Мишень: {}; шаг кадра: {}",
                                metadata.target_summary, metadata.frame_step
                            ));
                            for camera in &metadata.cameras {
                                ui.label(format!(
                                    "Камера {}: {} ({}x{}), {:.2} кадр/с",
                                    camera.index,
                                    camera.video_name,
                                    camera.width,
                                    camera.height,
                                    camera.fps
                                ));
                            }
                        }
                        None => {
                            ui.label("Метаданные калибровки отсутствуют (старый формат файла)");
                        }
                    }
                    match &calib_data.quality {
                        Some(quality) => {
                            let color = match quality.status {
                                QualityStatus::Ok => eframe::egui::Color32::from_rgb(46, 160, 67),
                                QualityStatus::Warn => {
                                    eframe::egui::Color32::from_rgb(210, 150, 0)
                                }
                                QualityStatus::Fail => eframe::egui::Color32::from_rgb(200, 50, 50),
                            };
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(format!(
                                    "Качество калибровки: {}",
                                    quality.status.label_ru()
                                ))
                                .color(color)
                                .strong(),
                            );
                            if let Some(r) = &quality.rig_reproj {
                                ui.label(format!(
                                    "Репроекция рига: median {:.3} px, p95 {:.3} px, max {:.3} px",
                                    r.median, r.p95, r.max
                                ));
                            } else {
                                ui.label("Репроекция рига: нет данных");
                            }
                        }
                        None => {
                            ui.label("Отчёт о качестве калибровки отсутствует");
                        }
                    }
                    let change_button = Button::new(RichText::new("Изменить параметры"));
                    if ui.add(change_button).clicked() {
                        let _ = pick_camera_parameters_file(app);
                    }

                    let continue_button = Button::new(RichText::new("Перейти к выбору видео"));
                    if ui.add(continue_button).clicked() {
                        app.state = PipelineState::PickVideos;
                    }
                }
            }
        });
    });
}
