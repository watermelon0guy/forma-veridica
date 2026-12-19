use calib_targets::{charuco::CharucoDetection, chessboard::ChessboardDetection};
use eframe::egui::{CentralPanel, Frame, Grid, ScrollArea, Ui, vec2};
use lib_cv::{
    calibration::{chessboard::detect_chessboard_canonical, get_charuco_marker_first},
    utils::{draw_charuco_detection, draw_chessboard_detection},
};
use lib_ui::utils::set_color_image_to_texture_handle;
use log::warn;

use crate::{
    app::{CalibrationApp, CalibrationStep, FrameWithCharucoData},
    ui::{
        PADDING, advanced_params::advanced_params_window,
        components::render_video_card_with_buttons,
    },
};

/// Результат детекции активной мишени для экрана выравнивания.
pub(crate) enum TargetPreview {
    Charuco(CharucoDetection),
    Chessboard(ChessboardDetection),
}

pub fn align_video_screen(app: &mut CalibrationApp, ui: &mut Ui) {
    if let Err(e) = app.init_videos(ui.ctx()) {
        ui.label(format!("Ошибка инициализации видео: {e}"));
        return;
    };

    if app.video_players.is_empty() {
        return;
    }
    let total = app.video_players.len();

    for (i, vp) in app.video_players.iter().enumerate() {
        if !app.draw_charuco_results {
            set_color_image_to_texture_handle(
                vp.dynamic_image(),
                &mut app.video_texture_handles[i],
            );
            continue;
        }

        let should_detect: bool = match &app.last_detected_frame_with_charuco[i] {
            Some(cached) if cached.frame == vp.current_frame() => match &cached.preview {
                Some(TargetPreview::Charuco(detection_res)) => {
                    let img_with_detection =
                        draw_charuco_detection(vp.dynamic_image(), detection_res);
                    set_color_image_to_texture_handle(
                        &img_with_detection,
                        &mut app.video_texture_handles[i],
                    );
                    continue;
                }
                Some(TargetPreview::Chessboard(detection_res)) => {
                    let img_with_detection =
                        draw_chessboard_detection(vp.dynamic_image(), detection_res);
                    set_color_image_to_texture_handle(
                        &img_with_detection,
                        &mut app.video_texture_handles[i],
                    );
                    continue;
                }
                None => {
                    set_color_image_to_texture_handle(
                        vp.dynamic_image(),
                        &mut app.video_texture_handles[i],
                    );
                    continue;
                }
            },
            _ => true,
        };

        if should_detect {
            let gray_img = vp.dynamic_image().to_luma8();
            let detection_result =
                if let Some(spec) = &app.calibration_config.chessboard {
                    detect_chessboard_canonical(spec, &gray_img)
                        .map(TargetPreview::Chessboard)
                } else if app.calibration_config.charuco_board.is_some() {
                    get_charuco_marker_first(
                        &app.charuco_board,
                        &gray_img,
                        &app.calibration_config.detection,
                    )
                    .map(TargetPreview::Charuco)
                } else {
                    None
                };

            match &detection_result {
                Some(TargetPreview::Charuco(detection_res)) => {
                    let img_with_detection =
                        draw_charuco_detection(vp.dynamic_image(), detection_res);
                    set_color_image_to_texture_handle(
                        &img_with_detection,
                        &mut app.video_texture_handles[i],
                    );
                }
                Some(TargetPreview::Chessboard(detection_res)) => {
                    let img_with_detection =
                        draw_chessboard_detection(vp.dynamic_image(), detection_res);
                    set_color_image_to_texture_handle(
                        &img_with_detection,
                        &mut app.video_texture_handles[i],
                    );
                }
                None => {
                    set_color_image_to_texture_handle(
                        vp.dynamic_image(),
                        &mut app.video_texture_handles[i],
                    );
                    warn!("Мишень не обнаружена в видео {}", i);
                }
            }

            app.last_detected_frame_with_charuco[i] = Some(FrameWithCharucoData {
                frame: vp.current_frame(),
                preview: detection_result,
            });
        }
    }
    CentralPanel::default().show(ui, |ui| {
        Frame::NONE.show(ui, |ui| {
            let num_columns = ((total as f32).sqrt().ceil() as usize).min(total);
            let num_rows = total.div_ceil(num_columns);
            let cell_width = ui.available_width() / num_columns as f32 - PADDING / 2.0;
            let cell_height = ui.available_height() / num_rows as f32 - PADDING / 2.0;
            let cell_size = vec2(cell_width, cell_height);
            ScrollArea::vertical().show(ui, |ui| {
                Grid::new("video_grid")
                    .spacing(vec2(PADDING, PADDING))
                    .num_columns(num_columns)
                    .min_col_width(cell_width)
                    .min_row_height(cell_height)
                    .max_col_width(cell_width)
                    .show(ui, |ui| {
                        for (i, player) in app.video_players.iter_mut().enumerate() {
                            render_video_card_with_buttons(
                                player,
                                &app.video_texture_handles[i],
                                ui,
                                cell_size,
                            );
                            if (i + 1) % num_columns == 0 && i + 1 < total {
                                ui.end_row();
                            }
                        }
                    });
                ui.checkbox(&mut app.draw_charuco_results, "Рисовать результаты детекции");
                if ui.button("⚙ Дополнительные параметры").clicked() {
                    app.advanced_params_open = !app.advanced_params_open;
                }
                advanced_params_window(app, ui);
                if ui.button("Сохранить конфигурацию в файл").clicked() {
                    app.sync_offsets_from_players();
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("yaml", &["yml", "yaml"])
                        .save_file()
                    {
                        let path = path.with_extension("yaml");
                        if let Err(error) = app.calibration_config.save_to_yaml(&path) {
                            log::error!("Не удалось сохранить конфигурацию: {error}");
                        }
                    }
                }
                if ui.button("Начать калибровку").clicked() {
                    app.sync_offsets_from_players();
                    app.reset_run_state();
                    app.state = CalibrationStep::Calibration;
                }
            });
        });
    });
}
