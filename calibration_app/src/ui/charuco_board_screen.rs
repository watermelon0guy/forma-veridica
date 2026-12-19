use std::ops::RangeInclusive;

use calib_targets::{
    aruco::builtins::{BUILTIN_DICTIONARY_NAMES, builtin_dictionary},
    printable::{CharucoTargetSpec, ChessboardTargetSpec, PageOrientation, PageSize, PageSpec},
};
use eframe::egui::{ComboBox, Panel, Slider, SliderClamping, TextureOptions, Ui};
use lib_ui::utils::{dynamic_image_to_color_image, set_color_image_to_texture_handle};

use crate::app::{
    CalibrationApp, CalibrationStep, charuco_target_spec_to_bundle,
    charuco_target_spec_to_dynamic_image, chessboard_target_spec_to_bundle,
    chessboard_target_spec_to_dynamic_image, default_charuco_spec, default_chessboard_spec,
};

fn charuco_page_spec(spec: &CharucoTargetSpec, margin_mm: f64) -> PageSpec {
    let mut page = PageSpec::default();
    page.size = PageSize::Custom {
        width_mm: spec.square_size_mm * spec.cols as f64 + margin_mm * 2.0,
        height_mm: spec.square_size_mm * spec.rows as f64 + margin_mm * 2.0,
    };
    page.orientation = PageOrientation::Portrait;
    page.margin_mm = margin_mm;
    page
}

fn chessboard_page_spec(spec: &ChessboardTargetSpec, margin_mm: f64) -> PageSpec {
    let mut page = PageSpec::default();
    page.size = PageSize::Custom {
        // У шахматки квадратов на один больше, чем внутренних углов.
        width_mm: spec.square_size_mm * (spec.inner_cols as f64 + 1.0) + margin_mm * 2.0,
        height_mm: spec.square_size_mm * (spec.inner_rows as f64 + 1.0) + margin_mm * 2.0,
    };
    page.orientation = PageOrientation::Portrait;
    page.margin_mm = margin_mm;
    page
}

pub fn charuco_board_screen(app: &mut CalibrationApp, ui: &mut Ui) {
    let page_margin_mm = 10.0;

    Panel::left("parameters").show(ui, |ui| {
        let mut is_chessboard = app.calibration_config.chessboard.is_some();
        ui.horizontal(|ui| {
            if ui
                .selectable_label(!is_chessboard, "ChArUco")
                .clicked()
                && is_chessboard
            {
                app.calibration_config.chessboard = None;
                app.calibration_config.charuco_board = Some(default_charuco_spec());
                app.last_detected_frame_with_charuco.fill_with(|| None);
                if let Err(e) = app.update_board_from_spec() {
                    log::error!("Ошибка обновления ChArUco-доски: {e}");
                }
                is_chessboard = false;
            }
            if ui
                .selectable_label(is_chessboard, "Шахматная доска")
                .clicked()
                && !is_chessboard
            {
                app.calibration_config.charuco_board = None;
                app.calibration_config.chessboard = Some(default_chessboard_spec());
                app.last_detected_frame_with_charuco.fill_with(|| None);
                is_chessboard = true;
            }
        });
        ui.separator();

        if is_chessboard {
            if let Some(spec) = &mut app.calibration_config.chessboard {
                ui.add(
                    Slider::new(&mut spec.inner_cols, RangeInclusive::new(2, 20))
                        .update_while_editing(false)
                        .text("Внутренние столбцы")
                        .clamping(SliderClamping::Always),
                );
                ui.add(
                    Slider::new(&mut spec.inner_rows, RangeInclusive::new(2, 20))
                        .update_while_editing(false)
                        .text("Внутренние строчки")
                        .clamping(SliderClamping::Always),
                );
                ui.add(
                    Slider::new(&mut spec.square_size_mm, RangeInclusive::new(1.0, 100.0))
                        .update_while_editing(false)
                        .text("Размер квадрата, мм")
                        .clamping(SliderClamping::Always),
                );
                if spec.inner_cols == spec.inner_rows
                    || spec.inner_cols % 2 == spec.inner_rows % 2
                {
                    ui.colored_label(
                        eframe::egui::Color32::RED,
                        "Для стереокалибровки число внутренних углов по осям должно быть \
                         разной чётности и не равно",
                    );
                }
            }
        } else if let Some(spec) = &mut app.calibration_config.charuco_board {
            let charuco_dict_len = spec.dictionary.codes().len() as u32;
            let rows = spec.rows;
            let cols = spec.cols;
            ui.add(
                Slider::new(&mut spec.cols, RangeInclusive::new(1, charuco_dict_len * 2 / rows))
                    .update_while_editing(false)
                    .text("Столбцы")
                    .clamping(SliderClamping::Always),
            );
            ui.add(
                Slider::new(&mut spec.rows, RangeInclusive::new(1, charuco_dict_len * 2 / cols))
                    .update_while_editing(false)
                    .text("Строчки")
                    .clamping(SliderClamping::Always),
            );
            ui.add(
                Slider::new(&mut spec.marker_size_rel, RangeInclusive::new(0.01, 0.99))
                    .update_while_editing(false)
                    .text("Размер маркера")
                    .clamping(SliderClamping::Always),
            );
            ui.add(
                Slider::new(&mut spec.square_size_mm, RangeInclusive::new(5.0, 100.0))
                    .update_while_editing(false)
                    .text("Размер квадрата")
                    .clamping(SliderClamping::Always),
            );
            ComboBox::from_label("Наборы маркеров")
                .selected_text(spec.dictionary.name())
                .show_ui(ui, |ui| {
                    for d in BUILTIN_DICTIONARY_NAMES {
                        let dict_name = d.to_string();
                        if ui
                            .selectable_label(spec.dictionary.name() == dict_name, &dict_name)
                            .clicked()
                            && let Some(new_dict) = builtin_dictionary(d)
                        {
                            spec.dictionary = new_dict;
                        }
                    }
                });
        }

        if ui.button("Продолжить").clicked() {
            let target_ok = if is_chessboard {
                app.calibration_config
                    .chessboard
                    .as_ref()
                    .is_some_and(|spec| {
                        lib_cv::calibration::chessboard::validate_chessboard_spec(spec).is_ok()
                    })
            } else {
                app.update_board_from_spec().is_ok()
            };
            if target_ok {
                app.last_detected_frame_with_charuco.fill_with(|| None);
                app.state = CalibrationStep::PickVideos;
                return;
            }
        }

        ui.separator();

        if ui.button("Сохранить как PNG").clicked() {
            let default_name = if is_chessboard {
                "chessboard.png"
            } else {
                "charuco_board.png"
            };
            if let Some(path) = rfd::FileDialog::new()
                .set_title("Сохранить паттерн как PNG")
                .add_filter("PNG", &["png"])
                .set_file_name(default_name)
                .save_file()
            {
                let bundle = if is_chessboard {
                    app.calibration_config.chessboard.as_ref().map(|spec| {
                        let page = chessboard_page_spec(spec, page_margin_mm);
                        chessboard_target_spec_to_bundle(spec, 300, page)
                    })
                } else {
                    app.calibration_config.charuco_board.as_ref().map(|spec| {
                        let page = charuco_page_spec(spec, page_margin_mm);
                        charuco_target_spec_to_bundle(spec, 300, page)
                    })
                };
                match bundle {
                    Some(Ok(bundle)) => {
                        // Пишем байты рендера как есть: в них уже есть pHYs (DPI).
                        // Пересохранение через DynamicImage его теряет, и паттерн
                        // печатается без физического масштаба.
                        if let Err(e) = std::fs::write(&path, &bundle.png_bytes) {
                            log::error!("Ошибка сохранения PNG: {e}");
                        }
                    }
                    Some(Err(e)) => {
                        log::error!("Ошибка генерации изображения: {e}");
                    }
                    None => {
                        log::error!("Мишень не выбрана");
                    }
                }
            }
        }
    });

    eframe::egui::CentralPanel::default().show(ui, |ui| {
        let preview = if let Some(spec) = app.calibration_config.chessboard.as_ref() {
            let page = chessboard_page_spec(spec, page_margin_mm);
            chessboard_target_spec_to_dynamic_image(spec, 60, page)
        } else if let Some(spec) = app.calibration_config.charuco_board.as_ref() {
            let page = charuco_page_spec(spec, page_margin_mm);
            charuco_target_spec_to_dynamic_image(spec, 60, page)
        } else {
            ui.label("Мишень не выбрана");
            return;
        };

        match preview {
            Ok(image) => match &mut app.charuco_board_texture_handle {
                Some(texture) => {
                    set_color_image_to_texture_handle(&image, texture);
                    let texture_ref = &*texture;
                    ui.centered_and_justified(|ui| {
                        ui.add(eframe::egui::Image::from_texture(texture_ref).shrink_to_fit())
                    });
                }
                None => {
                    app.charuco_board_texture_handle = Some(ui.ctx().load_texture(
                        "target_board",
                        dynamic_image_to_color_image(&image),
                        TextureOptions::default(),
                    ));
                }
            },
            Err(e) => {
                ui.label(format!("Ошибка превью мишени: {e}"));
            }
        }
    });
}
