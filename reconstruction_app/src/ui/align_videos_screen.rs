use eframe::egui::{
    Align, Button, CentralPanel, Frame, Grid, Id, Image, Layout, ScrollArea, Ui, vec2,
};
use lib_cv::video::VideoPlayer;
use lib_ui::utils::set_color_image_to_texture_handle;
use log::error;

use crate::app::{PipelineState, ReconstructionApp};
use crate::ui::advanced_params::advanced_params_window;

const PADDING: f32 = 10.0;

pub fn align_video_screen(app: &mut ReconstructionApp, ui: &mut Ui) {
    if let Err(e) = app.init_videos(ui.ctx()) {
        ui.label(format!("Ошибка инициализации видео: {e}"));
        return;
    }

    if app.video_players.is_empty() {
        return;
    }
    let total = app.video_players.len();

    // Обновляем текстуры
    for (i, vp) in app.video_players.iter().enumerate() {
        set_color_image_to_texture_handle(vp.dynamic_image(), &mut app.video_texture_handles[i]);
    }

    CentralPanel::default().show(ui, |ui| {
        Frame::NONE.show(ui, |ui| {
            let num_columns = ((total as f32).sqrt().ceil() as usize).min(total);
            let num_rows = (total + num_columns - 1) / num_columns;
            let cell_width = ui.available_width() / num_columns as f32 - PADDING / 2.0;
            let cell_height = ui.available_height() / num_rows as f32 - PADDING / 2.0;
            let cell_size = vec2(cell_width, cell_height);

            ScrollArea::vertical().show(ui, |ui| {
                Grid::new("recon_video_grid")
                    .spacing(vec2(PADDING, PADDING))
                    .num_columns(num_columns)
                    .min_col_width(cell_width)
                    .min_row_height(cell_height)
                    .max_col_width(cell_width)
                    .show(ui, |ui| {
                        for (i, player) in app.video_players.iter_mut().enumerate() {
                            render_video_card(player, &app.video_texture_handles[i], ui, cell_size);
                            if (i + 1) % num_columns == 0 && i + 1 < total {
                                ui.end_row();
                            }
                        }
                    });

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
                        if let Err(error) = app.reconstruction_config.save_to_yaml(&path) {
                            log::error!("Не удалось сохранить конфигурацию: {error}");
                        }
                    }
                }

                ui.add_space(20.0);
                if ui
                    .button("Выбрать папку для сохранения результата")
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new().pick_folder() {
                        app.reconstruction_config.output_dir = path;
                    }
                }
                if ui
                    .add_enabled(
                        !app.reconstruction_config.output_dir.as_os_str().is_empty(),
                        Button::new("Готово"),
                    )
                    .clicked()
                {
                    app.sync_offsets_from_players();
                    app.reset_run_state();
                    app.state = PipelineState::ReadyToProcess;
                }
            });
        });
    });
}

fn render_video_card(
    video_player: &mut VideoPlayer,
    texture_handle: &eframe::egui::TextureHandle,
    ui: &mut Ui,
    cell_size: eframe::egui::Vec2,
) {
    ui.allocate_ui_with_layout(cell_size, Layout::top_down_justified(Align::Center), |ui| {
        Frame::group(ui.style())
            .outer_margin(0.0)
            .inner_margin(PADDING)
            .show(ui, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add(Image::new(texture_handle).shrink_to_fit());
                });
                ui.horizontal(|ui| {
                    if ui.button("<<").clicked() {
                        if let Err(e) = video_player.rewind_backward(10) {
                            error!("Ошибка при перемотке назад: {e}");
                        }
                    }
                    if ui.button("<").clicked() {
                        if let Err(e) = video_player.rewind_backward(1) {
                            error!("Ошибка при перемотке назад: {e}");
                        }
                    }
                    if ui.button(">").clicked() {
                        if let Err(e) = video_player.rewind_forward(1) {
                            error!("Ошибка при перемотке вперед: {e}");
                        }
                    }
                    if ui.button(">>").clicked() {
                        if let Err(e) = video_player.rewind_forward(10) {
                            error!("Ошибка при перемотке вперед: {e}");
                        }
                    }

                    let max_time = video_player.max_seek_time_seconds();
                    // Ключ черновика привязан к текстуре конкретного видео.
                    let draft_id = Id::unique(("video_slider_draft", texture_handle.id()));
                    ui.scope(|ui| {
                        ui.spacing_mut().slider_width = ui.available_width()
                            - ui.spacing().interact_size.x
                            - ui.spacing().item_spacing.x;

                        // Пока ползунок тащат, показываем черновик из temp-данных egui
                        // и НЕ мутируем время плеера; seek уходит только на отпускании (N3/7.7).
                        let draft = ui
                            .ctx()
                            .data_mut(|d| *d.get_temp_mut_or_default::<Option<f64>>(draft_id));
                        let mut requested = draft
                            .unwrap_or(video_player.current_time_in_seconds)
                            .clamp(0.0, max_time);
                        let slider_response =
                            ui.add(eframe::egui::Slider::new(&mut requested, 0.0..=max_time));

                        // Сик только когда пользователь отпустил ползунок: иначе
                        // на каждый кадр перетаскивания уходил контейнерный seek (N3),
                        // а время плеера перезаписывалось запрошенным значением.
                        let released =
                            slider_response.drag_stopped() || (slider_response.changed() && !slider_response.dragged());
                        if slider_response.dragged() {
                            ui.ctx().data_mut(|d| {
                                d.insert_temp(draft_id, Some(requested));
                            });
                        } else if released {
                            if let Err(e) = video_player.seek_to_time(requested) {
                                error!("Ошибка при поиске по времени: {e}");
                            }
                            // Сбрасываем черновик: при ошибке seek ползунок встанет
                            // на реальное время плеера.
                            ui.ctx()
                                .data_mut(|d| d.insert_temp(draft_id, None::<f64>));
                        } else if draft.is_some() {
                            ui.ctx()
                                .data_mut(|d| d.insert_temp(draft_id, None::<f64>));
                        }
                    });
                });
            });
    });
}
