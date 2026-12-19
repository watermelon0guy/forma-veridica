use crate::ui::PADDING;
use lib_cv::video::VideoPlayer;

use eframe::egui::{Align, Frame, Id, Image, Layout, Slider, TextureHandle, Ui, Vec2};
use log::error;

pub fn render_video_card_with_buttons(
    video_player: &mut VideoPlayer,
    texture_handle: &TextureHandle,
    ui: &mut Ui,
    cell_size: Vec2,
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
                        // Устанавливаем ширину слайдера равной доступной ширине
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
                        let slider_response = ui.add(Slider::new(&mut requested, 0.0..=max_time));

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
