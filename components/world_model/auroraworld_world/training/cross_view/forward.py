import torch
import torch.nn.functional as F


class CrossViewForwardMixin:
    def forward_cross_view(self, data):
        data = self.transfer_data_to_device(data, self.pipe.device, self.pipe.torch_dtype)
        video_gt = data["video"]
        self.validate_cross_view_video(video_gt)
        cond_video = self.build_cross_view_condition_video(video_gt, meta=data)
        inputs = self.build_cross_view_inputs(data, cond_video)
        skip_legacy_branch_compute = (
            self.cross_view_stage == 2 and self.cross_view_disable_legacy_image_branch
        )
        for unit in self.iter_cross_view_units(
            include_legacy_image_branch=not skip_legacy_branch_compute
        ):
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        inputs_shared, inputs_posi, _ = inputs
        if skip_legacy_branch_compute:
            inputs_shared.update(
                self.build_zero_legacy_image_branch_tensors(
                    num_views=int(video_gt.shape[0]),
                    num_frames=int(inputs_shared["num_frames"]),
                    height=int(inputs_shared["height"]),
                    width=int(inputs_shared["width"]),
                    target_only=(self.cross_view_stage == 2),
                )
            )
        condition_sequence = self.get_cross_view_condition_sequence(
            data,
            num_frames=int(video_gt.shape[2]),
        )

        num_views = int(video_gt.shape[0])
        history_t = ((self.num_history_frames - 1) // 4) + 1
        # Stage2 encodes all manifest-selected pixels in one sparse-video y.
        # Stage1 alone retains history-latent overwrite semantics.
        if self.cross_view_stage == 2:
            latent_views_gt = self.encode_video_latents_by_view(video_gt)
            input_latents_gt = self.select_target_latents(latent_views_gt)
            source_x0_latents = self.select_source_latents(latent_views_gt)
            if "y" in inputs_shared:
                inputs_shared["y"] = self.select_target_legacy_y(inputs_shared["y"], num_views)
            inputs_shared.update(
                self.build_cross_view_source_condition(
                    condition_sequence=condition_sequence,
                    source_latents=source_x0_latents,
                )
            )
            inputs_shared.update(self.build_target_camera_condition(data, latent_length=input_latents_gt.shape[2]))
            inputs_shared.update(self._build_geometry_aware_inputs_from_video(video_gt, data=data))
        else:
            input_latents_gt = self.encode_joint_video_latents(video_gt)
            input_latents_cond = self.encode_joint_video_latents(cond_video)
            source_x0_latents = None
        inputs_shared = self.maybe_drop_old_branch(inputs_shared, allow_dropout=True)

        timestep = self.sample_training_timestep()
        gaussian_noise = torch.randn_like(input_latents_gt)
        if self.cross_view_stage == 2:
            noise = self.build_stage2_3d_noise_prior(
                gaussian_noise,
                inputs_shared.get("scene_tokens"),
                condition_sequence,
                inputs_shared.get("y"),
                source_view_ids=self.cross_view_source_views,
                target_view_id=self.cross_view_target_view,
            )
        else:
            noise = gaussian_noise
        latents = self.pipe.scheduler.add_noise(input_latents_gt, noise, timestep)
        # Stage1 keeps head-only latent overwrite; stage2 relies entirely on
        # the y-channel signal.
        if self.cross_view_stage != 2:
            latents[:, :, :history_t] = input_latents_cond[:, :, :history_t]
        target_noise = self.detach_3d_noise_target_if_needed(noise)
        training_target = self.pipe.scheduler.training_target(
            input_latents_gt,
            target_noise,
            timestep,
        )

        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}
        model_output = self.pipe.model_fn(
            **models,
            **inputs_shared,
            **inputs_posi,
            latents=latents,
            timestep=timestep,
            return_hidden_by_time=(
                self.cross_view_stage == 2 and (
                    self.cross_view_state_loss_weight > 0
                    or self.alignment_loss_weight > 0
                )
            ),
        )
        if isinstance(model_output, tuple):
            noise_pred, hidden_by_time = model_output
        else:
            noise_pred, hidden_by_time = model_output, None

        # Stage2 supervises the full target trajectory; Stage1 excludes history.
        if self.cross_view_stage == 2:
            noise_pred_future = noise_pred
            training_target_future = training_target
            main_loss = F.mse_loss(noise_pred_future.float(), training_target_future.float())
        else:
            noise_pred_future = noise_pred[:, :, history_t:]
            training_target_future = training_target[:, :, history_t:]
            main_loss = self.cross_view_weighted_loss(
                noise_pred_future,
                training_target_future,
                timestep,
                num_views=num_views,
                target_only=False,
            )
        if self.cross_view_stage != 2:
            return main_loss

        total_loss = main_loss
        loss_weight = self.pipe.scheduler.training_weight(timestep)
        aux_loss_scale = self.get_cross_view_aux_loss_scale()

        if self.cross_view_temp_loss_weight > 0:
            temporal_loss = self.compute_cross_view_temporal_loss(
                latents,
                noise_pred_future,
                input_latents_gt,
                timestep,
                num_views=num_views,
                history_t=0,
                target_only=True,
            )
            if temporal_loss is not None:
                total_loss = total_loss + (
                    loss_weight
                    * aux_loss_scale
                    * self.cross_view_temp_loss_weight
                    * temporal_loss
                )

        if self.cross_view_state_loss_weight > 0:
            state_loss = self.compute_cross_view_state_loss(
                hidden_by_time,
                condition_sequence,
                num_views=num_views,
                history_t=0,
                target_only=True,
            )
            if state_loss is not None:
                total_loss = total_loss + (
                    loss_weight
                    * aux_loss_scale
                    * self.cross_view_state_loss_weight
                    * state_loss
                )

        if self.alignment_loss_weight > 0:
            scene_tokens = inputs_shared.get("scene_tokens")
            align_loss = self.compute_geometry_alignment_loss(
                hidden_by_time, scene_tokens, num_views, history_t=0, target_only=True
            )
            if align_loss is not None:
                alignment_loss_scale = self.get_alignment_loss_scale()
                total_loss = total_loss + (
                    loss_weight
                    * alignment_loss_scale
                    * self.alignment_loss_weight
                    * align_loss
                )

        return total_loss

    def forward_cross_view_cached(self, data):
        data = self.attach_geometry_sidecar(data)
        data = self.attach_anchor_condition_sidecar(data)
        data = self.transfer_data_to_device(data, self.pipe.device, self.pipe.torch_dtype)
        self.validate_cross_view_cached_batch(data)
        latent_views_gt = data["latent_views_gt"]
        num_views = int(latent_views_gt.shape[0])
        inputs_shared, inputs_posi, _ = self.build_cross_view_cached_inputs(data)
        inputs_shared = self.attach_cached_image_condition(
            inputs_shared,
            data,
            num_views=num_views,
        )
        condition_sequence = self.get_cross_view_condition_sequence(
            data,
            num_frames=int(inputs_shared["num_frames"]),
        )

        history_t = ((self.num_history_frames - 1) // 4) + 1
        # Cached Stage2 receives the same target-only sparse-video y sidecar.
        if self.cross_view_stage == 2:
            input_latents_gt = self.select_target_latents(latent_views_gt)
            source_x0_latents = self.select_source_latents(latent_views_gt)
            inputs_shared.update(
                self.build_cross_view_source_condition(
                    condition_sequence=condition_sequence,
                    source_latents=source_x0_latents,
                )
            )
            inputs_shared.update(self._build_geometry_aware_inputs(data))
            inputs_shared.update(self.build_target_camera_condition(data, latent_length=input_latents_gt.shape[2]))
        else:
            input_latents_gt = self.merge_view_latents(latent_views_gt)
            source_x0_latents = None
            cond_history_latents = self.build_stage1_cached_history_latents(
                data,
                latent_views_gt=latent_views_gt,
                history_t=history_t,
            )
        inputs_shared = self.maybe_drop_old_branch(inputs_shared, allow_dropout=True)

        timestep = self.sample_training_timestep()
        gaussian_noise = torch.randn_like(input_latents_gt)
        if self.cross_view_stage == 2:
            noise = self.build_stage2_3d_noise_prior(
                gaussian_noise,
                inputs_shared.get("scene_tokens"),
                condition_sequence,
                inputs_shared.get("y"),
                source_view_ids=self.cross_view_source_views,
                target_view_id=self.cross_view_target_view,
            )
        else:
            noise = gaussian_noise
        latents = self.pipe.scheduler.add_noise(input_latents_gt, noise, timestep)
        # Stage2 relies on y; only Stage1 overwrites its history latent.
        if self.cross_view_stage != 2:
            latents[:, :, :history_t] = cond_history_latents[:, :, :history_t]
        target_noise = self.detach_3d_noise_target_if_needed(noise)
        training_target = self.pipe.scheduler.training_target(
            input_latents_gt,
            target_noise,
            timestep,
        )

        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}
        model_output = self.pipe.model_fn(
            **models,
            **inputs_shared,
            **inputs_posi,
            latents=latents,
            timestep=timestep,
            return_hidden_by_time=(
                self.cross_view_stage == 2 and (
                    self.cross_view_state_loss_weight > 0
                    or self.alignment_loss_weight > 0
                )
            ),
        )
        if isinstance(model_output, tuple):
            noise_pred, hidden_by_time = model_output
        else:
            noise_pred, hidden_by_time = model_output, None

        # Stage2 supervises the full target trajectory; Stage1 excludes history.
        if self.cross_view_stage == 2:
            noise_pred_future = noise_pred
            training_target_future = training_target
            main_loss = F.mse_loss(noise_pred_future.float(), training_target_future.float())
        else:
            noise_pred_future = noise_pred[:, :, history_t:]
            training_target_future = training_target[:, :, history_t:]
            main_loss = self.cross_view_weighted_loss(
                noise_pred_future,
                training_target_future,
                timestep,
                num_views=num_views,
                target_only=False,
            )
        if self.cross_view_stage != 2:
            return main_loss

        total_loss = main_loss
        loss_weight = self.pipe.scheduler.training_weight(timestep)
        aux_loss_scale = self.get_cross_view_aux_loss_scale()

        if self.cross_view_temp_loss_weight > 0:
            temporal_loss = self.compute_cross_view_temporal_loss(
                latents,
                noise_pred_future,
                input_latents_gt,
                timestep,
                num_views=num_views,
                history_t=0,
                target_only=True,
            )
            if temporal_loss is not None:
                total_loss = total_loss + (
                    loss_weight
                    * aux_loss_scale
                    * self.cross_view_temp_loss_weight
                    * temporal_loss
                )

        if self.cross_view_state_loss_weight > 0:
            state_loss = self.compute_cross_view_state_loss(
                hidden_by_time,
                condition_sequence,
                num_views=num_views,
                history_t=0,
                target_only=True,
            )
            if state_loss is not None:
                total_loss = total_loss + (
                    loss_weight
                    * aux_loss_scale
                    * self.cross_view_state_loss_weight
                    * state_loss
                )

        if self.alignment_loss_weight > 0:
            scene_tokens = inputs_shared.get("scene_tokens")
            align_loss = self.compute_geometry_alignment_loss(
                hidden_by_time, scene_tokens, num_views, history_t=0, target_only=True
            )
            if align_loss is not None:
                alignment_loss_scale = self.get_alignment_loss_scale()
                total_loss = total_loss + (
                    loss_weight
                    * alignment_loss_scale
                    * self.alignment_loss_weight
                    * align_loss
                )

        return total_loss
