/**************************************************************************/
/*  stochastic_lighting.cpp                                               */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

#include "stochastic_lighting.h"

#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/mesh_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"
#include "servers/rendering/rendering_server_globals.h"

using namespace RendererRD;

StochasticLighting::StochasticLighting() {
	{
		Vector<String> modes;
		modes.push_back("\n#define MODE_TILES\n"); // SAMPLE_MODE_TILES
		for (int i = SAMPLE_MODE_LIGHTING; i < SAMPLE_MODE_MAX; i++) {
			const int features = i - SAMPLE_MODE_LIGHTING;
			String defines = "\n#define MODE_LIGHTING\n";
			if (features & LIGHTING_FEATURE_DENOISER) {
				defines += "#define USE_DENOISER\n";
			}
			if (features & LIGHTING_FEATURE_RAY_TRACED_SHADOWS) {
				defines += "#define USE_RAY_TRACED_SHADOWS\n";
			}
			if (features & LIGHTING_FEATURE_PROJECTORS) {
				defines += "#define USE_PROJECTORS\n";
			}
			modes.push_back(defines);
		}
		shader.initialize(modes);
		if (!MeshStorage::get_singleton()->is_using_ray_tracing()) {
			for (int i = SAMPLE_MODE_LIGHTING; i < SAMPLE_MODE_MAX; i++) {
				if ((i - SAMPLE_MODE_LIGHTING) & LIGHTING_FEATURE_RAY_TRACED_SHADOWS) {
					shader.set_variant_enabled(i, false);
				}
			}
		}
		shader_version = shader.version_create();
		for (int i = 0; i < SAMPLE_MODE_MAX; i++) {
			if (!shader.is_variant_enabled(i)) {
				continue;
			}
			pipelines[i].create_compute_pipeline(shader.version_get_shader(shader_version, i));
		}
		uniform_buffer = RD::get_singleton()->uniform_buffer_create(sizeof(UBO));
	}

	{
		Vector<String> modes;
		modes.push_back("\n#define MODE_TILES\n"); // DENOISE_MODE_TILES
		modes.push_back("\n#define MODE_TEMPORAL\n"); // DENOISE_MODE_TEMPORAL
		modes.push_back("\n#define MODE_SPATIAL\n"); // DENOISE_MODE_SPATIAL
		denoise_shader.initialize(modes);
		denoise_shader_version = denoise_shader.version_create();
		for (int i = 0; i < DENOISE_MODE_MAX; i++) {
			denoise_pipelines[i].create_compute_pipeline(denoise_shader.version_get_shader(denoise_shader_version, i));
		}
		denoise_uniform_buffer = RD::get_singleton()->uniform_buffer_create(sizeof(DenoiseUBO));
	}
}

StochasticLighting::~StochasticLighting() {
	for (int i = 0; i < SAMPLE_MODE_MAX; i++) {
		pipelines[i].free();
	}
	shader.version_free(shader_version);
	RD::get_singleton()->free_rid(uniform_buffer);

	for (int i = 0; i < DENOISE_MODE_MAX; i++) {
		denoise_pipelines[i].free();
	}
	denoise_shader.version_free(denoise_shader_version);
	RD::get_singleton()->free_rid(denoise_uniform_buffer);
}

// Allows getting the view space position from UV and depth. This is multiplied by depth if the projection is not orthogonal.
static void _store_view_position_params(const Projection &p_projection, bool p_orthogonal, float *r_params) {
	for (int i = 0; i < 2; i++) {
		const real_t scale = p_projection.columns[i][i];
		const real_t offset = p_orthogonal ? -p_projection.columns[3][i] : p_projection.columns[2][i];
		r_params[i] = 2.0 / scale;
		r_params[2 + i] = (offset - 1.0) / scale;
	}
}

static void _store_depth_params(const Projection &p_projection, float *r_params) {
	const Projection inv_projection = p_projection.inverse();
	r_params[0] = inv_projection.columns[2][2];
	r_params[1] = inv_projection.columns[3][2];
	r_params[2] = inv_projection.columns[2][3];
	r_params[3] = inv_projection.columns[3][3];
}

void StochasticLighting::_denoise(Ref<RenderSceneBuffersRD> p_render_buffers, RenderBuffers &r_state, const Settings &p_settings) {
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	MaterialStorage *material_storage = MaterialStorage::get_singleton();

	RD::get_singleton()->draw_command_begin_label("Denoise Stochastic Lighting");

	const Size2i size = p_render_buffers->get_internal_size();

	{
		DenoiseUBO ubo;
		memset(&ubo, 0, sizeof(DenoiseUBO));
		MaterialStorage::store_camera(Projection(p_settings.view_to_previous_view), ubo.view_to_previous_view);
		MaterialStorage::store_camera(p_settings.reprojection, ubo.reprojection);
		_store_view_position_params(p_settings.projection, p_settings.orthogonal, ubo.view_position_params);
		_store_view_position_params(p_settings.previous_projection, p_settings.orthogonal, ubo.previous_view_position_params);
		_store_depth_params(p_settings.projection, ubo.depth_params);
		ubo.screen_size[0] = size.width;
		ubo.screen_size[1] = size.height;
		ubo.flags = (p_settings.orthogonal ? DENOISE_FLAG_ORTHOGONAL : 0) | (r_state.history_valid ? DENOISE_FLAG_HISTORY_VALID : 0);
		RD::get_singleton()->buffer_update(denoise_uniform_buffer, 0, sizeof(DenoiseUBO), &ubo);
	}

	const uint32_t previous_index = r_state.history_index;
	const uint32_t current_index = 1 - previous_index;
	const StringName history_names[2] = { RB_STOCHASTIC_LIGHTING_HISTORY_0, RB_STOCHASTIC_LIGHTING_HISTORY_1 };
	const StringName surface_names[2] = { RB_STOCHASTIC_LIGHTING_SURFACE_0, RB_STOCHASTIC_LIGHTING_SURFACE_1 };
	const StringName frames_names[2] = { RB_STOCHASTIC_LIGHTING_FRAMES_0, RB_STOCHASTIC_LIGHTING_FRAMES_1 };
	const StringName tile_state_names[2] = { RB_STOCHASTIC_LIGHTING_TILE_STATE_0, RB_STOCHASTIC_LIGHTING_TILE_STATE_1 };

	RID depth = p_render_buffers->get_depth_texture(0);
	RID ratio = p_render_buffers->get_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_RATIO);
	RID filtered_ratio = p_render_buffers->get_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_FILTERED_RATIO);
	RID noise = p_render_buffers->get_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_NOISE);
	RID previous_surface = p_render_buffers->get_texture(RB_SCOPE_STOCHASTIC_LIGHTING, surface_names[previous_index]);
	RID surface = p_render_buffers->get_texture(RB_SCOPE_STOCHASTIC_LIGHTING, surface_names[current_index]);
	RID tile_state = p_render_buffers->get_texture(RB_SCOPE_STOCHASTIC_LIGHTING, tile_state_names[current_index]);
	RID previous_diffuse = p_render_buffers->get_texture_slice(RB_SCOPE_STOCHASTIC_LIGHTING, history_names[previous_index], LAYER_DIFFUSE, 0);

	RID nearest_sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RID linear_sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RD::Uniform u_params(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 0, denoise_uniform_buffer);
	RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, { nearest_sampler, depth });

	RENDER_TIMESTAMP("Stochastic Lighting: Denoise Tiles");
	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();

	{
		RID shader_rid = denoise_shader.version_get_shader(denoise_shader_version, DENOISE_MODE_TILES);

		RD::Uniform u_ratio(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 2, { nearest_sampler, ratio });
		RD::Uniform u_noisy_tiles(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 3, { nearest_sampler, p_render_buffers->get_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_NOISY_TILES) });
		RD::Uniform u_previous_tile_state(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 4, { nearest_sampler, p_render_buffers->get_texture(RB_SCOPE_STOCHASTIC_LIGHTING, tile_state_names[previous_index]) });
		RD::Uniform u_diffuse_history(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 5, { nearest_sampler, previous_diffuse });
		RD::Uniform u_surface_history(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 6, { nearest_sampler, previous_surface });
		RD::Uniform u_tile_state(RD::UNIFORM_TYPE_IMAGE, 7, tile_state);

		RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, denoise_pipelines[DENOISE_MODE_TILES].get_rid());
		RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader_rid, 0, u_params, u_depth, u_ratio, u_noisy_tiles, u_previous_tile_state, u_diffuse_history, u_surface_history, u_tile_state), 0);
		// One workgroup for each tile.
		RD::get_singleton()->compute_list_dispatch(compute_list, Math::division_round_up((uint32_t)size.width, TILE_SIZE), Math::division_round_up((uint32_t)size.height, TILE_SIZE), 1);
	}

	RD::get_singleton()->compute_list_end();
	RENDER_TIMESTAMP("Stochastic Lighting: Denoise Temporal");
	compute_list = RD::get_singleton()->compute_list_begin();

	{
		RID shader_rid = denoise_shader.version_get_shader(denoise_shader_version, DENOISE_MODE_TEMPORAL);

		// Only the history uses filtering.
		RD::Uniform u_normal_roughness(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 2, { nearest_sampler, p_settings.normal_roughness });
		RD::Uniform u_ratio(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 3, { nearest_sampler, ratio });
		RD::Uniform u_tile_state(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 4, { linear_sampler, tile_state });
		RD::Uniform u_diffuse_history(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 5, { linear_sampler, previous_diffuse });
		RD::Uniform u_specular_history(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 6, { linear_sampler, p_render_buffers->get_texture_slice(RB_SCOPE_STOCHASTIC_LIGHTING, history_names[previous_index], LAYER_SPECULAR, 0) });
		RD::Uniform u_surface_history(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 7, { nearest_sampler, previous_surface });
		RD::Uniform u_frames_history(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 8, { linear_sampler, p_render_buffers->get_texture(RB_SCOPE_STOCHASTIC_LIGHTING, frames_names[previous_index]) });
		RD::Uniform u_diffuse_output(RD::UNIFORM_TYPE_IMAGE, 9, p_render_buffers->get_texture_slice(RB_SCOPE_STOCHASTIC_LIGHTING, history_names[current_index], LAYER_DIFFUSE, 0));
		RD::Uniform u_specular_output(RD::UNIFORM_TYPE_IMAGE, 10, p_render_buffers->get_texture_slice(RB_SCOPE_STOCHASTIC_LIGHTING, history_names[current_index], LAYER_SPECULAR, 0));
		RD::Uniform u_surface_output(RD::UNIFORM_TYPE_IMAGE, 11, surface);
		RD::Uniform u_frames_output(RD::UNIFORM_TYPE_IMAGE, 12, p_render_buffers->get_texture(RB_SCOPE_STOCHASTIC_LIGHTING, frames_names[current_index]));
		RD::Uniform u_ratio_output(RD::UNIFORM_TYPE_IMAGE, 13, filtered_ratio);
		RD::Uniform u_noise_output(RD::UNIFORM_TYPE_IMAGE, 14, noise);

		RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, denoise_pipelines[DENOISE_MODE_TEMPORAL].get_rid());
		RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader_rid, 0, u_params, u_depth, u_normal_roughness, u_ratio, u_tile_state, u_diffuse_history, u_specular_history, u_surface_history, u_frames_history, u_diffuse_output, u_specular_output, u_surface_output, u_frames_output, u_ratio_output, u_noise_output), 0);
		RD::get_singleton()->compute_list_dispatch_threads(compute_list, size.width, size.height, 1);
	}

	RD::get_singleton()->compute_list_end();
	RENDER_TIMESTAMP("Stochastic Lighting: Denoise Spatial");
	compute_list = RD::get_singleton()->compute_list_begin();

	{
		RID shader_rid = denoise_shader.version_get_shader(denoise_shader_version, DENOISE_MODE_SPATIAL);
		RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, denoise_pipelines[DENOISE_MODE_SPATIAL].get_rid());

		RD::Uniform u_surface(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 2, { nearest_sampler, surface });
		RD::Uniform u_noise(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 3, { nearest_sampler, noise });
		RD::Uniform u_tile_state(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 4, { nearest_sampler, tile_state });
		RD::Uniform u_diffuse_output(RD::UNIFORM_TYPE_IMAGE, 6, p_render_buffers->get_texture_slice(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING, LAYER_DIFFUSE, 0));
		RD::Uniform u_specular_output(RD::UNIFORM_TYPE_IMAGE, 7, p_render_buffers->get_texture_slice(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING, LAYER_SPECULAR, 0));

		// Alternates between diagonal and axis-aligned samples.
		constexpr uint32_t MAX_PASSES = 3;
		static const Vector2i offsets[MAX_PASSES] = { Vector2i(1, 1), Vector2i(2, 0), Vector2i(3, 3) };
		// How much noise is left after the previous passes.
		static const float noise_scales[MAX_PASSES] = { 1.0, 0.5, 0.28 };

		const uint32_t pass_count = MIN((uint32_t)p_settings.denoiser_quality, MAX_PASSES);
		for (uint32_t i = 0; i < pass_count; i++) {
			const bool last = i == pass_count - 1;

			SpatialPushConstant push_constant;
			memset(&push_constant, 0, sizeof(SpatialPushConstant));
			push_constant.offset[0] = offsets[i].x;
			push_constant.offset[1] = offsets[i].y;
			push_constant.noise_scale = noise_scales[i];
			push_constant.flags = last ? SPATIAL_FLAG_LAST : 0;

			RD::Uniform u_ratio(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, { nearest_sampler, i % 2 == 0 ? filtered_ratio : ratio });
			RD::Uniform u_ratio_output(RD::UNIFORM_TYPE_IMAGE, 5, i % 2 == 0 ? ratio : filtered_ratio);

			RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader_rid, 0, u_params, u_ratio, u_surface, u_noise, u_tile_state, u_ratio_output, u_diffuse_output, u_specular_output), 0);
			RD::get_singleton()->compute_list_set_push_constant(compute_list, &push_constant, sizeof(SpatialPushConstant));
			RD::get_singleton()->compute_list_dispatch_threads(compute_list, size.width, size.height, 1);
			if (!last) {
				RD::get_singleton()->compute_list_add_barrier(compute_list);
			}
		}
	}

	RD::get_singleton()->compute_list_end();
	RENDER_TIMESTAMP("Stochastic Lighting: End");

	r_state.history_index = current_index;
	r_state.history_valid = true;

	RD::get_singleton()->draw_command_end_label();
}

void StochasticLighting::process(Ref<RenderSceneBuffersRD> p_render_buffers, RenderBuffers &r_state, const Settings &p_settings) {
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(uniform_set_cache);
	MaterialStorage *material_storage = MaterialStorage::get_singleton();
	ERR_FAIL_NULL(material_storage);
	ERR_FAIL_COND(p_render_buffers.is_null());
	ERR_FAIL_COND_MSG(p_render_buffers->get_view_count() != 1, "Stochastic lighting doesn't support multiview.");

	// The denoiser would only blur the debug view.
	const bool use_denoiser = p_settings.denoiser_quality != DENOISER_QUALITY_DISABLED && !p_settings.debug_samples;

	if (!p_render_buffers->has_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING)) {
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING, RD::DATA_FORMAT_R16G16B16A16_SFLOAT, RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT, RD::TEXTURE_SAMPLES_1, Size2i(), LAYER_MAX);
	}

	const Size2i size = p_render_buffers->get_internal_size();
	const Size2i tile_count = Size2i(Math::division_round_up((uint32_t)size.width, TILE_SIZE), Math::division_round_up((uint32_t)size.height, TILE_SIZE));

	if (!p_render_buffers->has_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_TILES)) {
		const uint32_t usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT;
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_TILES, RD::DATA_FORMAT_R32G32B32A32_UINT, usage_bits, RD::TEXTURE_SAMPLES_1, tile_count, TILE_LAYERS);
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_VISIBLE_LIGHTS_0, RD::DATA_FORMAT_R32_UINT, usage_bits, RD::TEXTURE_SAMPLES_1, tile_count, 2);
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_VISIBLE_LIGHTS_1, RD::DATA_FORMAT_R32_UINT, usage_bits, RD::TEXTURE_SAMPLES_1, tile_count, 2);
		r_state.visible_lights_valid = false;
	}

	if (!use_denoiser) {
		r_state.history_valid = false;
	} else if (!p_render_buffers->has_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_RATIO)) {
		const uint32_t usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT;
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_RATIO, RD::DATA_FORMAT_R32G32_UINT, usage_bits);
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_FILTERED_RATIO, RD::DATA_FORMAT_R32G32_UINT, usage_bits);
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_NOISE, RD::DATA_FORMAT_R16G16_SFLOAT, usage_bits);
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_NOISY_TILES, RD::DATA_FORMAT_R32_UINT, usage_bits, RD::TEXTURE_SAMPLES_1, tile_count);
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_SURFACE_0, RD::DATA_FORMAT_R32_UINT, usage_bits);
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_SURFACE_1, RD::DATA_FORMAT_R32_UINT, usage_bits);
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_FRAMES_0, RD::DATA_FORMAT_R8_UNORM, usage_bits);
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_FRAMES_1, RD::DATA_FORMAT_R8_UNORM, usage_bits);
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_TILE_STATE_0, RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage_bits, RD::TEXTURE_SAMPLES_1, tile_count);
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_TILE_STATE_1, RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage_bits, RD::TEXTURE_SAMPLES_1, tile_count);
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_HISTORY_0, RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage_bits, RD::TEXTURE_SAMPLES_1, Size2i(), LAYER_MAX);
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_HISTORY_1, RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage_bits, RD::TEXTURE_SAMPLES_1, Size2i(), LAYER_MAX);
		r_state.history_valid = false;
	}

	if (r_state.history_orthogonal != p_settings.orthogonal) {
		// The history is assumed to have the same type of projection.
		r_state.history_orthogonal = p_settings.orthogonal;
		r_state.history_valid = false;
	}

	RD::get_singleton()->draw_command_begin_label("Stochastic Lighting");

	const uint32_t cluster_width = Math::division_round_up((uint32_t)size.width, p_settings.cluster_size);
	const uint32_t cluster_height = Math::division_round_up((uint32_t)size.height, p_settings.cluster_size);

	{
		UBO ubo;
		memset(&ubo, 0, sizeof(UBO));
		_store_view_position_params(p_settings.projection, p_settings.orthogonal, ubo.view_position_params);
		_store_depth_params(p_settings.projection, ubo.depth_params);
		ubo.screen_size[0] = size.width;
		ubo.screen_size[1] = size.height;
		ubo.cluster_shift = Math::get_shift_from_power_of_2(p_settings.cluster_size);
		ubo.cluster_width = cluster_width;
		ubo.max_cluster_element_count_div_32 = p_settings.max_cluster_elements / 32;
		ubo.cluster_type_size = cluster_width * cluster_height * (ubo.max_cluster_element_count_div_32 + 32);
		ubo.first_omni_light = p_settings.first_omni_light;
		ubo.first_spot_light = p_settings.first_spot_light;
		ubo.z_far = p_settings.z_far;
		ubo.sample_count = CLAMP(p_settings.sample_count, 1u, MAX_SAMPLES);
		ubo.frame = p_settings.frame;
		ubo.flags = p_settings.orthogonal ? FLAG_ORTHOGONAL : 0;
		ubo.flags |= p_settings.debug_samples ? FLAG_DEBUG_SAMPLES : 0;
		ubo.flags |= r_state.visible_lights_valid ? FLAG_VISIBLE_LIGHTS_VALID : 0;
		ubo.flags |= p_settings.filter_shadows ? FLAG_FILTER_SHADOWS : 0;
		ubo.flags |= p_settings.projector_mipmaps ? FLAG_PROJECTOR_MIPMAPS : 0;
		ubo.flags |= p_settings.screen_space_shadows ? FLAG_SCREEN_SPACE_SHADOWS : 0;
		ubo.shadow_atlas_pixel_size[0] = 1.0 / MAX(p_settings.shadow_atlas_size.width, 1);
		ubo.shadow_atlas_pixel_size[1] = 1.0 / MAX(p_settings.shadow_atlas_size.height, 1);
		MaterialStorage::store_transform_transposed_3x4(p_settings.view_to_ray_traced_shadow_scene, ubo.view_to_ray_traced_shadow_scene);
		RD::get_singleton()->buffer_update(uniform_buffer, 0, sizeof(UBO), &ubo);
	}

	RID nearest_sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RID linear_sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);

	const StringName visible_lights_names[2] = { RB_STOCHASTIC_LIGHTING_VISIBLE_LIGHTS_0, RB_STOCHASTIC_LIGHTING_VISIBLE_LIGHTS_1 };
	RID previous_visible_lights = p_render_buffers->get_texture(RB_SCOPE_STOCHASTIC_LIGHTING, visible_lights_names[r_state.visible_lights_index]);
	RID visible_lights = p_render_buffers->get_texture(RB_SCOPE_STOCHASTIC_LIGHTING, visible_lights_names[1 - r_state.visible_lights_index]);
	RID tiles = p_render_buffers->get_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_TILES);

	RD::Uniform u_params(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 0, uniform_buffer);
	RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, { nearest_sampler, p_render_buffers->get_depth_texture(0) });
	RD::Uniform u_omni_lights(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, p_settings.omni_light_buffer);
	RD::Uniform u_spot_lights(RD::UNIFORM_TYPE_STORAGE_BUFFER, 3, p_settings.spot_light_buffer);

	RENDER_TIMESTAMP("Stochastic Lighting: Light Tiles");
	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();

	{
		RID shader_rid = shader.version_get_shader(shader_version, SAMPLE_MODE_TILES);

		RD::Uniform u_cluster(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, p_settings.cluster_buffer);
		RD::Uniform u_tiles(RD::UNIFORM_TYPE_IMAGE, 5, tiles);
		RD::Uniform u_previous_visible_lights(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 6, { nearest_sampler, previous_visible_lights });

		RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, pipelines[SAMPLE_MODE_TILES].get_rid());
		RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader_rid, 0, u_params, u_depth, u_omni_lights, u_spot_lights, u_cluster, u_tiles, u_previous_visible_lights), 0);
		// One thread for each tile.
		RD::get_singleton()->compute_list_dispatch_threads(compute_list, tile_count.width, tile_count.height, 1);
	}

	RD::get_singleton()->compute_list_end();
	RENDER_TIMESTAMP("Stochastic Lighting: Sampling");
	compute_list = RD::get_singleton()->compute_list_begin();

	{
		const bool use_ray_traced_shadows = p_settings.ray_traced_shadow_scene.is_valid();
		int mode = SAMPLE_MODE_LIGHTING;
		mode += use_denoiser ? LIGHTING_FEATURE_DENOISER : 0;
		mode += use_ray_traced_shadows ? LIGHTING_FEATURE_RAY_TRACED_SHADOWS : 0;
		mode += p_settings.use_projectors ? LIGHTING_FEATURE_PROJECTORS : 0;
		RID shader_rid = shader.version_get_shader(shader_version, mode);

		RD::Uniform u_normal_roughness(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 4, { nearest_sampler, p_settings.normal_roughness });
		RD::Uniform u_tiles(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 5, { nearest_sampler, tiles });
		RD::Uniform u_visible_lights(RD::UNIFORM_TYPE_IMAGE, 6, visible_lights);
		RD::Uniform u_shadow_atlas_compare(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 7, { p_settings.shadow_sampler, p_settings.shadow_atlas });
		RD::Uniform u_shadow_atlas(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 8, { linear_sampler, p_settings.shadow_atlas });
		RD::Uniform u_diffuse(RD::UNIFORM_TYPE_IMAGE, 9, p_render_buffers->get_texture_slice(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING, LAYER_DIFFUSE, 0));
		RD::Uniform u_specular(RD::UNIFORM_TYPE_IMAGE, 10, p_render_buffers->get_texture_slice(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING, LAYER_SPECULAR, 0));

		LocalVector<RD::Uniform> uniforms = { u_params, u_depth, u_omni_lights, u_spot_lights, u_normal_roughness, u_tiles, u_visible_lights, u_shadow_atlas_compare, u_shadow_atlas, u_diffuse, u_specular };
		if (use_denoiser) {
			RD::Uniform u_ratio(RD::UNIFORM_TYPE_IMAGE, 11, p_render_buffers->get_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_RATIO));
			RD::Uniform u_noisy_tiles(RD::UNIFORM_TYPE_IMAGE, 12, p_render_buffers->get_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING_NOISY_TILES));
			uniforms.push_back(u_ratio);
			uniforms.push_back(u_noisy_tiles);
		}
		if (p_settings.use_projectors) {
			RD::Uniform u_projector_atlas(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 14, { p_settings.projector_sampler, p_settings.projector_atlas });
			uniforms.push_back(u_projector_atlas);
		}
		if (use_ray_traced_shadows) {
			RD::Uniform u_scene(RD::UNIFORM_TYPE_ACCELERATION_STRUCTURE, 13, p_settings.ray_traced_shadow_scene);
			uniforms.push_back(u_scene);
		}

		RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, pipelines[mode].get_rid());
		RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache_vec(shader_rid, 0, uniforms), 0);
		RD::get_singleton()->compute_list_dispatch_threads(compute_list, size.width, size.height, 1);
	}

	RD::get_singleton()->compute_list_end();

	r_state.visible_lights_index = 1 - r_state.visible_lights_index;
	r_state.visible_lights_valid = true;

	RD::get_singleton()->draw_command_end_label();

	if (use_denoiser) {
		_denoise(p_render_buffers, r_state, p_settings);
	}
}
