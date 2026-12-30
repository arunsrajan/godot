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
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

using namespace RendererRD;

StochasticLighting::StochasticLighting() {
	Vector<String> modes;
	modes.push_back("\n");
	shader.initialize(modes);
	shader_version = shader.version_create();
	pipeline.create_compute_pipeline(shader.version_get_shader(shader_version, 0));
}

StochasticLighting::~StochasticLighting() {
	pipeline.free();
	shader.version_free(shader_version);
}

void StochasticLighting::process(Ref<RenderSceneBuffersRD> p_render_buffers, const Settings &p_settings) {
	UniformSetCacheRD *uniform_set_cache = UniformSetCacheRD::get_singleton();
	ERR_FAIL_NULL(uniform_set_cache);
	MaterialStorage *material_storage = MaterialStorage::get_singleton();
	ERR_FAIL_NULL(material_storage);
	ERR_FAIL_COND(p_render_buffers.is_null());
	ERR_FAIL_COND_MSG(p_render_buffers->get_view_count() != 1, "Stochastic lighting doesn't support multiview.");

	if (!p_render_buffers->has_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING)) {
		p_render_buffers->create_texture(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING, RD::DATA_FORMAT_R16G16B16A16_SFLOAT, RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT, RD::TEXTURE_SAMPLES_1, Size2i(), LAYER_MAX);
	}

	RD::get_singleton()->draw_command_begin_label("Stochastic Lighting");

	const Size2i size = p_render_buffers->get_internal_size();
	const uint32_t cluster_width = Math::division_round_up((uint32_t)size.width, p_settings.cluster_size);
	const uint32_t cluster_height = Math::division_round_up((uint32_t)size.height, p_settings.cluster_size);

	PushConstant push_constant;
	memset(&push_constant, 0, sizeof(PushConstant));
	MaterialStorage::store_camera(p_settings.projection.inverse(), push_constant.inv_projection);
	push_constant.screen_size[0] = size.width;
	push_constant.screen_size[1] = size.height;
	push_constant.cluster_shift = Math::get_shift_from_power_of_2(p_settings.cluster_size);
	push_constant.cluster_width = cluster_width;
	push_constant.max_cluster_element_count_div_32 = p_settings.max_cluster_elements / 32;
	push_constant.cluster_type_size = cluster_width * cluster_height * (push_constant.max_cluster_element_count_div_32 + 32);
	push_constant.first_omni_light = p_settings.first_omni_light;
	push_constant.first_spot_light = p_settings.first_spot_light;
	push_constant.z_far = p_settings.z_far;
	push_constant.sample_count = CLAMP(p_settings.sample_count, 1u, MAX_SAMPLES);
	push_constant.frame_and_flags = (p_settings.frame << 8) | (p_settings.debug_samples ? FLAG_DEBUG_SAMPLES : 0);

	RID shader_rid = shader.version_get_shader(shader_version, 0);
	RID nearest_sampler = material_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);

	RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, { nearest_sampler, p_render_buffers->get_depth_texture(0) });
	RD::Uniform u_normal_roughness(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, { nearest_sampler, p_settings.normal_roughness });
	RD::Uniform u_omni_lights(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, p_settings.omni_light_buffer);
	RD::Uniform u_spot_lights(RD::UNIFORM_TYPE_STORAGE_BUFFER, 3, p_settings.spot_light_buffer);
	RD::Uniform u_cluster(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, p_settings.cluster_buffer);
	RD::Uniform u_diffuse(RD::UNIFORM_TYPE_IMAGE, 5, p_render_buffers->get_texture_slice(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING, LAYER_DIFFUSE, 0));
	RD::Uniform u_specular(RD::UNIFORM_TYPE_IMAGE, 6, p_render_buffers->get_texture_slice(RB_SCOPE_STOCHASTIC_LIGHTING, RB_STOCHASTIC_LIGHTING, LAYER_SPECULAR, 0));

	RD::ComputeListID compute_list = RD::get_singleton()->compute_list_begin();
	RD::get_singleton()->compute_list_bind_compute_pipeline(compute_list, pipeline.get_rid());
	RD::get_singleton()->compute_list_bind_uniform_set(compute_list, uniform_set_cache->get_cache(shader_rid, 0, u_depth, u_normal_roughness, u_omni_lights, u_spot_lights, u_cluster, u_diffuse, u_specular), 0);
	RD::get_singleton()->compute_list_set_push_constant(compute_list, &push_constant, sizeof(PushConstant));
	RD::get_singleton()->compute_list_dispatch_threads(compute_list, size.width, size.height, 1);
	RD::get_singleton()->compute_list_end();

	RD::get_singleton()->draw_command_end_label();
}
