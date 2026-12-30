/**************************************************************************/
/*  stochastic_lighting.h                                                 */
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

#pragma once

#include "servers/rendering/renderer_rd/pipeline_deferred_rd.h"
#include "servers/rendering/renderer_rd/shaders/effects/stochastic_lighting.glsl.gen.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"

#define RB_SCOPE_STOCHASTIC_LIGHTING SNAME("rb_stochastic_lighting")

#define RB_STOCHASTIC_LIGHTING SNAME("lighting")

namespace RendererRD {

class StochasticLighting {
public:
	static constexpr uint32_t MAX_SAMPLES = 8; // Must match the shader.

	// Layers of the output texture. Must match the scene shader.
	enum Layer {
		LAYER_DIFFUSE,
		LAYER_SPECULAR,
		LAYER_MAX,
	};

	struct Settings {
		Projection projection; // Must be the one used to render the depth buffer, including depth correction and jitter.
		float z_far = 0.0;

		RID normal_roughness;
		RID omni_light_buffer;
		RID spot_light_buffer;
		// Only lights starting from these indices are sampled.
		uint32_t first_omni_light = 0;
		uint32_t first_spot_light = 0;

		RID cluster_buffer;
		uint32_t cluster_size = 0;
		uint32_t max_cluster_elements = 0;

		uint32_t sample_count = 1;
		uint32_t frame = 0;
		bool debug_samples = false;
	};

	StochasticLighting();
	~StochasticLighting();

	void process(Ref<RenderSceneBuffersRD> p_render_buffers, const Settings &p_settings);

private:
	enum Flags {
		FLAG_DEBUG_SAMPLES = 1 << 0,
	};

	// Must match the shader.
	struct PushConstant {
		float inv_projection[16];

		int32_t screen_size[2];
		uint32_t cluster_shift;
		uint32_t cluster_width;

		uint32_t cluster_type_size;
		uint32_t max_cluster_element_count_div_32;
		uint32_t first_omni_light;
		uint32_t first_spot_light;

		float z_far;
		uint32_t sample_count;
		uint32_t frame_and_flags;
		uint32_t pad;
	};
	static_assert(sizeof(PushConstant) <= 128, "Push constant can't be larger than 128 bytes.");

	StochasticLightingShaderRD shader;
	RID shader_version;
	PipelineDeferredRD pipeline;
};

} // namespace RendererRD
