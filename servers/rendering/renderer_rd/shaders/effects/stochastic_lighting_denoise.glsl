#[compute]

#version 450

#VERSION_DEFINES

// Denoiser for stochastic lighting. It is based on "Spatiotemporal Variance-Guided Filtering" by Schied et al.
//
// This filters the ratio between the stochastic estimate and the noiseless sum of all lights (see `stochastic_lighting.glsl`).
// - Temporal pass: accumulates the ratio over time. History is found by the position in the world rather than with motion
//   vectors. They're not available yet at this point, and lighting doesn't move along with objects either way.
// - Spatial pass: runs multiple times with an increasing step size. The last one also multiplies the ratio by the noiseless light.
//
// History layers:
// - Diffuse and specular: RGB is the ratio, A is the average of its squared luminance.
//   All are negative if the pixel must be ignored.
// - Surface: RG is the octahedral-encoded normal, B is the depth in view space, A is the number of accumulated frames.
//   This is 0 if the pixel must be ignored.

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

#include "../oct_inc.glsl"

// Limits how long it takes to react to changes in the ratio.
#define MAX_ACCUMULATED_FRAMES 32.0
// Variance can't be known from a single frame, so start with a high value.
#define INITIAL_VARIANCE 1.0

#define HALF_MAX 65504.0

#define FLAG_ORTHOGONAL 1u
#define FLAG_HISTORY_VALID 2u

#define SPATIAL_FLAG_FIRST 1u
#define SPATIAL_FLAG_LAST 2u

layout(set = 0, binding = 0, std140) uniform Params {
	mat4 view_to_previous_view;
	mat4 reprojection; // Previous projection, but with the jitter of this frame.

	vec4 view_position_params; // Scale and offset from UV to view position at depth 1.0.
	vec4 previous_view_position_params;

	// To get the view space depth from the depth buffer: -(depth * x + y) / (depth * z + w).
	vec4 depth_params;

	ivec2 screen_size;
	uint flags;
	uint pad;
}
params;

#ifdef MODE_TEMPORAL

layout(set = 0, binding = 1) uniform sampler2D depth_buffer;
layout(set = 0, binding = 2) uniform sampler2D normal_roughness_buffer;
layout(set = 0, binding = 3) uniform sampler2D diffuse_input;
layout(set = 0, binding = 4) uniform sampler2D specular_input;
layout(set = 0, binding = 5) uniform sampler2D diffuse_history;
layout(set = 0, binding = 6) uniform sampler2D specular_history;
layout(set = 0, binding = 7) uniform sampler2D surface_history;
layout(rgba16f, set = 0, binding = 8) uniform restrict writeonly image2D diffuse_output;
layout(rgba16f, set = 0, binding = 9) uniform restrict writeonly image2D specular_output;
layout(rgba16f, set = 0, binding = 10) uniform restrict writeonly image2D surface_output;

#endif // MODE_TEMPORAL

#ifdef MODE_SPATIAL

layout(set = 0, binding = 1) uniform sampler2D diffuse_input;
layout(set = 0, binding = 2) uniform sampler2D specular_input;
layout(set = 0, binding = 3) uniform sampler2D surface_buffer;
// The last pass multiplies these by the ratio.
layout(rgba16f, set = 0, binding = 4) uniform restrict image2D diffuse_output;
layout(rgba16f, set = 0, binding = 5) uniform restrict image2D specular_output;

layout(push_constant, std430) uniform PushConstant {
	int step_size;
	uint flags;
	uint pad[2];
}
push_constant;

#endif // MODE_SPATIAL

// Rounds to the nearest value that can be stored in a half-precision float.
// Without this, hardware is allowed to round towards zero, and the error of doing that adds up when accumulating many frames.
vec4 round_to_half(vec4 value) {
	return uintBitsToFloat((floatBitsToUint(clamp(value, vec4(0.0), vec4(HALF_MAX - 32.0))) + 0x1000u) & 0xFFFFE000u);
}

vec3 decode_normal(vec2 encoded_normal) {
	return oct_to_vec3(encoded_normal * 2.0 - 1.0);
}

float ratio_luminance(vec3 ratio) {
	// The ratio is relative to each channel, so all channels are equally important.
	return dot(ratio, vec3(1.0 / 3.0));
}

vec3 get_view_position(ivec2 pixel, float depth, vec4 position_params) {
	vec2 uv = (vec2(pixel) + 0.5) / vec2(params.screen_size);
	vec2 position = uv * position_params.xy + position_params.zw;
	if (!bool(params.flags & FLAG_ORTHOGONAL)) {
		position *= depth;
	}
	return vec3(position, -depth);
}

#ifdef MODE_TEMPORAL

// Returns how much of the history can be kept, which is less if lighting has changed (for example due to a moving shadow).
//
// To tell apart changes from noise, this compares the average of many pixels in this frame to the average of the same
// ones in the history. Details that don't change are part of both, so they have no influence.
// `r_max_ratio` is the highest ratio of the surrounding pixels in this frame.
float get_history_confidence(ivec2 pixel, ivec2 previous_pixel, out vec3 r_max_ratio) {
	r_max_ratio = vec3(0.0);
	const int RADIUS = 2;
	const int STEP = 2; // Consider a larger area without having to read every pixel.
	vec3 sum = vec3(0.0);
	vec3 history_sum = vec3(0.0);
	float variance_sum = 0.0;
	float count = 0.0;
	for (int y = -RADIUS; y <= RADIUS; y++) {
		for (int x = -RADIUS; x <= RADIUS; x++) {
			ivec2 offset = ivec2(x, y) * STEP;
			ivec2 tap_pixel = pixel + offset;
			ivec2 previous_tap_pixel = previous_pixel + offset;
			if (any(lessThan(min(tap_pixel, previous_tap_pixel), ivec2(0))) || any(greaterThanEqual(max(tap_pixel, previous_tap_pixel), params.screen_size))) {
				continue;
			}
			vec4 tap = texelFetch(diffuse_input, tap_pixel, 0);
			vec4 history_tap = texelFetch(diffuse_history, previous_tap_pixel, 0);
			if (tap.a == 0.0 || history_tap.a < 0.0) { // Not lit.
				continue;
			}
			float history_average = ratio_luminance(history_tap.rgb);
			sum += tap.rgb;
			if (x != 0 || y != 0) {
				r_max_ratio = max(r_max_ratio, tap.rgb);
			}
			history_sum += history_tap.rgb;
			variance_sum += max(history_tap.a - history_average * history_average, 0.0);
			count += 1.0;
		}
	}

	if (count < 2.0) {
		r_max_ratio = vec3(HALF_MAX);
		return 1.0;
	}
	vec3 difference = abs(sum - history_sum) / count;
	// Standard error of the average. The minimum value ignores small changes, which are hard to see,
	// and accounts for noise shared by all pixels of a tile when there are many lights.
	float standard_error = sqrt(variance_sum) / count + 0.01;
	// A single channel has more noise than the average of all.
	float relevant_difference = max(ratio_luminance(difference), max(max(difference.r, difference.g), difference.b) * 0.6);
	return 1.0 - smoothstep(1.0, 3.0, relevant_difference / standard_error);
}

vec4 accumulate(vec4 history, vec4 value, float frames, float history_confidence) {
	vec4 result = mix(history, value, 1.0 / frames);
	// If lighting has changed, the amount of noise is still about the same, only its average is different.
	float history_average = ratio_luminance(history.rgb);
	float average = ratio_luminance(result.rgb);
	float variance = max(history.a - history_average * history_average, 0.0);
	result.a = mix(average * average + variance, result.a, history_confidence);
	return result;
}

void main() {
	ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pixel, params.screen_size))) {
		return;
	}

	float raw_depth = texelFetch(depth_buffer, pixel, 0).r;
	vec4 diffuse = texelFetch(diffuse_input, pixel, 0);
	if (raw_depth == 0.0 || diffuse.a == 0.0) { // Sky, or not lit.
		imageStore(diffuse_output, pixel, vec4(-1.0));
		imageStore(specular_output, pixel, vec4(-1.0));
		imageStore(surface_output, pixel, vec4(0.0));
		return;
	}
	vec3 specular = texelFetch(specular_input, pixel, 0).rgb;

	vec2 depth_ratio = vec2(raw_depth * params.depth_params.x + params.depth_params.y, raw_depth * params.depth_params.z + params.depth_params.w);
	float depth = min(-depth_ratio.x / depth_ratio.y, HALF_MAX);
	vec3 normal = normalize(texelFetch(normal_roughness_buffer, pixel, 0).xyz * 2.0 - 1.0);

	vec4 new_diffuse = vec4(diffuse.rgb, 0.0);
	vec4 new_specular = vec4(specular, 0.0);
	new_diffuse.a = min(ratio_luminance(new_diffuse.rgb) * ratio_luminance(new_diffuse.rgb), HALF_MAX);
	new_specular.a = min(ratio_luminance(new_specular.rgb) * ratio_luminance(new_specular.rgb), HALF_MAX);

	vec4 history_diffuse = vec4(0.0);
	vec4 history_specular = vec4(0.0);
	float history_frames = 0.0;
	float history_weight = 0.0;
	float history_confidence = 1.0;

	if (bool(params.flags & FLAG_HISTORY_VALID)) {
		vec3 previous_position = (params.view_to_previous_view * vec4(get_view_position(pixel, depth, params.view_position_params), 1.0)).xyz;
		vec3 previous_normal = mat3(params.view_to_previous_view) * normal;
		vec4 previous_clip = params.reprojection * vec4(previous_position, 1.0);

		if (previous_clip.w > 0.0) {
			vec2 previous_pixel = (previous_clip.xy / previous_clip.w * 0.5 + 0.5) * vec2(params.screen_size) - 0.5;
			// Avoid discarding pixels at the edges of the screen due to a lack of precision.
			previous_pixel = mix(previous_pixel, round(previous_pixel), lessThan(abs(previous_pixel - round(previous_pixel)), vec2(0.01)));
			ivec2 base_pixel = ivec2(floor(previous_pixel));
			vec2 blend = previous_pixel - vec2(base_pixel);
			float max_plane_distance = 0.01 * abs(previous_position.z);

			// Bilinear filtering, but only using pixels that belong to the same surface.
			for (int i = 0; i < 4; i++) {
				ivec2 offset = ivec2(i & 1, i >> 1);
				ivec2 tap_pixel = base_pixel + offset;
				vec2 tap_weights = mix(vec2(1.0) - blend, blend, vec2(offset));
				float tap_weight = tap_weights.x * tap_weights.y;
				if (tap_weight <= 0.0 || any(lessThan(tap_pixel, ivec2(0))) || any(greaterThanEqual(tap_pixel, params.screen_size))) {
					continue;
				}

				vec4 tap_surface = texelFetch(surface_history, tap_pixel, 0);
				if (tap_surface.a == 0.0) {
					continue;
				}
				vec3 tap_position = get_view_position(tap_pixel, tap_surface.b, params.previous_view_position_params);
				if (abs(dot(tap_position - previous_position, previous_normal)) > max_plane_distance) {
					continue;
				}
				if (dot(decode_normal(tap_surface.rg), previous_normal) < 0.8) {
					continue;
				}

				history_diffuse += texelFetch(diffuse_history, tap_pixel, 0) * tap_weight;
				history_specular += texelFetch(specular_history, tap_pixel, 0) * tap_weight;
				history_frames += tap_surface.a * tap_weight;
				history_weight += tap_weight;
			}

			if (history_weight > 0.01) {
				vec3 max_ratio;
				history_confidence = get_history_confidence(pixel, ivec2(round(previous_pixel)), max_ratio);
				if (history_confidence < 1.0) {
					// Without much history, a single sample that is far brighter than all others would be visible.
					vec3 max_specular_ratio = vec3(0.0);
					for (int i = 0; i < 4; i++) {
						ivec2 tap_pixel = pixel + (ivec2(i & 1, i >> 1) * 2 - 1);
						tap_pixel = clamp(tap_pixel, ivec2(0), params.screen_size - 1);
						max_specular_ratio = max(max_specular_ratio, texelFetch(specular_input, tap_pixel, 0).rgb);
					}
					new_diffuse.rgb = min(new_diffuse.rgb, max_ratio);
					new_specular.rgb = min(new_specular.rgb, max_specular_ratio);
					new_diffuse.a = min(ratio_luminance(new_diffuse.rgb) * ratio_luminance(new_diffuse.rgb), HALF_MAX);
					new_specular.a = min(ratio_luminance(new_specular.rgb) * ratio_luminance(new_specular.rgb), HALF_MAX);
				}
			}
		}
	}

	float frames = 1.0;
	if (history_weight > 0.01) {
		frames = min(history_frames / history_weight * history_confidence + 1.0, MAX_ACCUMULATED_FRAMES);
		new_diffuse = accumulate(history_diffuse / history_weight, new_diffuse, frames, history_confidence);
		new_specular = accumulate(history_specular / history_weight, new_specular, frames, history_confidence);
	} else {
		new_diffuse.a += INITIAL_VARIANCE;
		new_specular.a += INITIAL_VARIANCE;
	}

	imageStore(diffuse_output, pixel, round_to_half(new_diffuse));
	imageStore(specular_output, pixel, round_to_half(new_specular));
	imageStore(surface_output, pixel, vec4(vec3_to_oct(normal), depth, frames));
}

#endif // MODE_TEMPORAL

#ifdef MODE_SPATIAL

// Returns the ratio, with its variance in the alpha channel.
vec4 load_ratio(sampler2D input_buffer, ivec2 pixel, float frames) {
	vec4 ratio = texelFetch(input_buffer, pixel, 0);
	if (bool(push_constant.flags & SPATIAL_FLAG_FIRST)) {
		float average = ratio_luminance(ratio.rgb);
		float variance = max(ratio.a - average * average, 0.0);
		ratio.a = variance / frames;
	}
	return ratio;
}

// Reduces the weight if the difference can't be explained by noise.
float get_ratio_weight(vec4 a, vec4 b) {
	const float strength = 3.0;
	return exp(-abs(ratio_luminance(a.rgb) - ratio_luminance(b.rgb)) / (strength * sqrt(a.a + b.a) + 0.001));
}

void store_ratio(vec4 diffuse, vec4 specular, ivec2 pixel) {
	if (bool(push_constant.flags & SPATIAL_FLAG_LAST)) {
		vec4 diffuse_light = imageLoad(diffuse_output, pixel);
		vec4 specular_light = imageLoad(specular_output, pixel);
		imageStore(diffuse_output, pixel, round_to_half(vec4(diffuse_light.rgb * diffuse.rgb, diffuse_light.a)));
		imageStore(specular_output, pixel, round_to_half(vec4(specular_light.rgb * specular.rgb, specular_light.a)));
	} else {
		imageStore(diffuse_output, pixel, round_to_half(diffuse));
		imageStore(specular_output, pixel, round_to_half(specular));
	}
}

void main() {
	ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pixel, params.screen_size))) {
		return;
	}

	vec4 surface = texelFetch(surface_buffer, pixel, 0);
	if (surface.a == 0.0) { // There is no light, which won't change by multiplying it.
		store_ratio(vec4(1.0), vec4(1.0), pixel);
		return;
	}

	vec3 position = get_view_position(pixel, surface.b, params.view_position_params);
	vec3 normal = decode_normal(surface.rg);

	const float kernel[2] = { 0.5, 0.25 };
	const float center_weight = kernel[0] * kernel[0];

	vec4 diffuse = load_ratio(diffuse_input, pixel, surface.a);
	vec4 specular = load_ratio(specular_input, pixel, surface.a);
	vec4 diffuse_sum = vec4(diffuse.rgb * center_weight, diffuse.a * center_weight * center_weight);
	vec4 specular_sum = vec4(specular.rgb * center_weight, specular.a * center_weight * center_weight);
	float diffuse_weight_sum = center_weight;
	float specular_weight_sum = center_weight;

	// The distance must be larger than the precision of the depth in the history buffer.
	float inv_plane_distance = 1.0 / (0.003 * surface.b);

	for (int y = -1; y <= 1; y++) {
		for (int x = -1; x <= 1; x++) {
			ivec2 tap_pixel = pixel + ivec2(x, y) * push_constant.step_size;
			if ((x == 0 && y == 0) || any(lessThan(tap_pixel, ivec2(0))) || any(greaterThanEqual(tap_pixel, params.screen_size))) {
				continue;
			}

			vec4 tap_surface = texelFetch(surface_buffer, tap_pixel, 0);
			if (tap_surface.a == 0.0) {
				continue;
			}

			vec3 tap_position = get_view_position(tap_pixel, tap_surface.b, params.view_position_params);
			float plane_distance = abs(dot(tap_position - position, normal));
			float normal_weight = clamp(dot(decode_normal(tap_surface.rg), normal), 0.0, 1.0);
			normal_weight *= normal_weight; // ^2
			normal_weight *= normal_weight; // ^4
			normal_weight *= normal_weight; // ^8
			normal_weight *= normal_weight; // ^16
			float weight = kernel[abs(x)] * kernel[abs(y)] * exp(-plane_distance * inv_plane_distance);
			weight *= normal_weight;

			vec4 tap_diffuse = load_ratio(diffuse_input, tap_pixel, tap_surface.a);
			float diffuse_weight = weight * get_ratio_weight(diffuse, tap_diffuse);
			diffuse_sum += vec4(tap_diffuse.rgb * diffuse_weight, tap_diffuse.a * diffuse_weight * diffuse_weight);
			diffuse_weight_sum += diffuse_weight;

			// Specular depends more on the normal.
			vec4 tap_specular = load_ratio(specular_input, tap_pixel, tap_surface.a);
			float specular_weight = weight * normal_weight * get_ratio_weight(specular, tap_specular);
			specular_sum += vec4(tap_specular.rgb * specular_weight, tap_specular.a * specular_weight * specular_weight);
			specular_weight_sum += specular_weight;
		}
	}

	diffuse_sum /= vec4(vec3(diffuse_weight_sum), diffuse_weight_sum * diffuse_weight_sum);
	specular_sum /= vec4(vec3(specular_weight_sum), specular_weight_sum * specular_weight_sum);

	store_ratio(diffuse_sum, specular_sum, pixel);
}

#endif // MODE_SPATIAL
