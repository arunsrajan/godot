#[compute]

#version 450

#VERSION_DEFINES

// Denoiser for stochastic lighting. It is based on "Spatiotemporal Variance-Guided Filtering" by Schied et al.
//
// This filters the ratio between the stochastic estimate and the noiseless sum of all lights (see `stochastic_lighting.glsl`).
// - Tile pass: finds tiles where lighting has changed, and tiles without noise that can be skipped by all other passes.
// - Temporal pass: accumulates the ratio over time. History is found by the position in the world rather than with motion
//   vectors. They're not available yet at this point, and lighting doesn't move along with objects either way.
// - Spatial pass: runs multiple times with an increasing step size. The last one also multiplies the ratio by the noiseless light.
//
// The time spent here is mostly due to reading textures. Everything that is read for many pixels is packed as tightly as possible.

#ifdef MODE_TILES
// One workgroup for each tile, and one thread for each pixel that is used.
layout(local_size_x = 4, local_size_y = 8, local_size_z = 1) in;
#else
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
#endif

#include "../oct_inc.glsl"
#include "stochastic_lighting_inc.glsl"

// Limits how long it takes to react to changes in the ratio.
#define MAX_ACCUMULATED_FRAMES 32.0
// Variance can't be known from a single frame, so start with a high value.
#define INITIAL_VARIANCE 1.0
// Tiles are skipped if they and all tiles around them had no noise for this many frames.
#define QUIET_FRAMES 16.0
#define HALF_MAX 65504.0

#define FLAG_ORTHOGONAL 1u
#define FLAG_HISTORY_VALID 2u

#define SPATIAL_FLAG_LAST 1u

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

// Tile state: R is how much of the history to keep, G is the average variance, B is the number of frames without any noise.

#ifdef MODE_TILES

layout(set = 0, binding = 1) uniform sampler2D depth_buffer;
layout(set = 0, binding = 2) uniform usampler2D ratio_input;
layout(set = 0, binding = 3) uniform usampler2D noisy_tiles;
layout(set = 0, binding = 4) uniform sampler2D previous_tile_state;
layout(set = 0, binding = 5) uniform sampler2D diffuse_history;
layout(set = 0, binding = 6) uniform usampler2D surface_history;
layout(rgba16f, set = 0, binding = 7) uniform restrict writeonly image2D tile_state_output;

#endif // MODE_TILES

#ifdef MODE_TEMPORAL

layout(set = 0, binding = 1) uniform sampler2D depth_buffer;
layout(set = 0, binding = 2) uniform sampler2D normal_roughness_buffer;
layout(set = 0, binding = 3) uniform usampler2D ratio_input;
layout(set = 0, binding = 4) uniform sampler2D tile_state;
// RGB is the ratio, A is the average of its squared luminance.
layout(set = 0, binding = 5) uniform sampler2D diffuse_history;
layout(set = 0, binding = 6) uniform sampler2D specular_history;
layout(set = 0, binding = 7) uniform usampler2D surface_history;
layout(set = 0, binding = 8) uniform sampler2D frames_history; // Divided by `MAX_ACCUMULATED_FRAMES`.
layout(rgba16f, set = 0, binding = 9) uniform restrict writeonly image2D diffuse_output;
layout(rgba16f, set = 0, binding = 10) uniform restrict writeonly image2D specular_output;
layout(r32ui, set = 0, binding = 11) uniform restrict writeonly uimage2D surface_output;
layout(r8, set = 0, binding = 12) uniform restrict writeonly image2D frames_output;
// Only used by the spatial pass.
layout(rg32ui, set = 0, binding = 13) uniform restrict writeonly uimage2D ratio_output;
layout(rg16f, set = 0, binding = 14) uniform restrict writeonly image2D noise_output; // Standard deviation of diffuse and specular.

#endif // MODE_TEMPORAL

#ifdef MODE_SPATIAL

layout(set = 0, binding = 1) uniform usampler2D ratio_input;
layout(set = 0, binding = 2) uniform usampler2D surface_buffer;
layout(set = 0, binding = 3) uniform sampler2D noise_buffer;
layout(set = 0, binding = 4) uniform sampler2D tile_state;
layout(rg32ui, set = 0, binding = 5) uniform restrict writeonly uimage2D ratio_output;
// The last pass multiplies these by the ratio.
layout(rgba16f, set = 0, binding = 6) uniform restrict image2D diffuse_output;
layout(rgba16f, set = 0, binding = 7) uniform restrict image2D specular_output;

layout(push_constant, std430) uniform PushConstant {
	ivec2 offset; // Of the first sample. The others are rotated by 90 degrees each.
	float noise_scale;
	uint flags;
}
push_constant;

#endif // MODE_SPATIAL

// Rounds to the nearest value that can be stored in a half-precision float.
// Without this, hardware is allowed to round towards zero, and the error of doing that adds up when accumulating many frames.
vec4 round_to_half(vec4 value) {
	return uintBitsToFloat((floatBitsToUint(clamp(value, vec4(0.0), vec4(HALF_MAX - 32.0))) + 0x1000u) & 0xFFFFE000u);
}

// The surface is stored as octahedral-encoded normal in the lower bits, and depth in the upper bits. 0 if the pixel must be ignored.
uint pack_surface(vec3 normal, float depth) {
	uvec2 packed_normal = uvec2(clamp(vec3_to_oct(normal), 0.0, 1.0) * 255.0 + 0.5);
	return packed_normal.x | (packed_normal.y << 8) | (packHalf2x16(vec2(min(depth, HALF_MAX), 0.0)) << 16);
}

vec3 get_surface_normal(uint surface) {
	return oct_to_vec3(vec2(uvec2(surface, surface >> 8) & 0xFFu) * (2.0 / 255.0) - 1.0);
}

float get_surface_depth(uint surface) {
	return unpackHalf2x16(surface >> 16).x;
}

float ratio_luminance(vec3 ratio) {
	// The ratio is relative to each channel, so all channels are equally important.
	return dot(ratio, vec3(1.0 / 3.0));
}

float get_view_depth(float raw_depth) {
	return -(raw_depth * params.depth_params.x + params.depth_params.y) / (raw_depth * params.depth_params.z + params.depth_params.w);
}

vec3 get_view_position(ivec2 pixel, float depth, vec4 position_params) {
	vec2 uv = (vec2(pixel) + 0.5) / vec2(params.screen_size);
	vec2 position = uv * position_params.xy + position_params.zw;
	if (!bool(params.flags & FLAG_ORTHOGONAL)) {
		position *= depth;
	}
	return vec3(position, -depth);
}

// Returns the position in pixels, where whole numbers are the center of a pixel.
bool reproject(vec3 position, out vec3 r_previous_position, out vec2 r_previous_pixel) {
	r_previous_position = (params.view_to_previous_view * vec4(position, 1.0)).xyz;
	vec4 clip = params.reprojection * vec4(r_previous_position, 1.0);
	r_previous_pixel = (clip.xy / clip.w * 0.5 + 0.5) * vec2(params.screen_size) - 0.5;
	return clip.w > 0.0;
}

#ifdef MODE_TILES

#define THREAD_COUNT (gl_WorkGroupSize.x * gl_WorkGroupSize.y)

// The ratio and variance, the ratio and count, and the position in the previous frame.
shared vec4 shared_history[THREAD_COUNT];
shared vec4 shared_ratio[THREAD_COUNT];
shared vec2 shared_previous_pixel[THREAD_COUNT];

// Reads a single pixel, and stores it for the entire workgroup if it can be compared to the history.
void load_pixel(ivec2 tile) {
	// Half of the pixels are enough, use a checkerboard pattern.
	ivec2 pixel = tile * TILE_SIZE + ivec2(gl_LocalInvocationID.x * 2 + (gl_LocalInvocationID.y & 1), gl_LocalInvocationID.y);
	if (!bool(params.flags & FLAG_HISTORY_VALID) || any(greaterThanEqual(pixel, params.screen_size))) {
		return;
	}
	uint packed_ratio = texelFetch(ratio_input, pixel, 0).r;
	if (packed_ratio == RATIO_NOT_LIT) {
		return;
	}
	float depth = get_view_depth(texelFetch(depth_buffer, pixel, 0).r);
	vec3 previous_position;
	vec2 previous_position_pixel;
	if (!reproject(get_view_position(pixel, depth, params.view_position_params), previous_position, previous_position_pixel)) {
		return;
	}
	ivec2 previous_pixel = ivec2(round(previous_position_pixel));
	if (any(lessThan(previous_pixel, ivec2(0))) || any(greaterThanEqual(previous_pixel, params.screen_size))) {
		return;
	}
	uint previous_surface = texelFetch(surface_history, previous_pixel, 0).r;
	if (previous_surface == 0 || abs(get_surface_depth(previous_surface) + previous_position.z) > 0.02 * abs(previous_position.z)) {
		return;
	}

	vec4 history = texelFetch(diffuse_history, previous_pixel, 0);
	float history_average = ratio_luminance(history.rgb);
	shared_history[gl_LocalInvocationIndex] = vec4(history.rgb, max(history.a - history_average * history_average, 0.0));
	shared_ratio[gl_LocalInvocationIndex] = vec4(unpack_ratio(packed_ratio), 1.0);
	shared_previous_pixel[gl_LocalInvocationIndex] = previous_position_pixel;
}

// To tell apart changes in lighting from noise, this compares the average of many pixels in this frame to the average of the same
// ones in the history. Details that don't change are part of both, so they have no influence.
void main() {
	ivec2 tile = ivec2(gl_WorkGroupID.xy);

	shared_history[gl_LocalInvocationIndex] = vec4(0.0);
	shared_ratio[gl_LocalInvocationIndex] = vec4(0.0);
	shared_previous_pixel[gl_LocalInvocationIndex] = vec2(0.0);
	load_pixel(tile);
	memoryBarrierShared();
	barrier();
	if (gl_LocalInvocationIndex != 0) {
		return;
	}

	ivec2 tile_count = (params.screen_size + TILE_SIZE - 1) / TILE_SIZE;
	bool noisy = !bool(params.flags & FLAG_HISTORY_VALID);
	for (int y = -1; y <= 1; y++) {
		for (int x = -1; x <= 1; x++) {
			noisy = noisy || texelFetch(noisy_tiles, clamp(tile + ivec2(x, y), ivec2(0), tile_count - 1), 0).r != 0;
		}
	}

	vec4 history_sum = vec4(0.0);
	vec4 ratio_sum = vec4(0.0);
	vec2 previous_pixel_sum = vec2(0.0);
	for (uint i = 0; i < THREAD_COUNT; i++) {
		history_sum += shared_history[i];
		ratio_sum += shared_ratio[i];
		previous_pixel_sum += shared_previous_pixel[i];
	}
	float count = ratio_sum.a;

	float confidence = 1.0;
	float variance = 0.0;
	float quiet_frames = 0.0;
	if (count > 0.0) {
		vec3 difference = abs(ratio_sum.rgb - history_sum.rgb) / count;
		variance = history_sum.a / count;
		// Standard error of the average. The minimum value ignores small changes, which are hard to see,
		// and accounts for noise shared by all pixels of a tile when there are many lights.
		float standard_error = sqrt(variance / count) + 0.01;
		// A single channel has more noise than the average of all.
		float relevant_difference = max(ratio_luminance(difference), max(max(difference.r, difference.g), difference.b) * 0.6);
		confidence = 1.0 - smoothstep(1.0, 3.0, relevant_difference / standard_error);

		if (!noisy) {
			ivec2 previous_tile = ivec2(previous_pixel_sum / count) / TILE_SIZE;
			quiet_frames = QUIET_FRAMES;
			for (int y = -1; y <= 1; y++) {
				for (int x = -1; x <= 1; x++) {
					quiet_frames = min(quiet_frames, texelFetch(previous_tile_state, clamp(previous_tile + ivec2(x, y), ivec2(0), tile_count - 1), 0).b + 1.0);
				}
			}
		}
	} else if (!noisy) {
		// Not lit, or just became visible.
		quiet_frames = QUIET_FRAMES;
	}

	imageStore(tile_state_output, tile, vec4(confidence, variance, quiet_frames, 0.0));
}

#endif // MODE_TILES

#ifdef MODE_TEMPORAL

vec4 accumulate(vec4 history, vec4 value, float frames, float history_confidence) {
	vec4 result = mix(history, value, 1.0 / frames);
	// If lighting has changed, the amount of noise is still about the same, only its average is different.
	float history_average = ratio_luminance(history.rgb);
	float average = ratio_luminance(result.rgb);
	float variance = max(history.a - history_average * history_average, 0.0);
	result.a = mix(average * average + variance, result.a, history_confidence);
	return result;
}

vec4 add_squared_luminance(vec3 ratio) {
	float ratio_average = ratio_luminance(ratio);
	return vec4(ratio, min(ratio_average * ratio_average, HALF_MAX));
}

float get_variance(vec4 ratio) {
	float average = ratio_luminance(ratio.rgb);
	return max(ratio.a - average * average, 0.0);
}

void main() {
	ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pixel, params.screen_size))) {
		return;
	}

	uvec2 packed_ratio = texelFetch(ratio_input, pixel, 0).rg;
	if (packed_ratio.r == RATIO_NOT_LIT) {
		imageStore(surface_output, pixel, uvec4(0));
		return;
	}

	float depth = get_view_depth(texelFetch(depth_buffer, pixel, 0).r);
	vec3 normal = normalize(texelFetch(normal_roughness_buffer, pixel, 0).xyz * 2.0 - 1.0);
	imageStore(surface_output, pixel, uvec4(pack_surface(normal, depth)));

	if (texelFetch(tile_state, pixel / TILE_SIZE, 0).b >= QUIET_FRAMES) {
		// There is no noise, and the ratio is 1.0. This must still be stored as it can be used by the next frame.
		imageStore(diffuse_output, pixel, vec4(1.0));
		imageStore(specular_output, pixel, vec4(1.0));
		imageStore(frames_output, pixel, vec4(1.0));
		return;
	}

	vec3 new_diffuse = unpack_ratio(packed_ratio.r);
	vec3 new_specular = unpack_ratio(packed_ratio.g);

	vec4 history_diffuse = vec4(0.0);
	vec4 history_specular = vec4(0.0);
	float history_frames = 0.0;
	float history_weight = 0.0;

	vec3 previous_position;
	vec2 previous_pixel;
	if (bool(params.flags & FLAG_HISTORY_VALID) && reproject(get_view_position(pixel, depth, params.view_position_params), previous_position, previous_pixel)) {
		vec3 previous_normal = mat3(params.view_to_previous_view) * normal;
		// Avoid discarding pixels at the edges of the screen due to a lack of precision.
		previous_pixel = mix(previous_pixel, round(previous_pixel), lessThan(abs(previous_pixel - round(previous_pixel)), vec2(0.01)));
		ivec2 base_pixel = ivec2(floor(previous_pixel));
		vec2 blend = previous_pixel - vec2(base_pixel);
		float max_plane_distance = 0.01 * abs(previous_position.z);

		// Bilinear filtering, but only using pixels that belong to the same surface.
		float tap_weights[4] = float[]((1.0 - blend.x) * (1.0 - blend.y), blend.x * (1.0 - blend.y), (1.0 - blend.x) * blend.y, blend.x * blend.y);
		for (int i = 0; i < 4; i++) {
			ivec2 tap_pixel = base_pixel + ivec2(i & 1, i >> 1);
			if (tap_weights[i] > 0.0) {
				bool tap_valid = false;
				if (all(greaterThanEqual(tap_pixel, ivec2(0))) && all(lessThan(tap_pixel, params.screen_size))) {
					uint tap_surface = texelFetch(surface_history, tap_pixel, 0).r;
					if (tap_surface != 0) {
						vec3 tap_position = get_view_position(tap_pixel, get_surface_depth(tap_surface), params.previous_view_position_params);
						tap_valid = abs(dot(tap_position - previous_position, previous_normal)) <= max_plane_distance && dot(get_surface_normal(tap_surface), previous_normal) >= 0.8;
					}
				}
				tap_weights[i] = tap_valid ? tap_weights[i] : 0.0;
			}
			history_weight += tap_weights[i];
		}

		if (history_weight > 0.999) {
			// All pixels can be used, so let hardware do the filtering.
			vec2 uv = (previous_pixel + 0.5) / vec2(params.screen_size);
			history_diffuse = textureLod(diffuse_history, uv, 0.0);
			history_specular = textureLod(specular_history, uv, 0.0);
			history_frames = textureLod(frames_history, uv, 0.0).r;
		} else if (history_weight > 0.01) {
			for (int i = 0; i < 4; i++) {
				if (tap_weights[i] > 0.0) {
					ivec2 tap_pixel = base_pixel + ivec2(i & 1, i >> 1);
					float tap_weight = tap_weights[i] / history_weight;
					history_diffuse += texelFetch(diffuse_history, tap_pixel, 0) * tap_weight;
					history_specular += texelFetch(specular_history, tap_pixel, 0) * tap_weight;
					history_frames += texelFetch(frames_history, tap_pixel, 0).r * tap_weight;
				}
			}
		}
	}

	vec4 diffuse;
	vec4 specular;
	float frames = 1.0;
	float tile_variance = 0.0;
	if (history_weight > 0.01) {
		vec2 tile_uv = (vec2(pixel) + 0.5) / vec2(textureSize(tile_state, 0) * TILE_SIZE);
		vec2 state = textureLod(tile_state, tile_uv, 0.0).rg;
		float history_confidence = state.r;
		tile_variance = state.g;

		if (history_confidence < 0.5) {
			// Without much history, a single sample that is far brighter than all others would be visible.
			// This makes the result darker, so don't do it if there is enough history.
			vec3 max_diffuse = vec3(0.0);
			vec3 max_specular = vec3(0.0);
			for (int i = 0; i < 8; i++) {
				ivec2 offset = ivec2(i & 1, (i >> 1) & 1) * 2 - 1;
				if (i >= 4) {
					offset = ivec2(offset.x + offset.y, offset.x - offset.y);
				}
				uvec2 tap_ratio = texelFetch(ratio_input, clamp(pixel + offset, ivec2(0), params.screen_size - 1), 0).rg;
				if (tap_ratio.r != RATIO_NOT_LIT) {
					max_diffuse = max(max_diffuse, unpack_ratio(tap_ratio.r));
					max_specular = max(max_specular, unpack_ratio(tap_ratio.g));
				}
			}
			new_diffuse = min(new_diffuse, max_diffuse);
			new_specular = min(new_specular, max_specular);
		}

		frames = min(history_frames * MAX_ACCUMULATED_FRAMES * history_confidence + 1.0, MAX_ACCUMULATED_FRAMES);
		diffuse = accumulate(history_diffuse, add_squared_luminance(new_diffuse), frames, history_confidence);
		specular = accumulate(history_specular, add_squared_luminance(new_specular), frames, history_confidence);
	} else {
		diffuse = add_squared_luminance(new_diffuse);
		specular = add_squared_luminance(new_specular);
		diffuse.a += INITIAL_VARIANCE;
		specular.a += INITIAL_VARIANCE;
	}

	imageStore(diffuse_output, pixel, round_to_half(diffuse));
	imageStore(specular_output, pixel, round_to_half(specular));
	imageStore(frames_output, pixel, vec4(frames / MAX_ACCUMULATED_FRAMES));

	imageStore(ratio_output, pixel, uvec4(pack_ratio(diffuse.rgb), pack_ratio(specular.rgb), 0, 0));
	// The variance of a single pixel is not reliable by itself.
	vec2 variance = vec2(get_variance(diffuse), get_variance(specular));
	variance = max(variance, vec2(tile_variance * 0.5));
	imageStore(noise_output, pixel, vec4(sqrt(variance / frames), 0.0, 0.0));
}

#endif // MODE_TEMPORAL

#ifdef MODE_SPATIAL

void main() {
	ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(pixel, params.screen_size))) {
		return;
	}

	bool last = bool(push_constant.flags & SPATIAL_FLAG_LAST);

	uint surface = texelFetch(surface_buffer, pixel, 0).r;
	if (surface == 0) { // There is no light, and it's never read by other pixels.
		return;
	}
	if (texelFetch(tile_state, pixel / TILE_SIZE, 0).b >= QUIET_FRAMES) {
		if (!last) {
			// May be read by pixels in other tiles.
			imageStore(ratio_output, pixel, uvec4(pack_ratio(vec3(1.0))));
		}
		return; // Light doesn't change by multiplying it by 1.0.
	}

	vec3 position = get_view_position(pixel, get_surface_depth(surface), params.view_position_params);
	vec3 normal = get_surface_normal(surface);

	uvec2 packed_ratio = texelFetch(ratio_input, pixel, 0).rg;
	vec3 diffuse = unpack_ratio(packed_ratio.r);
	vec3 specular = unpack_ratio(packed_ratio.g);
	vec2 center_luminance = vec2(ratio_luminance(diffuse), ratio_luminance(specular));
	vec3 diffuse_sum = diffuse;
	vec3 specular_sum = specular;
	vec2 weight_sum = vec2(1.0);

	// Reduces the weight if the difference can't be explained by noise.
	const float strength = 2.0;
	vec2 inv_max_difference = 1.0 / (strength * push_constant.noise_scale * texelFetch(noise_buffer, pixel, 0).rg + 0.002);
	// The distance must be larger than the precision of the depth in the surface buffer.
	float inv_plane_distance = 1.0 / (0.003 * get_surface_depth(surface));

	ivec2 offset = push_constant.offset;
	for (int i = 0; i < 4; i++) {
		ivec2 tap_pixel = pixel + offset;
		offset = ivec2(-offset.y, offset.x);
		if (any(lessThan(tap_pixel, ivec2(0))) || any(greaterThanEqual(tap_pixel, params.screen_size))) {
			continue;
		}

		uint tap_surface = texelFetch(surface_buffer, tap_pixel, 0).r;
		if (tap_surface == 0) {
			continue;
		}

		vec3 tap_position = get_view_position(tap_pixel, get_surface_depth(tap_surface), params.view_position_params);
		float plane_distance = abs(dot(tap_position - position, normal));
		float normal_weight = clamp(dot(get_surface_normal(tap_surface), normal), 0.0, 1.0);
		normal_weight *= normal_weight; // ^2
		normal_weight *= normal_weight; // ^4
		normal_weight *= normal_weight; // ^8
		normal_weight *= normal_weight; // ^16

		uvec2 tap_packed_ratio = texelFetch(ratio_input, tap_pixel, 0).rg;
		vec3 tap_diffuse = unpack_ratio(tap_packed_ratio.r);
		vec3 tap_specular = unpack_ratio(tap_packed_ratio.g);
		vec2 difference = abs(vec2(ratio_luminance(tap_diffuse), ratio_luminance(tap_specular)) - center_luminance);
		// Specular depends more on the normal.
		vec2 tap_weights = exp(-plane_distance * inv_plane_distance - difference * inv_max_difference) * vec2(normal_weight, normal_weight * normal_weight);

		diffuse_sum += tap_diffuse * tap_weights.x;
		specular_sum += tap_specular * tap_weights.y;
		weight_sum += tap_weights;
	}

	diffuse = diffuse_sum / weight_sum.x;
	specular = specular_sum / weight_sum.y;

	if (last) {
		vec4 diffuse_light = imageLoad(diffuse_output, pixel);
		vec4 specular_light = imageLoad(specular_output, pixel);
		imageStore(diffuse_output, pixel, round_to_half(vec4(diffuse_light.rgb * diffuse, diffuse_light.a)));
		imageStore(specular_output, pixel, round_to_half(vec4(specular_light.rgb * specular, specular_light.a)));
	} else {
		imageStore(ratio_output, pixel, uvec4(pack_ratio(diffuse), pack_ratio(specular), 0, 0));
	}
}

#endif // MODE_SPATIAL
