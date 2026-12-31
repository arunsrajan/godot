// Shared by `stochastic_lighting.glsl` and `stochastic_lighting_denoise.glsl`.

#define TILE_SIZE 8

// The ratio of a pixel that doesn't receive any light. This must be ignored by the denoiser.
#define RATIO_NOT_LIT 0xF8000000u

// Packs a color with 9 bits for each channel and a shared exponent. This never results in `RATIO_NOT_LIT`.
uint pack_ratio(vec3 ratio) {
	ratio = clamp(ratio, vec3(0.0), vec3(65000.0));
	float max_channel = max(max(ratio.r, ratio.g), max(ratio.b, 1.0 / 65536.0));
	int exponent = int(floatBitsToUint(max_channel) >> 23) - 127;
	float scale = exp2(float(8 - exponent));
	if (max_channel * scale >= 511.5) { // Would be rounded up to a value that doesn't fit.
		exponent++;
		scale *= 0.5;
	}
	uvec3 mantissa = uvec3(ratio * scale + 0.5);
	return mantissa.r | (mantissa.g << 9) | (mantissa.b << 18) | (uint(exponent + 16) << 27);
}

vec3 unpack_ratio(uint packed_ratio) {
	vec3 mantissa = vec3(uvec3(packed_ratio, packed_ratio >> 9, packed_ratio >> 18) & 0x1FFu);
	return mantissa * exp2(float(packed_ratio >> 27) - 24.0);
}
